"""Cut the kept segments out of the source clips with ffmpeg and join them into one file."""

import json
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from kitecut import track
from kitecut.types import Segment

REENCODE_VIDEO = ["-c:v", "hevc_videotoolbox", "-b:v", "60M", "-tag:v", "hvc1"]
PREVIEW_SHORT_SIDE = 1080  # preview exists to make review renders fast: short side of the upright picture
PREVIEW_BITRATE = "12M"  # about 60M scaled by the pixel ratio (1080p vs 2160p), rounded up
PREVIEW_SCALE = f"scale='if(gt(iw,ih),-2,{PREVIEW_SHORT_SIDE})':'if(gt(iw,ih),{PREVIEW_SHORT_SIDE},-2)'"
PREVIEW_DECODE = ["-hwaccel", "videotoolbox"]  # measured: 4K HEVC decode on the media engine, 7.2 s -> 5.6 s for a 12 s piece
ZOOM_MIN_DETECTIONS = 10  # stray blobs must not steer the picture: wrong shots (hands, kite, spray) had 5 and 7, right ones 15+
ZOOM_LEAD_S = 2.0  # the rider is visible on the approach, so tracking starts this long before the label
ZOOM_SAMPLE_FPS = 5.0  # tracker sampling rate
ZOOM_PAD_S = 0.5  # the rider is still inside the crop just before/after the tracker has them
ZOOM_MIN_PLAIN_S = 0.5  # a plain leftover shorter than this is absorbed into the zoom: no flash-cuts
ZOOM_PATH_FPS = 30.0  # crop position updates per second of the piece
STDERR_TAIL_LINES = 15
LABEL_FONT = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
LABEL_FONT_FRAC = 0.04  # font size as a fraction of the display height
LABEL_MARGIN_FRAC = 0.07  # gap between the label and the bottom edge


def select(segments: list[Segment], min_rating: int) -> list[Segment]:
    return [s for s in segments if s.keep and s.rating >= min_rating]


def cut_cmd(src: Path, seg: Segment, out: Path, reencode: bool, label_pngs: list[Path] | None = None,
            margin_px: int = 0, preview: bool = False, zoom: tuple[Path, int, int] | None = None) -> list[str]:
    # zoom = (sendcmd file, crop width, crop height): a moving crop at 1:1 pixels replaces the preview scale.
    # -ss before -i: fast seek. With stream copy it snaps back to the previous keyframe (the end stays
    # exact); make_zero drops the negative pre-roll timestamps so the concat has no gaps. With re-encode
    # ffmpeg decodes from that keyframe and trims exactly. -write_tmcd 0: the timecode track would make
    # the concat demuxer think each piece is longer than its video and leave gaps.
    codec = REENCODE_VIDEO + ["-c:a", "aac", "-b:a", "192k"] if reencode else ["-c", "copy", "-tag:v", "hvc1", "-avoid_negative_ts", "make_zero"]
    preview = preview or zoom is not None
    fit = PREVIEW_SCALE if zoom is None else f"sendcmd=f='{zoom[0]}',crop={zoom[1]}:{zoom[2]}:0:0"
    if preview:
        codec = [PREVIEW_BITRATE if a == "60M" else a for a in codec]
    pngs = label_pngs or []
    video_map = ["-map", "0:v:0"]
    if preview and not pngs:
        video_map = ["-vf", fit, "-map", "0:v:0"]
    if pngs:
        # With preview the picture is scaled first, so the overlays run on 1080p frames, not 4K ones.
        # ffmpeg autorotates the 4K source, so the graph sees upright frames and the output has no rotation tag.
        # -ss applies to the first input only and resets the clock, so t below is piece-relative.
        steps, prev = ([f"[0:v:0]{fit}[v0]"], "v0") if preview else ([], "0:v:0")
        for i, (png, o) in enumerate(zip(pngs, seg.overlays), 1):
            a, b = max(0.0, o["t0"] - seg.start), o["t1"] - seg.start
            steps.append(f"[{prev}][{i}:v]overlay=x=(W-w)/2:y=H-h-{margin_px}:enable='between(t,{a:.3f},{b:.3f})'[v{i}]")
            prev = f"v{i}"
        video_map = ["-filter_complex", ";".join(steps), "-map", f"[{prev}]"]
    return ["ffmpeg", "-y", "-v", "error", "-ss", f"{seg.start:.3f}", *(PREVIEW_DECODE if preview else []), "-i", str(src),
            *[a for png in pngs for a in ("-i", str(png))],
            "-t", f"{seg.end - seg.start:.3f}", *video_map, "-map", "0:a:0", "-write_tmcd", "0", *codec, str(out)]


def zoom_commands(path: list[tuple[float, float, float]], seg: Segment, crop: tuple[int, int],
                  frame: tuple[int, int]) -> str:
    """sendcmd text moving the crop to follow `path` (clip seconds, centre x, centre y), clamped inside the frame.

    Times are piece-relative (-ss precedes -i). The two commands are joined by a comma: a semicolon ends the
    whole command line, so the second would be lost.
    """
    (cw, ch), (fw, fh) = crop, frame
    return "".join(f"{t - seg.start:.4f} crop x {min(max(cx - cw / 2, 0), fw - cw):.0f}, "
                   f"crop y {min(max(cy - ch / 2, 0), fh - ch):.0f};\n" for t, cx, cy in path)


def concat_cmd(list_file: Path, out: Path) -> list[str]:
    return ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-tag:v", "hvc1", "-write_tmcd", "0", str(out)]


def _run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-STDERR_TAIL_LINES:])
        raise RuntimeError(f"ffmpeg failed (exit {p.returncode}): {' '.join(cmd)}\n{tail}")


def probe_duration(path: Path) -> float:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return float(json.loads(p.stdout)["format"]["duration"])


def display_size(path: Path) -> tuple[int, int]:
    """(width, height) of the upright picture: ffmpeg autorotates, so a 90/270 rotation tag swaps them."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    st = json.loads(p.stdout)["streams"][0]
    rot = next((d["rotation"] for d in st.get("side_data_list", []) if "rotation" in d), 0)
    return (st["height"], st["width"]) if abs(rot) % 180 == 90 else (st["width"], st["height"])


def label_png(text: str, font_px: int, out: Path) -> None:
    """White bold text with a dark outline on a transparent canvas, readable on bright water and sky."""
    font, stroke = ImageFont.truetype(str(LABEL_FONT), font_px), max(2, font_px // 10)
    l, t, r, b = font.getbbox(text, stroke_width=stroke)
    img = Image.new("RGBA", (r - l + 2 * stroke, b - t + 2 * stroke), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((stroke - l, stroke - t), text, font=font, fill="white", stroke_width=stroke, stroke_fill="black")
    img.save(out)


def _zoom_plan(src: Path, seg: Segment, frame: tuple[int, int], cmd_file: Path) -> list[tuple[Segment, tuple[Path, int, int] | None]]:
    """Pieces to cut for `seg`: [(sub-segment, zoom or None)] that tile it exactly.

    Only the tracked span is zoomed; before and after it the picture is the plain preview, because a crop
    held on empty sky or water is worse than no zoom.
    """
    tag = f"zoom {seg.clip} {seg.start:.2f}-{seg.end:.2f}:"
    if not any(r.startswith("jump_other") for r in seg.reasons):
        return [(seg, None)]  # first-person shots have no distant rider to follow
    (w, h), scale = frame, PREVIEW_SHORT_SIDE / min(frame)
    crop = (w // 2, h // 2)  # 2x zoom at 1:1 pixels
    if crop != (round(w * scale), round(h * scale)):
        print(f"{tag} not zoomed, half of {w}x{h} is not the preview size")
        return [(seg, None)]
    if not seg.overlays:
        print(f"{tag} not zoomed, no measured jump (no label window to track in)")
        return [(seg, None)]
    # Track only the logged jump: elsewhere the tracker locks onto the camera carrier's hands, own kite or spray.
    wa = max(seg.start, min(o["t0"] for o in seg.overlays) - ZOOM_LEAD_S)
    wb = min(seg.end, max(o["t1"] for o in seg.overlays))
    wa, wb = (seg.start if wa - seg.start < ZOOM_MIN_PLAIN_S else wa), (seg.end if seg.end - wb < ZOOM_MIN_PLAIN_S else wb)
    pts = track.locate(src, wa, wb, ZOOM_SAMPLE_FPS)
    sampled = max(1, round((wb - wa) * ZOOM_SAMPLE_FPS))
    if len(pts) < ZOOM_MIN_DETECTIONS:
        print(f"{tag} not zoomed, only {len(pts)} detections out of {sampled} sampled frames in {wa:.2f}-{wb:.2f}")
        return [(seg, None)]
    a = max(wa, min(p[0] for p in pts) - ZOOM_PAD_S)
    b = min(wb, max(p[0] for p in pts) + ZOOM_PAD_S)
    a, b = (wa if a - wa < ZOOM_MIN_PLAIN_S else a), (wb if wb - b < ZOOM_MIN_PLAIN_S else b)
    print(f"{tag} zoomed {a:.2f}-{b:.2f}, {len(pts)} detections out of {sampled} sampled frames in {wa:.2f}-{wb:.2f}")
    zoomed = _sub(seg, a, b)
    cmd_file.write_text(zoom_commands(track.smooth(pts, a, b, ZOOM_PATH_FPS), zoomed, crop, frame))
    return [(sub, (cmd_file, *crop) if sub is zoomed else None)
            for sub in (_sub(seg, seg.start, a), zoomed, _sub(seg, b, seg.end)) if sub is not None]


def _sub(seg: Segment, start: float, end: float) -> Segment | None:
    """The part of `seg` in [start, end) with the overlays that touch it (still in clip seconds)."""
    if end <= start:
        return None
    return replace(seg, start=start, end=end, overlays=[o for o in seg.overlays if o["t1"] > start and o["t0"] < end])


def render(segments: list[Segment], source_dir: Path, out_path: Path, min_rating: int = 1,
           reencode: bool = False, labels: bool = False, preview: bool = False, zoom: bool = False) -> Path:
    chosen = select(segments, min_rating)
    if not chosen:
        raise ValueError(f"no segment is kept with rating >= {min_rating}; nothing to render")
    if labels and not LABEL_FONT.exists():
        raise FileNotFoundError(f"label font not found: {LABEL_FONT}")
    preview = preview or zoom  # zoomed and unzoomed pieces must have the same size to concat
    reencode = reencode or labels or preview  # burning in text and scaling need the pixels decoded
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp(prefix=".kitecut-", dir=out_path.parent))
    try:
        pieces = []
        for i, seg in enumerate(chosen):
            src = Path(source_dir) / seg.clip
            if not src.exists():
                raise FileNotFoundError(f"source clip not found: {src}")
            w, height = display_size(src) if zoom or (labels and seg.overlays) else (0, 0)
            parts = _zoom_plan(src, seg, (w, height), tmp / f"{i:04d}_zoom.txt") if zoom else [(seg, None)]
            for k, (sub, zoom_arg) in enumerate(parts):
                piece = tmp / f"{i:04d}_{k}.mp4"
                pngs, margin = [], 0
                if labels and sub.overlays:
                    h_out = round(height * PREVIEW_SHORT_SIDE / min(w, height)) if preview else height  # label size follows the output
                    margin = round(LABEL_MARGIN_FRAC * h_out)
                    for j, o in enumerate(sub.overlays):
                        pngs.append(tmp / f"{i:04d}_{k}_label{j}.png")
                        label_png(o["text"], round(LABEL_FONT_FRAC * h_out), pngs[-1])
                _run(cut_cmd(src, sub, piece, reencode, pngs, margin, preview, zoom_arg))
                got, want = probe_duration(piece), sub.end - sub.start
                print(f"cut {sub.clip} {sub.start:.2f}-{sub.end:.2f}: wanted {want:.2f} s, got {got:.2f} s "
                      f"({got - want:+.2f} s)")
                pieces.append(piece)
        list_file = tmp / "list.txt"
        list_file.write_text("".join(f"file '{p.name}'\n" for p in pieces))
        _run(concat_cmd(list_file, out_path))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
