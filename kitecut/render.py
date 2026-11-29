"""Cut the kept segments out of the source clips with ffmpeg and join them into one file."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from kitecut.types import Segment

REENCODE_VIDEO = ["-c:v", "hevc_videotoolbox", "-b:v", "60M", "-tag:v", "hvc1"]
PREVIEW_SHORT_SIDE = 1080  # preview exists to make review renders fast: short side of the upright picture
PREVIEW_BITRATE = "12M"  # about 60M scaled by the pixel ratio (1080p vs 2160p), rounded up
PREVIEW_SCALE = f"scale='if(gt(iw,ih),-2,{PREVIEW_SHORT_SIDE})':'if(gt(iw,ih),{PREVIEW_SHORT_SIDE},-2)'"
PREVIEW_DECODE = ["-hwaccel", "videotoolbox"]  # measured: 4K HEVC decode on the media engine, 7.2 s -> 5.6 s for a 12 s piece
STDERR_TAIL_LINES = 15
LABEL_FONT = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
LABEL_FONT_FRAC = 0.04  # font size as a fraction of the display height
LABEL_MARGIN_FRAC = 0.07  # gap between the label and the bottom edge


def select(segments: list[Segment], min_rating: int) -> list[Segment]:
    return [s for s in segments if s.keep and s.rating >= min_rating]


def cut_cmd(src: Path, seg: Segment, out: Path, reencode: bool, label_pngs: list[Path] | None = None,
            margin_px: int = 0, preview: bool = False) -> list[str]:
    # -ss before -i: fast seek. With stream copy it snaps back to the previous keyframe (the end stays
    # exact); make_zero drops the negative pre-roll timestamps so the concat has no gaps. With re-encode
    # ffmpeg decodes from that keyframe and trims exactly. -write_tmcd 0: the timecode track would make
    # the concat demuxer think each piece is longer than its video and leave gaps.
    codec = REENCODE_VIDEO + ["-c:a", "aac", "-b:a", "192k"] if reencode else ["-c", "copy", "-tag:v", "hvc1", "-avoid_negative_ts", "make_zero"]
    if preview:
        codec = [PREVIEW_BITRATE if a == "60M" else a for a in codec]
    pngs = label_pngs or []
    video_map = ["-map", "0:v:0"]
    if preview and not pngs:
        video_map = ["-vf", PREVIEW_SCALE, "-map", "0:v:0"]
    if pngs:
        # With preview the picture is scaled first, so the overlays run on 1080p frames, not 4K ones.
        # ffmpeg autorotates the 4K source, so the graph sees upright frames and the output has no rotation tag.
        # -ss applies to the first input only and resets the clock, so t below is piece-relative.
        steps, prev = ([f"[0:v:0]{PREVIEW_SCALE}[v0]"], "v0") if preview else ([], "0:v:0")
        for i, (png, o) in enumerate(zip(pngs, seg.overlays), 1):
            a, b = max(0.0, o["t0"] - seg.start), o["t1"] - seg.start
            steps.append(f"[{prev}][{i}:v]overlay=x=(W-w)/2:y=H-h-{margin_px}:enable='between(t,{a:.3f},{b:.3f})'[v{i}]")
            prev = f"v{i}"
        video_map = ["-filter_complex", ";".join(steps), "-map", f"[{prev}]"]
    return ["ffmpeg", "-y", "-v", "error", "-ss", f"{seg.start:.3f}", *(PREVIEW_DECODE if preview else []), "-i", str(src),
            *[a for png in pngs for a in ("-i", str(png))],
            "-t", f"{seg.end - seg.start:.3f}", *video_map, "-map", "0:a:0", "-write_tmcd", "0", *codec, str(out)]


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


def render(segments: list[Segment], source_dir: Path, out_path: Path, min_rating: int = 1,
           reencode: bool = False, labels: bool = False, preview: bool = False) -> Path:
    chosen = select(segments, min_rating)
    if not chosen:
        raise ValueError(f"no segment is kept with rating >= {min_rating}; nothing to render")
    if labels and not LABEL_FONT.exists():
        raise FileNotFoundError(f"label font not found: {LABEL_FONT}")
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
            piece = tmp / f"{i:04d}.mp4"
            pngs, margin = [], 0
            if labels and seg.overlays:
                w, height = display_size(src)
                if preview:  # size the labels for the scaled output so they keep their relative size
                    height = round(height * PREVIEW_SHORT_SIDE / min(w, height))
                margin = round(LABEL_MARGIN_FRAC * height)
                for j, o in enumerate(seg.overlays):
                    pngs.append(tmp / f"{i:04d}_label{j}.png")
                    label_png(o["text"], round(LABEL_FONT_FRAC * height), pngs[-1])
            _run(cut_cmd(src, seg, piece, reencode, pngs, margin, preview))
            got, want = probe_duration(piece), seg.end - seg.start
            print(f"cut {seg.clip} {seg.start:.2f}-{seg.end:.2f}: wanted {want:.2f} s, got {got:.2f} s "
                  f"({got - want:+.2f} s)")
            pieces.append(piece)
        list_file = tmp / "list.txt"
        list_file.write_text("".join(f"file '{p.name}'\n" for p in pieces))
        _run(concat_cmd(list_file, out_path))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
