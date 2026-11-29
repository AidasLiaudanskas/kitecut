"""Sample frames from a clip and tile them into labelled contact sheets for the vision model.

Frames come from keyframe-only decode (`-skip_frame nokey`): GoPro writes a keyframe about every
1.001 s, so it yields ~1 fps at a fraction of the cost of decoding every 4K frame. Each frame's
timestamp is read from ffmpeg (showinfo), never assumed to be a multiple of 1/fps.
"""

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from kitecut.types import Frame, Sheet

TILE_WIDTH = 400  # px per tile in a sheet; keeps a 3x2 sheet small enough for a cheap model call
_PTS = re.compile(r"Parsed_showinfo.*pts_time:([0-9.]+)")


def extract(path: Path, cache_dir: Path, fps: float = 1.0, width: int = 768) -> list[Frame]:
    if fps > 1.0:
        raise ValueError("keyframe-only extraction cannot exceed ~1 fps (GoPro keyframes are ~1 s apart)")
    out = cache_dir / path.stem
    meta = out / "frames.json"
    want = {"fps": fps, "width": width}
    if meta.exists():
        saved = json.loads(meta.read_text())
        if saved["fps"] == fps and saved["width"] == width:
            return [Frame(path.name, t, out / name) for t, name in saved["frames"]]

    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ffmpeg", "-nostats", "-y", "-skip_frame", "nokey", "-i", str(path), "-an", "-map", "0:v:0",
         "-vf", f"scale={width}:-2,showinfo", "-fps_mode", "passthrough", "-q:v", "4",
         str(out / "%05d.jpg")],
        capture_output=True, text=True, check=True,
    )
    times = [float(m.group(1)) for m in map(_PTS.search, proc.stderr.splitlines()) if m]
    names = [f"{i + 1:05d}.jpg" for i in range(len(times))]
    kept, last = [], None
    for t, name in zip(times, names):
        if last is None or t - last >= 1 / fps - 0.1:  # keyframes sit ~1.001 s apart; 0.1 s slack
            kept.append((t, name))
            last = t
    meta.write_text(json.dumps({**want, "frames": kept}))
    return [Frame(path.name, t, out / name) for t, name in kept]


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font) -> None:
    draw.text(xy, text, font=font, fill="white", stroke_width=3, stroke_fill="black")


def contact_sheets(frames: list[Frame], out_dir: Path, cols: int = 3, rows: int = 2) -> list[Sheet]:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=34)
    per = cols * rows
    sheets: list[Sheet] = []
    clips = list(dict.fromkeys(f.clip for f in frames))
    for clip in clips:
        own = [f for f in frames if f.clip == clip]  # never mix clips in one sheet
        for n, i in enumerate(range(0, len(own), per)):
            chunk = own[i : i + per]
            first = Image.open(chunk[0].path)
            tw = TILE_WIDTH
            th = round(tw * first.height / first.width)
            sheet = Image.new("RGB", (tw * cols, th * rows), "black")
            draw = ImageDraw.Draw(sheet)
            for k, f in enumerate(chunk):
                x, y = (k % cols) * tw, (k // cols) * th
                sheet.paste(Image.open(f.path).convert("RGB").resize((tw, th)), (x, y))
                _label(draw, (x + 8, y + 6), f"#{k + 1} {int(f.t) // 60}:{int(f.t) % 60:02d}", font)
            path = out_dir / f"{Path(clip).stem}_sheet{n:03d}.jpg"
            sheet.save(path, quality=85)
            sheets.append(Sheet(clip, path, [f.t for f in chunk]))
    return sheets
