"""Label contact-sheet tiles with Haiku, run through the Claude Code CLI (no API key available).

One `claude -p` call per sheet; the model Reads the sheet image and replies with JSON, one label per tile.
Results are cached on disk per (image bytes + prompt), because the calls are the slow, metered part.
"""

import hashlib
import json
import logging
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kitecut.types import FRAME_LABELS, FrameLabel, Sheet

log = logging.getLogger(__name__)

TIMEOUT_S = 180

PROMPT = """These are frames from GoPro kitesurfing footage (first-person, or from the kite line / hand-held). \
The image is a contact sheet of {n} tiles, laid out row-major (left to right, then top to bottom), each tile \
labelled in its top-left corner like "#3 0:42" (tile number and clip time). The tiles are consecutive seconds \
of one video, so use motion and change across tiles, not each tile alone.

Give each tile exactly one label:
- jump_self: the camera carrier is airborne (horizon drops or tilts, board off the water)
- jump_other: another kiter is visibly airborne in frame
- talking_to_camera: a person facing the lens and speaking or gesturing at it
- face: a face fills much of the frame, selfie style
- crash: wipeout, underwater, heavy splash
- cruising: just riding, nothing happening
- other: beach, setup, standing around

Reply with ONLY a JSON array of {n} objects in tile order, no other text, like:
[{{"label": "cruising", "confidence": 0.9}}, ...]
confidence is a number from 0 to 1."""

_CMD = [
    "claude", "-p", "--model", "haiku", "--tools", "Read", "--allowedTools", "Read",
    "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
    "--no-session-persistence", "--output-format", "json",
    "--system-prompt", "You label video frames. Use the Read tool to view image files.",
]


def _parse(reply: str, n: int) -> list[tuple[str, float]]:
    """Extract n (label, confidence) pairs from the model text; raise ValueError if unusable."""
    text = re.sub(r"```(?:json)?", "", reply)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"no JSON array in reply: {reply[:200]!r}")
    items = json.loads(text[start : end + 1])
    if not isinstance(items, list) or len(items) != n:
        raise ValueError(f"expected {n} tiles, got {items!r:.200}")
    out = []
    for it in items:
        label, conf = it["label"], float(it["confidence"])
        if label not in FRAME_LABELS:
            raise ValueError(f"unknown label {label!r}")
        out.append((label, min(1.0, max(0.0, conf))))
    return out


def _call(sheet: Sheet, prompt: str) -> list[tuple[str, float]]:
    proc = subprocess.run(
        [*_CMD, f"Read the image file at {sheet.path.resolve()} using the Read tool.\n\n{prompt}"],
        capture_output=True, text=True, timeout=TIMEOUT_S,
    )
    wrapper = json.loads(proc.stdout)
    if proc.returncode != 0 or wrapper.get("is_error"):
        raise ValueError(f"claude failed (rc={proc.returncode}): {wrapper.get('result', proc.stderr)!r:.200}")
    return _parse(wrapper["result"], len(sheet.times))


def _classify_one(sheet: Sheet, cache_dir: Path) -> list[tuple[str, float]]:
    n = len(sheet.times)
    prompt = PROMPT.format(n=n)
    key = hashlib.sha256(sheet.path.read_bytes() + prompt.encode()).hexdigest()
    cached = cache_dir / "classify" / f"{key}.json"
    if cached.exists():
        return [tuple(x) for x in json.loads(cached.read_text())]
    for attempt in (1, 2):
        try:
            result = _call(sheet, prompt)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, subprocess.TimeoutExpired, OSError) as e:
            log.warning("classify %s attempt %d failed: %s", sheet.path.name, attempt, e)
            continue
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(result))
        return result
    log.warning("classify %s gave up; labelling its %d tiles 'other'", sheet.path.name, n)
    return [("other", 0.0)] * n  # not cached, so a rerun tries again


def classify_sheets(sheets: list[Sheet], cache_dir: Path, concurrency: int = 4) -> list[FrameLabel]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda s: _classify_one(s, cache_dir), sheets))
    # Labels are mapped back by tile position within each sheet, and a sheet holds one clip only.
    return [
        FrameLabel(sheet.clip, t, label, conf)
        for sheet, res in zip(sheets, results)
        for t, (label, conf) in zip(sheet.times, res)
    ]
