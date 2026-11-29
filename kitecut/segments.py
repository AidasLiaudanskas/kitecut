"""Turn events into padded, merged segments; read/write labels.csv and segments.json."""

import csv
import json
import re
import statistics
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from kitecut.types import DEFAULT_RATING, Event, FrameLabel, Segment

MIN_CONFIDENCE = 0.5  # frame labels below this are ignored
BORING_LABELS = ("cruising", "other")
UNRELIABLE_LABELS = ("jump_self",)  # ignored because Haiku is wrong, not boring: 1/20 precision measured 2026-11-28
CRASH_IMPACT_WINDOW_S = 2.0  # a Haiku crash needs a sensor impact this close to its span
DEFAULT_FRAME_SPACING = 1.0  # used when a clip has a single labelled frame
OVERLAY_LINGER_S = 2.0  # a jump label stays on screen this long after the event ends
OVERLAY_DEDUP_WINDOW_S = 2.0  # a sensor `air` this close to a Surfr jump is the same jump
JUMP_NOTE_RE = re.compile(r"height ([\d.]+) m airtime ([\d.]+) s")
AIR_NOTE_RE = re.compile(r"\s*([\d.]+) m")
CSV_HEADER = ["clip", "t0", "t1", "kind", "rating", "source", "utc", "note"]


def labels_to_events(labels: list[FrameLabel]) -> list[Event]:
    by_clip: dict[str, list[FrameLabel]] = {}
    for lab in labels:
        by_clip.setdefault(lab.clip, []).append(lab)

    events = []
    for clip in sorted(by_clip):
        frames = sorted(by_clip[clip], key=lambda f: f.t)
        # Spacing comes from all frames, so dropping low-confidence ones doesn't change it.
        gaps = [b.t - a.t for a, b in zip(frames, frames[1:]) if b.t > a.t]
        spacing = statistics.median(gaps) if gaps else DEFAULT_FRAME_SPACING
        kept = [f for f in frames if f.confidence >= MIN_CONFIDENCE and f.label not in BORING_LABELS + UNRELIABLE_LABELS]

        run: list[FrameLabel] = []
        for f in kept + [None]:
            # A run continues only for the same label on the next sampled frame.
            if run and f is not None and f.label == run[-1].label and f.t - run[-1].t <= 1.5 * spacing:
                run.append(f)
                continue
            if run:
                conf = sum(r.confidence for r in run) / len(run)
                events.append(
                    Event(clip, run[0].t, run[-1].t + spacing, run[0].label, "haiku",
                          DEFAULT_RATING[run[0].label], note=f"{len(run)} frames, mean confidence {conf:.2f}")
                )
            run = [f] if f is not None else []
    return events


def demote_unconfirmed_crashes(events: list[Event]) -> list[Event]:
    """Haiku crashes with no sensor impact in the same clip within the window get rating 0 (still listed)."""
    impacts = [e for e in events if e.kind == "impact" and e.source == "sensor"]
    for e in events:
        if e.kind == "crash" and e.source == "haiku" and e.rating > 0 and not any(
            i.clip == e.clip and i.t0 <= e.t1 + CRASH_IMPACT_WINDOW_S and i.t1 >= e.t0 - CRASH_IMPACT_WINDOW_S
            for i in impacts
        ):
            e.rating = 0
            e.note += " (no impact)"
    return events


def drop_duplicate_talking(events: list[Event]) -> list[Event]:
    """Drop Haiku talking_to_camera events that overlap a sensor one in the same clip.

    The sensor moment has real start and end and audio evidence; the Haiku one is a 1-2 s guess at the same
    moment, and listing both would make the user rate it twice. Haiku talking elsewhere stays.
    """
    sensor = [e for e in events if e.kind == "talking_to_camera" and e.source == "sensor"]
    return [
        e for e in events
        if not (e.kind == "talking_to_camera" and e.source == "haiku"
                and any(s.clip == e.clip and s.t0 < e.t1 and s.t1 > e.t0 for s in sensor))
    ]


def other_carrier_clips(events: list[Event]) -> set[str]:
    """Clips whose camera was carried by someone other than the jump log's owner.

    The jump log only has far-away (`jump_other`) rows for them and no near (`jump_self`) row, whatever the
    rating. Haiku rows are not evidence. A clip with no logged jumps is not in the set: with no evidence the
    camera is assumed to be on the watch wearer.
    """
    logged = {k: {e.clip for e in events if e.source == "surfr" and e.kind == k} for k in ("jump_self", "jump_other")}
    return logged["jump_other"] - logged["jump_self"]


def _add_seconds(utc: str | None, seconds: float) -> str | None:
    if utc is None:
        return None
    dt = datetime.fromisoformat(utc.replace("Z", "+00:00")) + timedelta(seconds=seconds)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _surfr_overlay(e: Event) -> dict | None:
    m = JUMP_NOTE_RE.search(e.note)
    if e.source != "surfr" or e.kind not in ("jump_self", "jump_other") or not m:
        return None
    return {"t0": e.t0, "t1": e.t1 + OVERLAY_LINGER_S, "text": f"{float(m[1]):.1f} m  {float(m[2]):.1f} s"}


def _air_overlay(e: Event) -> dict | None:
    m = AIR_NOTE_RE.fullmatch(e.note) if e.source == "sensor" and e.kind == "air" else None
    return {"t0": e.t0, "t1": e.t1 + OVERLAY_LINGER_S, "text": f"~{float(m[1]):.1f} m"} if m else None


def build(
    events: list[Event],
    durations: dict[str, float],
    utc_starts: dict[str, str | None],
    pre: float = 3.0,
    post: float = 4.0,
    merge_gap: float = 3.0,
) -> list[Segment]:
    padded = []  # (clip, start, end, event)
    for e in events:
        if e.rating <= 0:
            continue
        start = max(0.0, e.t0 - pre)
        end = min(durations[e.clip], e.t1 + post)
        if end > start:
            padded.append((e.clip, start, end, e))
    padded.sort(key=lambda p: (p[0], p[1]))
    surfr_jumps = [e for e in events if e.rating > 0 and _surfr_overlay(e)]

    segments: list[Segment] = []
    for clip, start, end, e in padded:
        last = segments[-1] if segments else None
        if last and last.clip == clip and start - last.end < merge_gap:
            last.end = max(last.end, end)
            last.rating = max(last.rating, e.rating)
        else:
            last = Segment(clip, start, end, [], e.rating, True, _add_seconds(utc_starts.get(clip), start))
            segments.append(last)
        reason = f"{e.kind}({e.source})"
        if reason not in last.reasons:
            last.reasons.append(reason)
        # The Surfr numbers are the measured ones: a sensor `air` on the same jump gets no second label.
        dup = e.source == "sensor" and any(
            j.clip == clip and j.t0 <= e.t1 + OVERLAY_DEDUP_WINDOW_S and j.t1 >= e.t0 - OVERLAY_DEDUP_WINDOW_S
            for j in surfr_jumps
        )
        overlay = _surfr_overlay(e) or (None if dup else _air_overlay(e))
        if overlay:
            last.overlays.append(overlay)
    for s in segments:  # clamp to the segment; a label cut to nothing is dropped
        for o in s.overlays:
            o["t0"], o["t1"] = max(o["t0"], s.start), min(o["t1"], s.end)
        s.overlays = [o for o in s.overlays if o["t1"] > o["t0"]]
    return segments


def write_labels_csv(path: Path, events: list[Event]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for e in events:
            w.writerow([e.clip, f"{e.t0:.2f}", f"{e.t1:.2f}", e.kind, e.rating, e.source, e.utc or "", e.note])


def read_labels_csv(path: Path) -> list[Event]:
    events = []
    with open(path, newline="") as f:
        rows = csv.reader(f)
        header = next(rows, None)
        if header is None or [h.strip() for h in header] != CSV_HEADER:
            raise ValueError(f"{path}: line 1: expected header {','.join(CSV_HEADER)}")
        for row in rows:
            line = rows.line_num
            if not any(c.strip() for c in row):
                continue
            try:
                if len(row) != len(CSV_HEADER):
                    raise ValueError(f"expected {len(CSV_HEADER)} columns, got {len(row)}")
                clip, t0, t1, kind, rating, source, utc, note = (c.strip() for c in row)
                if not clip or not kind:
                    raise ValueError("clip and kind must not be empty")
                rating = int(rating) if rating else DEFAULT_RATING.get(kind, 1)
                if not 0 <= rating <= 3:
                    raise ValueError(f"rating {rating} not in 0..3")
                events.append(Event(clip, float(t0), float(t1), kind, source, rating, utc or None, note))
            except ValueError as err:
                raise ValueError(f"{path}: line {line}: bad row {row!r}: {err}") from None
    return events


def write_segments_json(path: Path, segments: list[Segment]) -> None:
    out = []
    for s in segments:
        d = asdict(s)
        d["start"], d["end"] = round(s.start, 2), round(s.end, 2)
        d["overlays"] = [{**o, "t0": round(o["t0"], 2), "t1": round(o["t1"], 2)} for o in s.overlays]
        out.append(d)
    Path(path).write_text(json.dumps({"segments": out}, indent=2) + "\n")


def read_segments_json(path: Path) -> list[Segment]:
    return [Segment(**d) for d in json.loads(Path(path).read_text())["segments"]]
