"""Shared contract between kitecut modules. Change it only via the orchestrator.

Conventions
- `clip` is always the bare filename (e.g. "GX011102.MP4"), never a path.
- `t`, `t0`, `t1`, `start`, `end` are seconds from the start of that clip's video.
- UTC values are ISO 8601 strings ending in "Z" (e.g. "2026-11-28T17:24:13.400Z"), from GPS.
- Source footage is read-only. Nothing may write next to the originals.

Module entry points (signatures other modules and cli.py rely on)
- telemetry.load(path: Path) -> ClipTelemetry
- audio.features(path: Path) -> AudioFeatures                  # raises when the clip has no usable audio
- events.detect(tel: ClipTelemetry, aud: AudioFeatures | None = None) -> list[Event]   # source="sensor";
                                                              # aud=None: no talking_to_camera events
- surfr.load_jumps(csv_path: Path) -> list[Jump]
- surfr.write_jumps(csv_path: Path, jumps: list[Jump]) -> None   # the CSV load_jumps reads back
- fit.load_jumps(path: Path) -> list[Jump]                     # Surfr developer fields of a Garmin .fit or .zip;
                                                              # ValueError when not FIT or not Surfr-recorded
- fit.read_jumps(path: Path) -> tuple[list[Jump], int | None]  # same, plus the session's own jumpcount
- surfr.to_events(jumps: list[Jump], tels: list[ClipTelemetry]) -> list[Event]   # source="surfr"
- frames.extract(path: Path, cache_dir: Path, fps: float = 1.0, width: int = 768) -> list[Frame]
- frames.contact_sheets(frames: list[Frame], out_dir: Path, cols: int = 3, rows: int = 2) -> list[Sheet]
- classify.classify_sheets(sheets: list[Sheet], cache_dir: Path, concurrency: int = 4) -> list[FrameLabel]
- segments.labels_to_events(labels: list[FrameLabel]) -> list[Event]             # source="haiku"
- segments.build(events: list[Event], durations: dict[str, float], utc_starts: dict[str, str | None],
                 pre: float = 3.0, post: float = 4.0, merge_gap: float = 3.0) -> list[Segment]
- segments.write_labels_csv / read_labels_csv(path)   <-> list[Event]
- segments.write_segments_json / read_segments_json(path)  <-> list[Segment]
- review.serve(out_dir: Path, port: int = 8765) -> None      # blocking; rewrites labels.csv ratings
- render.render(segments: list[Segment], source_dir: Path, out_path: Path,
                min_rating: int = 1, reencode: bool = False, labels: bool = False,
                preview: bool = False, zoom: bool = False) -> Path
- track.locate(path: Path, t0: float, t1: float, fps: float = 5.0) -> list[(t, cx, cy, size)]   # upright px
- track.smooth(points, t0, t1, out_fps) -> list[(t, cx, cy)]

File schemas
- labels.csv   header: clip,t0,t1,kind,rating,source,utc,note     (one Event per row; user edits it)
- jumps.csv    header: utc_time,height_m,airtime_s[,takeoff_lat,takeoff_lon]   (utc_time = takeoff, ISO 8601 UTC)
- segments.json  {"segments": [Segment as dict, ...]}
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Event kinds. Sensor detectors emit the first group, Haiku/Surfr the second. The one exception is
# talking_to_camera, which the sensor detector also emits (speech from audio next to a face run).
SENSOR_KINDS = ("impact", "air", "face", "stopped")
SEMANTIC_KINDS = ("jump_self", "jump_other", "talking_to_camera", "face", "crash")
# Labels Haiku may give a single frame. "cruising" and "other" are the boring ones.
FRAME_LABELS = ("jump_self", "jump_other", "talking_to_camera", "face", "crash", "cruising", "other")

# Rating: 0 = drop, 1 = ok, 2 = good, 3 = best. Defaults before the user edits labels.csv.
DEFAULT_RATING = {
    "impact": 1,
    "air": 1,
    "face": 1,
    "stopped": 0,  # context only, never kept by itself
    "jump_self": 2,
    "jump_other": 2,
    "talking_to_camera": 2,
    "crash": 2,
}

RATING_2_MIN_HEIGHT_M = 3.0  # below this a jump is rating 1
RATING_3_MIN_HEIGHT_M = 6.0  # from this a jump is rating 3


def jump_rating(height_m: float) -> int:
    """Rating of a jump by its height; shared by Surfr jumps and sensor `air` events."""
    if height_m < RATING_2_MIN_HEIGHT_M:
        return 1
    return 2 if height_m < RATING_3_MIN_HEIGHT_M else 3


@dataclass
class ClipTelemetry:
    """Telemetry of one clip, decoded from its GoPro GPMF track.

    Timing: the track is a sequence of N payloads covering the clip evenly, so payload i spans
    [i*duration/N, (i+1)*duration/N) and its samples are spread evenly inside that span.
    """

    clip: str
    path: Path
    duration: float  # video duration, seconds
    accl_t: np.ndarray  # (n,) seconds
    accl_mag: np.ndarray  # (n,) |acceleration| in m/s^2 (about 9.81 at rest)
    gps_t: np.ndarray  # (m,) seconds
    gps_utc: np.ndarray  # (m,) unix epoch seconds (float), from GPS9 days+secs
    gps_lat: np.ndarray  # (m,) degrees
    gps_lon: np.ndarray  # (m,) degrees
    gps_alt: np.ndarray  # (m,) metres
    gps_speed: np.ndarray  # (m,) 2D ground speed, m/s
    gps_fix: np.ndarray  # (m,) 0 = none, 2 = 2D, 3 = 3D
    face_t: np.ndarray  # (k,) seconds, one per FACE payload
    face_present: np.ndarray  # (k,) bool, True when GoPro detected at least one face

    def utc_at(self, t: float) -> str | None:
        """UTC string for clip time t, or None when the clip has no GPS fix."""
        ok = self.gps_fix >= 2
        if not ok.any():
            return None
        epoch = float(np.interp(t, self.gps_t[ok], self.gps_utc[ok]))
        from datetime import datetime, timezone

        return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class AudioFeatures:
    clip: str
    t: np.ndarray  # (s,) window start, one per second
    rms: np.ndarray  # (s,) overall loudness, dBFS
    wind: np.ndarray  # (s,) energy below 300 Hz, dBFS (wind rumble)
    speech: np.ndarray  # (s,) 0..1, highest Silero VAD speech probability of any 32 ms chunk in that second


@dataclass
class Event:
    clip: str
    t0: float
    t1: float
    kind: str  # one of SENSOR_KINDS or SEMANTIC_KINDS
    source: str  # "sensor" | "haiku" | "surfr" | "user"
    rating: int = 1  # 0..3, see DEFAULT_RATING
    utc: str | None = None  # UTC at t0
    note: str = ""  # free text: e.g. "6.9 g", "height 7.2 m airtime 4.1 s"


@dataclass
class Jump:
    """One row of the Surfr jump timeline."""

    utc_time: str  # takeoff
    height_m: float
    airtime_s: float
    takeoff_lat: float | None = None  # watch GPS at takeoff, when the CSV has it
    takeoff_lon: float | None = None


@dataclass
class Frame:
    clip: str
    t: float
    path: Path  # JPEG on disk


@dataclass
class Sheet:
    """Several consecutive frames of one clip tiled into one image, timestamps burned in."""

    clip: str
    path: Path
    times: list[float]  # clip time of each tile, row-major


@dataclass
class FrameLabel:
    clip: str
    t: float
    label: str  # one of FRAME_LABELS
    confidence: float = 1.0  # 0..1 as reported by the model


@dataclass
class Segment:
    clip: str
    start: float
    end: float
    reasons: list[str] = field(default_factory=list)  # e.g. ["jump_self(surfr)", "impact(sensor)"]
    rating: int = 1  # max rating of the events inside
    keep: bool = True
    utc_start: str | None = None
    overlays: list[dict] = field(default_factory=list)  # burned-in labels: {"t0", "t1", "text"}, CLIP seconds
