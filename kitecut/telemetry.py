"""Decode the GoPro GPMF telemetry track (stream 0:3, `gpmd`) of one clip."""

import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .types import ClipTelemetry

_SCAL_FMT = {"s": ">h", "l": ">l", "S": ">H", "L": ">L", "f": ">f"}
_Y2000 = datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp()


def _klv(d: bytes, off: int = 0, end: int | None = None):
    """Yield (key, type, struct_size, repeat, payload_start, payload_len)."""
    end = len(d) if end is None else end
    while off + 8 <= end:
        key = d[off : off + 4]
        t, ss = d[off + 4], d[off + 5]
        rp = struct.unpack(">H", d[off + 6 : off + 8])[0]
        n = ss * rp
        yield key, t, ss, rp, off + 8, n
        off += 8 + ((n + 3) & ~3)


def _duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out.strip())


def _scal(d: bytes, start: int, ss: int, rp: int, t: int) -> list[float]:
    fmt = _SCAL_FMT[chr(t)]
    size = struct.calcsize(fmt)
    return [struct.unpack(fmt, d[start + i * size : start + (i + 1) * size])[0] for i in range(ss * rp // size)]


def _spread(i: int, span: float, count: int) -> np.ndarray:
    """Times of `count` samples spread evenly inside payload i."""
    return i * span + np.arange(count) / max(count, 1) * span


def load(path: Path) -> ClipTelemetry:
    path = Path(path)
    data = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:3", "-c", "copy", "-f", "data", "-"],
        capture_output=True, check=True,
    ).stdout
    duration = _duration(path)

    devcs = [(s, n) for k, _, _, _, s, n in _klv(data) if k == b"DEVC"]
    span = duration / len(devcs)

    accl_t, accl_mag = [], []
    gps: dict[str, list] = {c: [] for c in ("t", "utc", "lat", "lon", "alt", "spd", "fix")}
    face_t, face_present = [], []

    for i, (ds, dn) in enumerate(devcs):
        for k, _, _, _, ss_, sn in _klv(data, ds, ds + dn):
            if k != b"STRM":
                continue
            scal, items = None, {}
            for k2, t2, ss2, rp2, s2, n2 in _klv(data, ss_, ss_ + sn):
                if k2 == b"SCAL":
                    scal = _scal(data, s2, ss2, rp2, t2)
                items[k2] = (t2, ss2, rp2, s2, n2)
            if b"ACCL" in items:
                _, ss2, rp2, s2, _ = items[b"ACCL"]
                a = np.frombuffer(data, ">i2", count=3 * rp2, offset=s2).reshape(rp2, 3) / scal[0]
                accl_t.append(_spread(i, span, rp2))
                accl_mag.append(np.linalg.norm(a, axis=1))
            elif b"GPS9" in items:
                _, ss2, rp2, s2, _ = items[b"GPS9"]
                rows = np.array([struct.unpack(">7l2H", data[s2 + r * ss2 : s2 + (r + 1) * ss2]) for r in range(rp2)], float)
                rows /= np.array(scal[:9])
                gps["t"].append(_spread(i, span, rp2))
                gps["utc"].append(_Y2000 + rows[:, 5] * 86400 + rows[:, 6])
                gps["lat"].append(rows[:, 0])
                gps["lon"].append(rows[:, 1])
                gps["alt"].append(rows[:, 2])
                gps["spd"].append(rows[:, 3])
                gps["fix"].append(rows[:, 8])
            elif b"FACE" in items:
                _, ss2, rp2, _, n2 = items[b"FACE"]
                face_t.append(i * span)
                face_present.append(rp2 > 0 and ss2 > 0)

    def cat(parts: list) -> np.ndarray:
        return np.concatenate(parts) if parts else np.empty(0)

    return ClipTelemetry(
        clip=path.name, path=path, duration=duration,
        accl_t=cat(accl_t), accl_mag=cat(accl_mag),
        gps_t=cat(gps["t"]), gps_utc=cat(gps["utc"]), gps_lat=cat(gps["lat"]), gps_lon=cat(gps["lon"]),
        gps_alt=cat(gps["alt"]), gps_speed=cat(gps["spd"]), gps_fix=cat(gps["fix"]),
        face_t=np.array(face_t, float), face_present=np.array(face_present, bool),
    )
