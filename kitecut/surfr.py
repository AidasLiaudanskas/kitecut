"""Surfr jump timeline: CSV loader and mapping of jump UTC onto clip time."""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from .types import ClipTelemetry, Event, Jump, jump_rating

SAME_RIDER_MAX_M = 15.0  # camera and watch closer than this at takeoff: the camera carrier jumped
OTHER_RIDER_RATING = 1  # watch wearer far from camera: unconfirmed that they are in frame
EARTH_RADIUS_M = 6371000.0


def _epoch(utc: str) -> float:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()


def _opt_float(row: dict, key: str) -> float | None:
    v = row.get(key)
    return float(v) if v not in (None, "") else None


def load_jumps(csv_path: Path) -> list[Jump]:
    with open(csv_path, newline="") as f:
        return [
            Jump(r["utc_time"], float(r["height_m"]), float(r["airtime_s"]),
                 _opt_float(r, "takeoff_lat"), _opt_float(r, "takeoff_lon"))
            for r in csv.DictReader(f)
        ]


def write_jumps(csv_path: Path, jumps: list[Jump]) -> None:
    """Write the jump log that `load_jumps` reads. Missing takeoff position stays an empty cell."""
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["utc_time", "height_m", "airtime_s", "takeoff_lat", "takeoff_lon"])
        for j in jumps:
            pos = [round(v, 6) if v is not None else "" for v in (j.takeoff_lat, j.takeoff_lon)]
            w.writerow([j.utc_time, round(j.height_m, 2), round(j.airtime_s, 2), *pos])


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Equirectangular approximation; fine for the tens of metres compared here."""
    x = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    y = np.radians(lat2 - lat1)
    return float(EARTH_RADIUS_M * np.hypot(x, y))


def to_events(jumps: list[Jump], tels: list[ClipTelemetry]) -> list[Event]:
    out = []
    for jump in jumps:
        epoch = _epoch(jump.utc_time)
        for tel in tels:
            ok = tel.gps_fix >= 2
            if not ok.any():
                continue
            utc = tel.gps_utc[ok]
            if utc.min() <= epoch <= utc.max():
                t0 = float(np.interp(epoch, utc, tel.gps_t[ok]))
                note = f"height {jump.height_m:g} m airtime {jump.airtime_s:g} s"
                kind, rating = "jump_self", jump_rating(jump.height_m)
                if jump.takeoff_lat is not None and jump.takeoff_lon is not None:
                    d = _distance_m(
                        float(np.interp(epoch, utc, tel.gps_lat[ok])), float(np.interp(epoch, utc, tel.gps_lon[ok])),
                        jump.takeoff_lat, jump.takeoff_lon,
                    )
                    if d > SAME_RIDER_MAX_M:
                        kind, rating = "jump_other", OTHER_RIDER_RATING
                        note = f"watch wearer {d:.0f} m from camera, {note}"
                out.append(Event(tel.clip, t0, t0 + jump.airtime_s, kind, "surfr", rating, jump.utc_time, note))
                break
    return out
