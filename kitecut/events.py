"""Sensor-based event detectors. Thresholds are module constants: tune them here."""

import numpy as np

from .types import DEFAULT_RATING, ClipTelemetry, Event, jump_rating

G = 9.80665

IMPACT_MIN_G = 4.0  # accelerometer peak that counts as a hit
IMPACT_GROUP_S = 1.0  # peaks closer than this are one event

AIR_MIN_HEIGHT_M = 2.0  # GPS altitude above the local baseline
AIR_BASELINE_HALF_WINDOW_S = 10.0  # rolling median of altitude over +-this
AIR_MIN_S = 0.5
AIR_MAX_S = 15.0

FACE_MIN_S = 1.5
FACE_BRIDGE_S = 1.2  # gap bridged between face payloads; one missing 1 s payload leaves a ~1 s gap

STOPPED_MAX_SPEED_MS = 1.5
STOPPED_MIN_S = 3.0


def _runs(t: np.ndarray, mask: np.ndarray, step: float, bridge: float = 0.0) -> list[tuple[float, float]]:
    """(start, end) of runs of True samples; end = last sample time + step. Gaps up to `bridge` are merged."""
    ts = t[mask]
    if len(ts) == 0:
        return []
    cuts = np.flatnonzero(ts[1:] - ts[:-1] - step > bridge + 0.5 * step) + 1
    return [(float(a[0]), float(a[-1]) + step) for a in np.split(ts, cuts)]


def _event(tel: ClipTelemetry, kind: str, t0: float, t1: float, note: str) -> Event:
    return Event(tel.clip, t0, t1, kind, "sensor", DEFAULT_RATING[kind], tel.utc_at(t0), note)


def impact(tel: ClipTelemetry) -> list[Event]:
    g = tel.accl_mag / G
    out = []
    for t0, t1 in _runs(tel.accl_t, g > IMPACT_MIN_G, 0.0, IMPACT_GROUP_S):
        peak = g[(tel.accl_t >= t0) & (tel.accl_t <= t1)].max()
        out.append(_event(tel, "impact", t0, t1, f"{peak:.1f} g"))
    return out


def air(tel: ClipTelemetry) -> list[Event]:
    if len(tel.gps_t) < 2:
        return []
    step = float(np.median(np.diff(tel.gps_t)))
    ok = tel.gps_fix >= 2
    t, alt = tel.gps_t[ok], tel.gps_alt[ok]
    base = np.array([np.median(alt[np.abs(t - ti) <= AIR_BASELINE_HALF_WINDOW_S]) for ti in t])
    height = alt - base
    out = []
    for t0, t1 in _runs(t, height > AIR_MIN_HEIGHT_M, step):
        if AIR_MIN_S <= t1 - t0 <= AIR_MAX_S:
            peak = height[(t >= t0) & (t < t1)].max()
            e = _event(tel, "air", t0, t1, f"{peak:.1f} m")
            e.rating = jump_rating(float(peak))  # same height scale as Surfr jumps
            out.append(e)
    return out


def face(tel: ClipTelemetry) -> list[Event]:
    if len(tel.face_t) < 2:
        return []
    step = float(np.median(np.diff(tel.face_t)))
    return [
        _event(tel, "face", t0, t1, f"{t1 - t0:.1f} s")
        for t0, t1 in _runs(tel.face_t, tel.face_present, step, FACE_BRIDGE_S)
        if t1 - t0 >= FACE_MIN_S
    ]


def stopped(tel: ClipTelemetry) -> list[Event]:
    if len(tel.gps_t) < 2:
        return []
    step = float(np.median(np.diff(tel.gps_t)))
    slow = (tel.gps_fix >= 2) & (tel.gps_speed < STOPPED_MAX_SPEED_MS)
    return [
        _event(tel, "stopped", t0, t1, f"{t1 - t0:.1f} s")
        for t0, t1 in _runs(tel.gps_t, slow, step)
        if t1 - t0 >= STOPPED_MIN_S
    ]


def detect(tel: ClipTelemetry) -> list[Event]:
    events = impact(tel) + air(tel) + face(tel) + stopped(tel)
    return sorted(events, key=lambda e: e.t0)
