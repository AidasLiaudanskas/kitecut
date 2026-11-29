"""Sensor-based event detectors. Thresholds are module constants: tune them here."""

import numpy as np

from .types import DEFAULT_RATING, AudioFeatures, ClipTelemetry, Event, jump_rating

G = 9.80665

IMPACT_MIN_G = 4.0  # accelerometer peak that counts as a hit
IMPACT_GROUP_S = 1.0  # peaks closer than this are one event

AIR_MIN_HEIGHT_M = 2.0  # GPS altitude above the local baseline
AIR_BASELINE_HALF_WINDOW_S = 10.0  # rolling median of altitude over +-this
AIR_MIN_S = 0.5
AIR_MAX_S = 15.0

FACE_MIN_S = 1.5
FACE_BRIDGE_S = 1.2  # gap bridged between face payloads; one missing 1 s payload leaves a ~1 s gap

# Talking to camera = speech next to a face run. Measured 2026-11-28 on 20 clips (1782 s), Silero VAD per second:
# plain loudness did not separate talking from wind, the VAD does but misses a lot (wind masks the voice).
SPEECH_PROB_MIN = 0.5  # Silero's own default; 1.0% of seconds with no face and no Haiku talking reach it (16 of 1679)
SPEECH_MIN_S = 2  # speech seconds needed per moment; one lone hit is chance (12% of face-only seconds hit it, 8 of 66)
SPEECH_NEAR_FACE_S = 2.0  # speech this close to a face run counts; the edges of the two rarely line up
SPEECH_BRIDGE_S = 2.0  # pauses inside a talk; the speech seconds of one talk had 1-2 s gaps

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


def talking(tel: ClipTelemetry, aud: AudioFeatures) -> list[Event]:
    """Face runs with enough speech in or next to them, widened to cover the speech. Speech alone is not enough:
    without a face the VAD fired on 1-5 s stretches only, and nothing says who was talking."""
    speech = aud.speech >= SPEECH_PROB_MIN
    runs = _runs(aud.t, speech, 1.0, SPEECH_BRIDGE_S)
    spans: list[list[float]] = []
    for f in face(tel):
        lo, hi = f.t0 - SPEECH_NEAR_FACE_S, f.t1 + SPEECH_NEAR_FACE_S
        if (speech & (aud.t + 1.0 > lo) & (aud.t < hi)).sum() < SPEECH_MIN_S:
            continue
        t0, t1 = f.t0, f.t1
        for a, b in runs:
            if b > lo and a < hi:
                t0, t1 = min(t0, a), max(t1, b)
        if spans and t0 <= spans[-1][1]:  # two face runs sharing one stretch of speech are one moment
            spans[-1][1] = max(spans[-1][1], t1)
        else:
            spans.append([t0, t1])
    out = []
    for t0, t1 in spans:
        t1 = min(t1, tel.duration)  # speech seconds are whole seconds, the clip may end mid-second
        inside = (aud.t + 1.0 > t0) & (aud.t < t1)
        out.append(_event(tel, "talking_to_camera", t0, t1,
                          f"{int((speech & inside).sum())} s speech (peak p {aud.speech[inside].max():.2f}) "
                          f"with face, {t1 - t0:.1f} s"))
    return out


def detect(tel: ClipTelemetry, aud: AudioFeatures | None = None) -> list[Event]:
    events = impact(tel) + air(tel) + face(tel) + stopped(tel) + (talking(tel, aud) if aud is not None else [])
    return sorted(events, key=lambda e: e.t0)
