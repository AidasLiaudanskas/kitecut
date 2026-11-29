import os
import struct
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kitecut import telemetry

# Folder with real GoPro clips for the integration test; the test is skipped when unset.
REAL = Path(os.environ.get("KITECUT_TEST_CLIPS", "/nonexistent")) / "GX011106.MP4"


def _klv(key: bytes, t: str, ss: int, rp: int, payload: bytes) -> bytes:
    pad = (-len(payload)) % 4
    return key + t.encode() + bytes([ss]) + struct.pack(">H", rp) + payload + b"\0" * pad


def test_klv_walk_respects_4_byte_padding():
    # A 3-byte payload is padded to 4; if the walker ignored padding, the next key would be misread
    # and every telemetry stream after an odd-sized item would silently vanish.
    d = _klv(b"AAAA", "c", 1, 3, b"abc") + _klv(b"BBBB", "S", 2, 1, struct.pack(">H", 7))
    items = list(telemetry._klv(d))
    assert [i[0] for i in items] == [b"AAAA", b"BBBB"]
    assert items[1][5] == 2


def test_klv_nested_container_range():
    inner = _klv(b"SCAL", "s", 2, 1, struct.pack(">h", 100))
    d = _klv(b"DEVC", "\0", 1, len(inner), inner) + _klv(b"NEXT", "c", 1, 1, b"x")
    (devc, nxt) = list(telemetry._klv(d))
    assert devc[0] == b"DEVC" and nxt[0] == b"NEXT"
    assert [i[0] for i in telemetry._klv(d, devc[4], devc[4] + devc[5])] == [b"SCAL"]


@pytest.mark.skipif(not REAL.exists(), reason="real GoPro clip not available")
def test_real_clip_rates_and_utc():
    tel = telemetry.load(REAL)
    assert tel.clip == "GX011106.MP4"
    assert 11 < tel.duration < 13
    # HERO13 samples accel at ~200 Hz and GPS at 10 Hz; wrong timing spreads would break event times.
    assert 190 < len(tel.accl_t) / tel.duration < 205
    assert 9 < len(tel.gps_t) / tel.duration < 11
    assert (tel.gps_fix >= 3).all()
    assert 8 < tel.accl_mag[:200].mean() < 12  # SCAL applied: roughly 1 g, in m/s^2
    assert tel.accl_t[0] == 0 and tel.accl_t[-1] < tel.duration
    assert tel.gps_t[-1] < tel.duration
    utc = datetime.fromtimestamp(tel.gps_utc[0], timezone.utc)
    assert utc.date().isoformat() == "2026-11-28"
    assert tel.utc_at(0.0).startswith("2026-11-28T")
    assert 35 < tel.gps_lat[0] < 36 and -76 < tel.gps_lon[0] < -75
    assert len(tel.face_t) == len(tel.face_present) and len(tel.face_t) > 0
