from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from kitecut.types import ClipTelemetry

T0_EPOCH = datetime(2026, 11, 28, 17, 0, 0, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def make_tel():
    """Synthetic 60 s clip: still-at-1g accelerometer, 10 Hz GPS at 5 m/s, flat altitude, no faces."""

    def make(name="GX010001.MP4", duration=60.0, utc_start=T0_EPOCH, **over) -> ClipTelemetry:
        gps_t = np.arange(0, duration, 0.1)
        m = len(gps_t)
        face_t = np.arange(0, duration, 1.0)
        fields = dict(
            clip=name, path=Path(name), duration=duration,
            accl_t=np.arange(0, duration, 0.005), accl_mag=np.full(int(duration / 0.005), 9.81),
            gps_t=gps_t, gps_utc=utc_start + gps_t, gps_lat=np.full(m, 35.0), gps_lon=np.full(m, -75.0),
            gps_alt=np.zeros(m), gps_speed=np.full(m, 5.0), gps_fix=np.full(m, 3.0),
            face_t=face_t, face_present=np.zeros(len(face_t), bool),
        )
        fields.update(over)
        return ClipTelemetry(**fields)

    return make
