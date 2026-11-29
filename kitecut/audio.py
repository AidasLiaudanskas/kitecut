"""Per-second loudness and wind-rumble features from a clip's audio."""

import subprocess
from pathlib import Path

import numpy as np

from .types import AudioFeatures

SAMPLE_RATE = 16000
WIND_CUTOFF_HZ = 300
_FLOOR_DB = -120.0  # reported for digital silence


def _db(power: np.ndarray) -> np.ndarray:
    return np.where(power > 0, 10 * np.log10(np.maximum(power, 1e-30)), _FLOOR_DB)


def features(path: Path) -> AudioFeatures:
    path = Path(path)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    n = len(x) // SAMPLE_RATE + (len(x) % SAMPLE_RATE > 0)
    rms, wind = np.empty(n), np.empty(n)
    low = np.fft.rfftfreq(SAMPLE_RATE, 1 / SAMPLE_RATE) < WIND_CUTOFF_HZ
    for i in range(n):
        w = x[i * SAMPLE_RATE : (i + 1) * SAMPLE_RATE]
        rms[i] = _db(np.mean(w**2))
        # Parseval: mean power of the low band = sum |X_k|^2 (both halves) / N^2; rfft halves count twice except DC.
        spec = np.abs(np.fft.rfft(w, SAMPLE_RATE)) ** 2
        weights = np.full(len(spec), 2.0)
        weights[0] = 1.0
        wind[i] = _db((spec[low] * weights[low]).sum() / SAMPLE_RATE**2)
    return AudioFeatures(clip=path.name, t=np.arange(n, dtype=float), rms=rms, wind=wind)
