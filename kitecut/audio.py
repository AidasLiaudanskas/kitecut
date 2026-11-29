"""Per-second loudness, wind-rumble and speech-probability features from a clip's audio."""

import subprocess
from pathlib import Path

import numpy as np

from .types import AudioFeatures

SAMPLE_RATE = 16000
WIND_CUTOFF_HZ = 300
VAD_CHUNK = 512  # Silero VAD takes exactly 512 samples (32 ms) per call
# Every one of the 20 clips measured on 2026-11-28 has a VAD peak (0.3-0.8) at 0.13-0.2 s: the recording-start
# sound, not speech. Ignore the first half second.
SPEECH_SKIP_START_S = 0.5
_FLOOR_DB = -120.0  # reported for digital silence


def _db(power: np.ndarray) -> np.ndarray:
    return np.where(power > 0, 10 * np.log10(np.maximum(power, 1e-30)), _FLOOR_DB)


def _chunk_probs(pcm: bytes) -> np.ndarray:
    """Silero VAD speech probability of each consecutive 32 ms chunk of 16 kHz mono s16le audio.

    The only place that touches the model (pysilero-vad bundles Silero v6 weights in its wheel; no torch).
    """
    from pysilero_vad import SileroVoiceActivityDetector

    if len(pcm) < 2 * VAD_CHUNK:
        return np.empty(0)
    return np.array(list(SileroVoiceActivityDetector().process_chunks(pcm)))


def _speech_per_second(pcm: bytes, n: int) -> np.ndarray:
    """Highest chunk probability inside each of n one-second windows (max, not mean: inside Haiku-talking seconds the median max was 0.12 against a median mean of 0.03)."""
    p = _chunk_probs(pcm)
    start = np.arange(len(p)) * VAD_CHUNK / SAMPLE_RATE
    p = np.where(start < SPEECH_SKIP_START_S, 0.0, p)
    out = np.zeros(n)
    np.maximum.at(out, np.minimum(start.astype(int), n - 1), p)
    return out


def features(path: Path) -> AudioFeatures:
    path = Path(path)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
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
    return AudioFeatures(clip=path.name, t=np.arange(n, dtype=float), rms=rms, wind=wind,
                         speech=_speech_per_second(raw, n))
