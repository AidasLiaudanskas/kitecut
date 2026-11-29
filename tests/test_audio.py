import subprocess
from types import SimpleNamespace

import numpy as np

from kitecut import audio

CHUNKS_PER_S = audio.SAMPLE_RATE // audio.VAD_CHUNK  # 31 whole chunks per second


def _fake_probs(monkeypatch, probs):
    monkeypatch.setattr(audio, "_chunk_probs", lambda pcm: np.asarray(probs, float))


def test_speech_is_the_loudest_chunk_of_the_second_not_the_average(monkeypatch):
    # Measured: inside talking the median per-second max was 0.12 and the mean 0.03. The voice comes in
    # bursts between wind gusts, so averaging a second would make every real talk look like silence.
    probs = np.zeros(CHUNKS_PER_S * 6)
    probs[CHUNKS_PER_S * 3 + 7] = 0.8
    _fake_probs(monkeypatch, probs)
    speech = audio._speech_per_second(b"", 6)
    assert speech[3] == 0.8 and speech.sum() == 0.8


def test_recording_start_sound_is_not_speech(monkeypatch):
    # All 20 measured clips peak at 0.3-0.8 about 0.15 s in (the start sound). Left in, every clip would
    # start with a fake speech second, and a face at the start of a clip would then look like talking.
    probs = np.zeros(CHUNKS_PER_S * 3)
    probs[4] = 0.9
    _fake_probs(monkeypatch, probs)
    assert audio._speech_per_second(b"", 3).max() == 0.0
    probs[CHUNKS_PER_S + 2] = 0.9  # the same sound later on is kept
    _fake_probs(monkeypatch, probs)
    assert audio._speech_per_second(b"", 3)[1] == 0.9


def test_speech_array_matches_the_clip_length_even_when_audio_is_tiny_or_ragged(monkeypatch):
    # Short or odd audio must not crash analyze or misalign seconds with AudioFeatures.t.
    _fake_probs(monkeypatch, np.empty(0))
    assert audio._speech_per_second(b"", 2).tolist() == [0.0, 0.0]
    assert len(audio._speech_per_second(b"", 0)) == 0
    _fake_probs(monkeypatch, np.full(CHUNKS_PER_S * 3 + 20, 0.6))  # chunks spill past the last whole second
    assert len(audio._speech_per_second(b"", 3)) == 3


def test_features_decodes_audio_only_and_fills_speech(monkeypatch):
    # Another heavy video job may be running: the decode must never touch the video stream (-vn).
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        pcm = (np.random.default_rng(0).normal(0, 1000, audio.SAMPLE_RATE * 3 + 100)).astype("<i2").tobytes()
        return SimpleNamespace(stdout=pcm)

    monkeypatch.setattr(subprocess, "run", run)
    _fake_probs(monkeypatch, np.full(CHUNKS_PER_S * 3, 0.7))
    feats = audio.features("GX010001.MP4")
    assert "-vn" in seen["cmd"]
    assert feats.clip == "GX010001.MP4"
    assert len(feats.t) == len(feats.rms) == len(feats.wind) == len(feats.speech) == 4
    assert feats.speech[1] == 0.7
