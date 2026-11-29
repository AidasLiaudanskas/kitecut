import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from kitecut import classify
from kitecut.types import Sheet


def make_sheet(tmp_path, clip="A.MP4", n=6, shade=10, t0=0.0):
    p = tmp_path / f"{Path(clip).stem}_{shade}.jpg"
    Image.new("RGB", (30, 30), (shade, shade, shade)).save(p)
    return Sheet(clip, p, [t0 + i for i in range(n)])


def reply(labels, fence=False):
    body = json.dumps([{"label": l, "confidence": 0.9} for l in labels])
    text = f"```json\n{body}\n```" if fence else body
    return json.dumps({"is_error": False, "result": text})


class FakeClaude:
    """Records calls; `replies` is a list of stdout strings (or a callable cmd -> stdout)."""

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        out = self.replies(cmd) if callable(self.replies) else self.replies[min(len(self.calls), len(self.replies)) - 1]
        return subprocess.CompletedProcess(cmd, 0, out, "")


def test_cached_sheet_makes_no_subprocess_call(tmp_path, monkeypatch):
    # Haiku calls are the slow, metered part: an interrupted or repeated run must resume for free.
    fake = FakeClaude([reply(["cruising"] * 6)])
    monkeypatch.setattr(classify.subprocess, "run", fake)
    sheet = make_sheet(tmp_path)
    first = classify.classify_sheets([sheet], tmp_path)
    second = classify.classify_sheets([sheet], tmp_path)
    assert len(fake.calls) == 1 and first == second


def test_changed_image_bytes_invalidate_the_cache(tmp_path, monkeypatch):
    fake = FakeClaude([reply(["cruising"] * 6)])
    monkeypatch.setattr(classify.subprocess, "run", fake)
    classify.classify_sheets([make_sheet(tmp_path, shade=10)], tmp_path)
    s = make_sheet(tmp_path, shade=10)
    Image.new("RGB", (30, 30), (200, 0, 0)).save(s.path)
    classify.classify_sheets([s], tmp_path)
    assert len(fake.calls) == 2


def test_fenced_reply_is_parsed_and_labels_map_to_tile_times_of_the_right_clip(tmp_path, monkeypatch):
    # Tile i of a sheet is clip time sheet.times[i]; mixing this up would cut the wrong seconds.
    def by_path(cmd):
        return reply(["jump_self", "crash"] if "B_20" in cmd[-1] else ["cruising"] * 6, fence="B_20" in cmd[-1])

    monkeypatch.setattr(classify.subprocess, "run", FakeClaude(by_path))
    a = make_sheet(tmp_path, "A.MP4", 6, shade=10)
    b = make_sheet(tmp_path, "B.MP4", 2, shade=20, t0=100)
    labels = classify.classify_sheets([a, b], tmp_path, concurrency=2)
    assert [(l.clip, l.t, l.label) for l in labels[6:]] == [("B.MP4", 100, "jump_self"), ("B.MP4", 101, "crash")]
    assert {l.label for l in labels[:6]} == {"cruising"} and all(l.clip == "A.MP4" for l in labels[:6])


@pytest.mark.parametrize(
    "bad",
    [
        json.dumps({"is_error": False, "result": "I cannot see an image."}),
        json.dumps({"is_error": False, "result": '[{"label": "dancing", "confidence": 1}] '}),  # not in FRAME_LABELS
        json.dumps({"is_error": False, "result": reply(["other"] * 3)}),  # wrong tile count
        "not json at all",
        json.dumps({"is_error": True, "result": "overloaded"}),
    ],
)
def test_garbled_reply_degrades_to_other_after_one_retry_without_raising(tmp_path, monkeypatch, bad):
    fake = FakeClaude([bad])
    monkeypatch.setattr(classify.subprocess, "run", fake)
    labels = classify.classify_sheets([make_sheet(tmp_path)], tmp_path)
    assert len(fake.calls) == 2  # exactly one retry
    assert [(l.label, l.confidence) for l in labels] == [("other", 0.0)] * 6
    assert not list(tmp_path.glob("classify/*.json"))  # a failure is not cached, so a rerun tries again


def test_retry_recovers_from_a_single_bad_reply(tmp_path, monkeypatch):
    fake = FakeClaude(["garbage", reply(["face"] * 6)])
    monkeypatch.setattr(classify.subprocess, "run", fake)
    labels = classify.classify_sheets([make_sheet(tmp_path)], tmp_path)
    assert len(fake.calls) == 2 and {l.label for l in labels} == {"face"}


def test_timeout_is_treated_as_a_failure_not_a_crash(tmp_path, monkeypatch):
    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(classify.subprocess, "run", boom)
    labels = classify.classify_sheets([make_sheet(tmp_path)], tmp_path)
    assert {l.label for l in labels} == {"other"}


def test_confidence_is_clamped_to_unit_range():
    out = classify._parse('[{"label": "crash", "confidence": 7}]', 1)
    assert out == [("crash", 1.0)]
