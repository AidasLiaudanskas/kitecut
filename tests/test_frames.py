import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from kitecut import frames
from kitecut.types import Frame


def fake_ffmpeg(times, calls):
    """Stand-in for ffmpeg: writes one tiny JPEG per time and reports showinfo lines on stderr."""

    def run(cmd, **kw):
        calls.append(cmd)
        pattern = cmd[-1]
        for i in range(len(times)):
            Image.new("RGB", (64, 36), "gray").save(Path(pattern % (i + 1)))
        err = "\n".join(f"[Parsed_showinfo_1 @ 0x1] n: {i} pts: 1 pts_time:{t} duration: 1" for i, t in enumerate(times))
        return subprocess.CompletedProcess(cmd, 0, "", "[hevc @ 0x1] PPS changed between slices.\n" + err)

    return run


def test_frame_times_are_the_real_keyframe_timestamps_not_multiples_of_fps(tmp_path, monkeypatch):
    # A keyframe gap (or a clip not starting at 0) must not shift labels onto the wrong moment in the cut.
    calls = []
    monkeypatch.setattr(frames.subprocess, "run", fake_ffmpeg([0.0, 1.001, 3.5, 4.5], calls))
    out = frames.extract(Path("/x/GX010001.MP4"), tmp_path)
    assert [f.t for f in out] == [0.0, 1.001, 3.5, 4.5]
    assert all(f.clip == "GX010001.MP4" and f.path.exists() for f in out)
    assert "nokey" in calls[0]  # keyframe-only decode is the whole point: 4K decode of every frame is far slower


def test_second_extract_hits_cache_without_running_ffmpeg(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(frames.subprocess, "run", fake_ffmpeg([0.0, 1.0], calls))
    first = frames.extract(Path("/x/GX010001.MP4"), tmp_path)
    second = frames.extract(Path("/x/GX010001.MP4"), tmp_path)
    assert len(calls) == 1 and first == second


def test_cache_is_not_reused_for_a_different_width(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(frames.subprocess, "run", fake_ffmpeg([0.0, 1.0], calls))
    frames.extract(Path("/x/GX010001.MP4"), tmp_path, width=768)
    frames.extract(Path("/x/GX010001.MP4"), tmp_path, width=384)
    assert len(calls) == 2


def test_lower_fps_thins_keyframes(tmp_path, monkeypatch):
    monkeypatch.setattr(frames.subprocess, "run", fake_ffmpeg([0.0, 1.0, 2.0, 3.0, 4.0], []))
    assert [f.t for f in frames.extract(Path("/x/a.MP4"), tmp_path, fps=0.5)] == [0.0, 2.0, 4.0]


def test_fps_above_keyframe_rate_is_rejected_rather_than_silently_wrong(tmp_path):
    with pytest.raises(ValueError):
        frames.extract(Path("/x/a.MP4"), tmp_path, fps=2.0)


def make_frames(tmp_path, clip, n, t0=0.0):
    out = []
    for i in range(n):
        p = tmp_path / f"{clip}_{i}.jpg"
        Image.new("RGB", (64, 36), (i * 20, 0, 0)).save(p)
        out.append(Frame(clip, t0 + i, p))
    return out


def test_sheets_never_mix_clips_and_last_one_may_be_partial(tmp_path):
    # Labels are mapped back by tile position within a sheet, so one stray tile from another clip would mislabel it.
    fs = make_frames(tmp_path, "A.MP4", 7) + make_frames(tmp_path, "B.MP4", 2, t0=100)
    sheets = frames.contact_sheets(fs, tmp_path / "out")
    assert [(s.clip, len(s.times)) for s in sheets] == [("A.MP4", 6), ("A.MP4", 1), ("B.MP4", 2)]
    assert sheets[0].times == [0, 1, 2, 3, 4, 5]
    assert sheets[2].times == [100, 101]
    assert all(s.path.exists() for s in sheets)


def test_sheet_names_are_deterministic_and_per_clip(tmp_path):
    fs = make_frames(tmp_path, "GX010001.MP4", 7)
    a = [s.path.name for s in frames.contact_sheets(fs, tmp_path / "o1")]
    b = [s.path.name for s in frames.contact_sheets(fs, tmp_path / "o2")]
    assert a == b == ["GX010001_sheet000.jpg", "GX010001_sheet001.jpg"]


def test_tiles_are_laid_out_row_major_with_burned_in_labels(tmp_path):
    fs = make_frames(tmp_path, "A.MP4", 6, t0=59)
    sheet = frames.contact_sheets(fs, tmp_path / "out", cols=3, rows=2)[0]
    im = Image.open(sheet.path)
    tw = frames.TILE_WIDTH
    assert im.size == (3 * tw, 2 * round(tw * 36 / 64))
    th = im.height // 2
    # tile k carries red level 20*k in its (unlabelled) bottom-right area -> row-major order
    reds = [im.getpixel(((k % 3) * tw + tw - 5, (k // 3) * th + th - 5))[0] for k in range(6)]
    assert reds == sorted(reds) and reds[0] < reds[5]
    # the label region of tile 1 must contain bright text pixels over the dark-red tile
    assert max(im.getpixel((x, 20))[1] for x in range(0, 120)) > 200
