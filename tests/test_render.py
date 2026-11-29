import json
import os
import subprocess
from pathlib import Path

import pytest

from kitecut import render
from kitecut.types import Segment

# Folder with real GoPro clips for the integration test; the test is skipped when unset.
SRC = Path(os.environ.get("KITECUT_TEST_CLIPS", "/nonexistent"))
SHORT = "GX011112.MP4"


def S(start, end, rating=1, keep=True, clip="A.MP4"):
    return Segment(clip, start, end, rating=rating, keep=keep)


def test_select_honours_keep_and_min_rating_and_keeps_order():
    # keep=False is the user's veto; min_rating filters by the segment's best event.
    segs = [S(0, 1, rating=1), S(2, 3, rating=3), S(4, 5, rating=3, keep=False), S(6, 7, rating=2)]
    assert render.select(segs, 1) == [segs[0], segs[1], segs[3]]
    assert render.select(segs, 2) == [segs[1], segs[3]]
    assert render.select(segs, 3) == [segs[1]]


def test_render_with_nothing_qualifying_raises_before_touching_disk(tmp_path):
    out = tmp_path / "sub" / "o.mp4"
    with pytest.raises(ValueError, match="nothing to render"):
        render.render([S(0, 1, rating=1)], tmp_path, out, min_rating=2)
    assert not out.parent.exists()


def test_stream_copy_command_maps_only_av_and_keeps_hvc1():
    # GoPro data streams (GPMF, timecode) break concat/QuickTime; hvc1 tag is needed to play in QuickTime.
    cmd = render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), reencode=False)
    s = " ".join(cmd)
    assert "-map 0:v:0 -map 0:a:0" in s and "-c copy" in s and "-tag:v hvc1" in s
    assert "-ss 1.500" in s and "-t 2.200" in s
    assert cmd.index("-ss") < cmd.index("-i")  # fast seek, not decode-from-start
    assert "hevc_videotoolbox" not in s


def test_reencode_command_uses_hardware_hevc_with_hvc1_and_aac():
    s = " ".join(render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), reencode=True))
    assert "-c:v hevc_videotoolbox" in s and "-tag:v hvc1" in s and "-c:a aac" in s
    assert "-c copy" not in s


def test_label_overlay_times_are_piece_relative_in_the_filter():
    # The piece starts at 100 s of the clip, so a label at clip time 103-106 shows at 3-6 s of the piece;
    # using clip seconds would show it at the wrong moment or never.
    seg = Segment("A.MP4", 100.0, 110.0, overlays=[{"t0": 103.0, "t1": 106.0, "text": "x"}])
    cmd = render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200)
    s = " ".join(cmd)
    assert "between(t,3.000,6.000)" in s and "y=H-h-200" in s
    assert cmd.count("-i") == 2 and "-map [v1]" in s


def test_labels_false_leaves_commands_unchanged():
    seg = Segment("A.MP4", 1.5, 3.7, overlays=[{"t0": 2.0, "t1": 3.0, "text": "x"}])
    for re_ in (False, True):
        a = render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), re_)
        assert "-filter_complex" not in a and a.count("-i") == 1
        assert a == render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), re_)


def test_labels_without_preview_leave_commands_unchanged():
    # Preview is opt-in: the full-resolution labelled command must stay exactly as before (no scale, no hwaccel, 60M).
    seg = Segment("A.MP4", 100.0, 110.0, overlays=[{"t0": 103.0, "t1": 106.0, "text": "x"}])
    a = render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200)
    assert a == render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200, preview=False)
    s = " ".join(a)
    assert "scale" not in s and "-hwaccel" not in s and "-b:v 60M" in s


def test_preview_scales_short_side_to_1080_for_portrait_and_landscape():
    # Preview exists to make review renders fast: the short side of the upright picture is 1080 whatever the
    # orientation, so the filter must decide by iw/ih (after autorotate), never hardcode one orientation.
    s = " ".join(render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), True, preview=True))
    assert "-vf scale='if(gt(iw,ih),-2,1080)':'if(gt(iw,ih),1080,-2)'" in s
    assert "-b:v 12M" in s and "60M" not in s


def test_preview_scales_before_labels_so_overlay_runs_on_small_frames():
    seg = Segment("A.MP4", 100.0, 110.0, overlays=[{"t0": 103.0, "t1": 106.0, "text": "x"}])
    cmd = render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200, preview=True)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.index("scale") < graph.index("overlay") and "[v0][1:v]overlay" in graph
    assert "-map [v1]" in " ".join(cmd) and "between(t,3.000,6.000)" in graph


def test_preview_decodes_on_hardware_before_the_input():
    cmd = render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), True, preview=True)
    assert cmd.index("-hwaccel") < cmd.index("-i")  # an input option: after -i it would apply to the output


def test_preview_forces_reencode_and_sizes_labels_for_the_output(tmp_path, monkeypatch):
    # Stream copy cannot scale. Labels are sized from the OUTPUT height (1920 for a 2160x3840 upright source),
    # so they keep the same fraction of the picture as in the full-resolution render.
    (tmp_path / "A.MP4").write_bytes(b"x")
    monkeypatch.setattr(render, "display_size", lambda p: (2160, 3840))
    monkeypatch.setattr(render, "probe_duration", lambda p: 1.0)
    fonts, cmds = [], []
    monkeypatch.setattr(render, "label_png", lambda text, px, out: fonts.append(px))
    monkeypatch.setattr(render, "_run", cmds.append)
    seg = Segment("A.MP4", 0, 1, overlays=[{"t0": 0, "t1": 1, "text": "x"}])
    for kw in ({}, {"preview": True}):
        render.render([seg], tmp_path, tmp_path / "o" / "o.mp4", labels=True, **kw)
    assert fonts == [round(render.LABEL_FONT_FRAC * 3840), round(render.LABEL_FONT_FRAC * 1920)]
    render.render([S(0, 1)], tmp_path, tmp_path / "o" / "p.mp4", preview=True)
    assert "hevc_videotoolbox" in cmds[-2] and "copy" not in cmds[-2]  # [-2] is the cut, [-1] the concat


def test_labels_without_font_fails_clearly_before_touching_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "LABEL_FONT", tmp_path / "nofont.ttf")
    with pytest.raises(FileNotFoundError, match="label font"):
        render.render([S(0, 1)], tmp_path, tmp_path / "o" / "o.mp4", labels=True)
    assert not (tmp_path / "o").exists()


def test_concat_command_does_not_reencode():
    s = " ".join(render.concat_cmd(Path("l.txt"), Path("o.mp4")))
    assert "-f concat" in s and "-c copy" in s and "-tag:v hvc1" in s


def test_missing_source_clip_raises_and_cleans_temp_dir(tmp_path):
    out = tmp_path / "o.mp4"
    with pytest.raises(FileNotFoundError, match="A.MP4"):
        render.render([S(0, 1)], tmp_path / "nosrc", out)
    assert list(tmp_path.iterdir()) == []


def test_ffmpeg_failure_reports_stderr_tail_and_cleans_temp_dir(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "A.MP4").write_bytes(b"not a video")
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="ffmpeg failed") as err:
        render.render([S(0, 1)], tmp_path / "src", out_dir / "o.mp4")
    assert len(str(err.value).splitlines()) > 1  # stderr tail included
    assert list(out_dir.iterdir()) == []  # temp dir removed, nothing written next to sources


def ffprobe(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_tag_string:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


@pytest.mark.skipif(not (SRC / SHORT).exists(), reason="short sample clip not available")
def test_stream_copy_integration_two_segments(tmp_path):
    # Stream copy snaps the START back to the previous keyframe (GoPro: ~1 s apart), so each piece may be
    # up to one GOP longer than requested but never shorter.
    segs = [Segment(SHORT, 1.5, 3.5), Segment(SHORT, 6.3, 8.3)]
    out = render.render(segs, SRC, tmp_path / "o" / "cut.mp4")
    assert out.exists()
    assert [p.name for p in out.parent.iterdir()] == ["cut.mp4"]  # temp dir gone
    info = ffprobe(out)
    types = [s["codec_type"] for s in info["streams"]]
    assert sorted(types) == ["audio", "video"]
    assert next(s for s in info["streams"] if s["codec_type"] == "video")["codec_tag_string"] == "hvc1"
    requested, gop = 4.0, 1.1
    assert requested - 0.1 <= float(info["format"]["duration"]) <= requested + 2 * gop
