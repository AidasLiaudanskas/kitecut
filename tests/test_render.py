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


# --- zoom: follow the filmed rider with a 2x crop ---------------------------------------------

ZOOM = (Path("/t/z.txt"), 1080, 1920)
OTHER = dict(reasons=["jump_other(surfr)"])


def J(start, end, t0, t1, **kw):
    """A jump_other segment whose measured jump (label) spans clip seconds t0-t1."""
    return Segment("A.MP4", start, end, overlays=[{"t0": t0, "t1": t1, "text": "x"}], **OTHER, **kw)


def zoom_render(tmp_path, monkeypatch, seg, pts):
    """Run render() with zoom and a faked tracker; returns (cut commands, tracker calls, command files)."""
    (tmp_path / "A.MP4").write_bytes(b"x")
    monkeypatch.setattr(render, "display_size", lambda p: (2160, 3840))
    monkeypatch.setattr(render, "probe_duration", lambda p: 1.0)
    calls, cmds, texts = [], [], []
    monkeypatch.setattr(render.track, "locate", lambda *a: calls.append(a) or pts)
    monkeypatch.setattr(render, "_run", lambda c: (cmds.append(c), [texts.append(Path(a.split("'")[1]).read_text())
                                                                  for a in c if a.startswith("sendcmd")]))
    monkeypatch.setattr(render.shutil, "rmtree", lambda *a, **k: None)
    render.render([seg], tmp_path, tmp_path / "o" / "o.mp4", zoom=True)
    return cmds[:-1], calls, texts


def test_zoom_implies_preview_and_replaces_the_scale_with_a_crop():
    # Zoomed and unzoomed pieces must both be 1080x1920 to concat, so zoom takes the preview path
    # (hardware decode, 12M) with the moving crop in place of the scale.
    s = " ".join(render.cut_cmd(Path("/src/A.MP4"), S(1.5, 3.7), Path("/o/p.mp4"), True, zoom=ZOOM))
    assert "-vf sendcmd=f='/t/z.txt',crop=1080:1920:0:0" in s and "scale" not in s
    assert "-hwaccel videotoolbox" in s and "-b:v 12M" in s and "hevc_videotoolbox" in s


def test_zoom_none_leaves_every_command_unchanged():
    # Without --zoom the existing renders must not change by a byte.
    seg = Segment("A.MP4", 100.0, 110.0, overlays=[{"t0": 103.0, "t1": 106.0, "text": "x"}])
    args = (Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200)
    for kw in ({}, {"preview": True}):
        assert render.cut_cmd(*args, **kw) == render.cut_cmd(*args, **kw, zoom=None)
    assert "sendcmd" not in " ".join(render.cut_cmd(*args, preview=True))


def test_zoom_crop_runs_before_the_labels_so_they_stay_on_the_1920_high_output():
    seg = Segment("A.MP4", 100.0, 110.0, overlays=[{"t0": 103.0, "t1": 106.0, "text": "x"}])
    cmd = render.cut_cmd(Path("/src/A.MP4"), seg, Path("/o/p.mp4"), True, [Path("/t/l.png")], 200, zoom=ZOOM)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.startswith("[0:v:0]sendcmd=") and graph.index("crop=") < graph.index("overlay=")


def test_sendcmd_uses_comma_form_and_piece_relative_times():
    # A semicolon between the two commands ends the line and drops the second; the piece starts at 100 s of the
    # clip (-ss before -i), so clip time 102.5 is 2.5 s into the piece.
    text = render.zoom_commands([(102.5, 1080, 1920)], S(100, 110), (1080, 1920), (2160, 3840))
    assert text == "2.5000 crop x 540, crop y 960;\n"


def test_crop_path_is_clamped_inside_the_frame():
    # A rider at the frame edge must not push the window outside it: crop would fail or show black.
    text = render.zoom_commands([(0, 0, 0), (1, 2160, 3840)], S(0, 2), (1080, 1920), (2160, 3840))
    assert text.splitlines() == ["0.0000 crop x 0, crop y 0;", "1.0000 crop x 1080, crop y 1920;"]


def test_only_jump_other_segments_are_tracked(tmp_path, monkeypatch):
    # First-person jumps film the camera carrier: there is no distant rider to follow, so no zoom and no tracking.
    seg = Segment("A.MP4", 0, 2, overlays=[{"t0": 0, "t1": 2, "text": "x"}], reasons=["jump_self(surfr)"])
    cmds, calls, _ = zoom_render(tmp_path, monkeypatch, seg, [(0, 1, 1)] * 20)
    assert calls == [] and "sendcmd" not in " ".join(cmds[0]) and "scale=" in " ".join(cmds[0])


def test_segment_without_a_measured_jump_is_never_zoomed(tmp_path, monkeypatch, capsys):
    # Haiku-only segments have no label window: tracking them locked onto the carrier's own kite, a fist, spray.
    cmds, calls, _ = zoom_render(tmp_path, monkeypatch, Segment("A.MP4", 0, 2, **OTHER), [(0, 1, 1)] * 20)
    assert calls == [] and "sendcmd" not in " ".join(cmds[0])
    assert "no measured jump" in capsys.readouterr().out


def test_tracking_is_limited_to_the_jump_window_and_outside_detections_cannot_steer(tmp_path, monkeypatch):
    # The tracker locks onto the carrier's hands when the rider is not jumping, so it only sees
    # [label start - ZOOM_LEAD_S, label end] and the zoomed span stays inside it, pad included.
    seg = J(100, 130, 110, 120)
    calls = []
    monkeypatch.setattr(render.track, "locate", lambda path, t0, t1, fps: calls.append((t0, t1)) or
                        [(t, 1000, 1500, 100) for t in [t0 + 0.1 * k for k in range(20)] + [t1 - 0.1]])
    parts = render._zoom_plan(tmp_path / "A.MP4", seg, (2160, 3840), tmp_path / "z.txt")
    assert calls == [(110 - render.ZOOM_LEAD_S, 120)]
    zoomed = next(p for p, z in parts if z)
    assert 108 <= zoomed.start and zoomed.end <= 120


def plan(monkeypatch, tmp_path, seg, times):
    monkeypatch.setattr(render, "ZOOM_MIN_DETECTIONS", 10)  # these tests are about where the zoom goes, not the tuned threshold
    monkeypatch.setattr(render.track, "locate", lambda path, t0, t1, fps: [(t, 1000, 1500, 100) for t in times if t0 <= t <= t1])
    return render._zoom_plan(tmp_path / "A.MP4", seg, (2160, 3840), tmp_path / "z.txt")


def spans(parts):
    return [(p.start, p.end, z is not None) for p, z in parts]


def test_picture_outside_the_tracked_span_is_plain_preview(tmp_path, monkeypatch):
    # A crop held on empty sky or water before/after the rider is worse than no zoom: only the tracked span
    # (padded by ZOOM_PAD_S, since the rider is still in the crop just outside it) is zoomed.
    parts = plan(monkeypatch, tmp_path, J(0, 30, 8, 20), [8 + 0.4 * k for k in range(11)])
    assert spans(parts) == [(0, 7.5, False), (7.5, 12.5, True), (12.5, 30, False)]
    assert all("sendcmd" not in " ".join(render.cut_cmd(Path("A"), p, Path("o"), True, zoom=z)) for p, z in parts if z is None)


def test_sub_pieces_tile_the_segment_exactly(tmp_path, monkeypatch):
    # Audio and the concat stay continuous only if the pieces cover the segment with no gap or overlap.
    seg = J(3.25, 17.8, 8, 14)
    parts = plan(monkeypatch, tmp_path, seg, [7 + 0.5 * k for k in range(11)])
    assert len(parts) == 3 and parts[0][0].start == seg.start and parts[-1][0].end == seg.end
    assert all(a[0].end == b[0].start for a, b in zip(parts, parts[1:]))


def test_short_plain_leftovers_are_absorbed_into_the_zoom(tmp_path, monkeypatch):
    # A plain piece under ZOOM_MIN_PLAIN_S would be a flash between two zoomed views: extend the zoom instead
    # (the window is snapped to the segment edge first, so the extension is tracked, not held).
    assert spans(plan(monkeypatch, tmp_path, J(0, 12, 2.4, 11.7), [0.2 + k for k in range(12)])) == [(0, 12, True)]
    assert spans(plan(monkeypatch, tmp_path, J(0, 12, 2.5, 11.7), [1.2 + k for k in range(11)])) == [(0, 0.5, False), (0.5, 12, True)]


def test_a_label_spanning_the_cut_is_in_both_pieces_with_piece_relative_times(tmp_path, monkeypatch):
    # Label 8-16 s of the clip with cuts at 4.5 and 12.5 s: each piece shows it for its own part, so it is
    # on screen continuously (same size and position, no gap, no double), and a label outside a piece is left out.
    seg = Segment("A.MP4", 0, 20, overlays=[{"t0": 0.5, "t1": 2.0, "text": "early"}, {"t0": 8.0, "t1": 16.0, "text": "x"}], **OTHER)
    pieces = [p for p, _ in plan(monkeypatch, tmp_path, seg, [5 + 0.5 * k for k in range(15)])]
    assert [[o["text"] for o in p.overlays] for p in pieces] == [["early"], ["x"], ["x"]]

    def window(sub):
        graph = " ".join(render.cut_cmd(Path("A"), sub, Path("o"), True, [Path("l.png")] * len(sub.overlays), 5))
        return graph.split("between(t,")[1].split(")")[0]
    assert [window(p) for p in pieces] == ["0.500,2.000", "3.500,11.500", "0.000,3.500"]


def test_zoom_is_skipped_when_half_the_frame_is_not_the_preview_size(tmp_path, monkeypatch, capsys):
    # A 1920x1080 source would crop to 960x540 while the preview is 1080 on the short side: mismatched pieces.
    (tmp_path / "A.MP4").write_bytes(b"x")
    monkeypatch.setattr(render, "display_size", lambda p: (1920, 1080))
    monkeypatch.setattr(render.track, "locate", lambda *a: pytest.fail("tracker must not run"))
    parts = render._zoom_plan(tmp_path / "A.MP4", Segment("A.MP4", 0, 2, **OTHER), (1920, 1080), tmp_path / "z.txt")
    assert [z for _, z in parts] == [None]
    assert "not zoomed" in capsys.readouterr().out
