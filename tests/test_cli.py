import json
from pathlib import Path

import pytest

import numpy as np

from kitecut import audio, classify, cli, events, frames, segments, telemetry
from kitecut.types import AudioFeatures, Event, Frame, FrameLabel, Sheet


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "my clips"
    d.mkdir()
    for n in ("B.MP4", "A.mp4"):
        (d / n).write_bytes(b"")
    (d / "notes.txt").write_text("x")
    return d


@pytest.fixture
def fakes(monkeypatch, make_tel):
    """Fake the library entry points: no ffmpeg, no claude. Records calls."""
    calls = {"extract": 0, "classify": 0, "sheets": []}
    monkeypatch.setattr(telemetry, "load", lambda p: make_tel(p.name, 60.0))
    monkeypatch.setattr(events, "detect", lambda tel, aud=None: [Event(tel.clip, 10.0, 11.0, "impact", "sensor", 1)])
    monkeypatch.setattr(audio, "features", lambda p: AudioFeatures(p.name, *[np.zeros(60)] * 4))

    def extract(path, cache_dir, **kw):
        calls["extract"] += 1
        return [Frame(path.name, float(t), cache_dir / f"{t}.jpg") for t in range(60)]

    def sheets(frs, out_dir, **kw):
        calls["sheets"].append((out_dir, [f.t for f in frs]))
        return [Sheet(frs[0].clip, out_dir / "s.jpg", [f.t for f in frs])]

    def classify_sheets(shs, cache_dir, **kw):
        calls["classify"] += 1
        return [FrameLabel(s.clip, 30.0, "jump_other", 0.9) for s in shs if s.clip == "A.mp4"]

    monkeypatch.setattr(frames, "extract", extract)
    monkeypatch.setattr(frames, "contact_sheets", sheets)
    monkeypatch.setattr(classify, "classify_sheets", classify_sheets)
    return calls


def run_analyze(src, out, *extra):
    return cli.main(["analyze", str(src), "--out", str(out), *extra])


def test_no_vision_never_touches_frames_or_claude(src, tmp_path, fakes):
    # Vision costs Claude usage; --no-vision must be a guaranteed free path.
    assert run_analyze(src, tmp_path / "o", "--no-vision") == 0
    assert fakes["extract"] == 0 and fakes["classify"] == 0 and fakes["sheets"] == []
    assert not (tmp_path / "o" / "candidates").exists()


def test_analyze_writes_files_other_commands_depend_on(src, tmp_path, fakes):
    out = tmp_path / "o"
    assert run_analyze(src, out) == 0
    for name in ("labels.csv", "clips.json", "segments.json"):
        assert (out / name).exists()
    info = json.loads((out / "clips.json").read_text())
    assert Path(info["source_dir"]) == src.resolve()
    assert set(info["clips"]) == {"A.mp4", "B.MP4"}  # sorted clips, non-video files ignored
    assert info["clips"]["A.mp4"]["duration"] == 60.0 and info["clips"]["A.mp4"]["utc_start"].endswith("Z")
    rows = segments.read_labels_csv(out / "labels.csv")
    assert [(e.clip, e.t0) for e in rows] == sorted((e.clip, e.t0) for e in rows)


def test_haiku_events_get_utc_of_their_t0(src, tmp_path, fakes):
    # Step 2 aligns haiku and surfr events on UTC, so haiku rows must carry one.
    out = tmp_path / "o"
    run_analyze(src, out)
    haiku = [e for e in segments.read_labels_csv(out / "labels.csv") if e.source == "haiku"]
    assert haiku and all(e.utc for e in haiku)
    assert haiku[0].utc.endswith("17:00:30.000Z")  # fake clip starts 17:00:00, event at t0=30


def test_candidate_sheets_get_own_folders_and_window(src, tmp_path, fakes):
    # contact_sheets names files by clip stem only, so two candidates of one clip need own folders;
    # each candidate shows only frames in [t0-2, t1+2].
    out = tmp_path / "o"
    run_analyze(src, out)
    cand = {d.name: ts for d, ts in fakes["sheets"] if d.parent.name == "candidates"}
    assert set(cand) == {"A_0010.0_impact", "A_0030.0_jump_other", "B_0010.0_impact"}
    assert cand["A_0010.0_impact"] == [8.0, 9.0, 10.0, 11.0, 12.0, 13.0]


def test_rating_zero_events_get_no_candidate_sheet(src, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(events, "detect", lambda tel, aud=None: [Event(tel.clip, 10.0, 11.0, "stopped", "sensor", 0)])
    monkeypatch.setattr(classify, "classify_sheets", lambda shs, cache_dir, **kw: [])
    run_analyze(src, tmp_path / "o")
    assert not [d for d, _ in fakes["sheets"] if d.parent.name == "candidates"]


def test_cut_after_hand_edit_drops_zero_rated_footage(src, tmp_path, fakes, capsys):
    # The main editing loop: set a row's rating to 0 in labels.csv, run cut, that footage is gone.
    out = tmp_path / "o"
    run_analyze(src, out, "--no-vision")
    before = segments.read_segments_json(out / "segments.json")
    assert {s.clip for s in before} == {"A.mp4", "B.MP4"}
    csv_path = out / "labels.csv"
    lines = csv_path.read_text().splitlines()
    assert lines[1].startswith("A.mp4")
    lines[1] = lines[1].replace(",impact,1,", ",impact,0,")
    csv_path.write_text("\n".join(lines) + "\n")
    assert cli.main(["cut", str(csv_path)]) == 0
    after = segments.read_segments_json(out / "segments.json")
    assert {s.clip for s in after} == {"B.MP4"}
    assert "kept 8 s" in capsys.readouterr().out.splitlines()[-2]


def test_cut_uses_pre_post_options(src, tmp_path, fakes):
    out = tmp_path / "o"
    run_analyze(src, out, "--no-vision")
    cli.main(["cut", str(out / "labels.csv"), "--pre", "1", "--post", "1"])
    s = segments.read_segments_json(out / "segments.json")[0]
    assert (s.start, s.end) == (9.0, 12.0)


def test_errors_are_one_line_not_tracebacks(src, tmp_path, fakes, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["analyze", str(empty)]) == 1
    assert "no .MP4 clips" in capsys.readouterr().err

    out = tmp_path / "o"
    run_analyze(src, out, "--no-vision")
    (out / "clips.json").unlink()
    assert cli.main(["cut", str(out / "labels.csv")]) == 1
    assert "clips.json" in capsys.readouterr().err

    (out / "clips.json").write_text(json.dumps({"source_dir": str(src), "clips": {}}))
    (out / "labels.csv").write_text("clip,t0,t1,kind,rating,source,utc,note\nA.mp4,x,2,impact,1,user,,\n")
    assert cli.main(["cut", str(out / "labels.csv")]) == 1
    err = capsys.readouterr().err
    assert "line 2" in err and "Traceback" not in err

    assert cli.main(["render", str(tmp_path / "nope" / "segments.json")]) == 1
    assert "clips.json" in capsys.readouterr().err


def test_render_takes_source_dir_from_clips_json(src, tmp_path, fakes, monkeypatch, capsys):
    out = tmp_path / "o"
    run_analyze(src, out, "--no-vision")
    seen = {}

    def fake_render(segs, source_dir, out_path, min_rating=1, reencode=False, labels=False, preview=False, zoom=False):
        seen.update(source_dir=source_dir, out=out_path, min_rating=min_rating, n=len(segs), labels=labels, preview=preview, zoom=zoom)
        return out_path

    monkeypatch.setattr(cli.render, "render", fake_render)
    monkeypatch.setattr(cli.render, "probe_duration", lambda p: 12.0)
    assert cli.main(["render", str(out / "segments.json"), "--min-rating", "2"]) == 0
    assert seen["source_dir"] == src.resolve()
    assert seen["out"] == out.resolve() / "highlight.mp4"
    assert seen["min_rating"] == 2 and seen["n"] == 2 and seen["labels"] is False
    assert "12.0 s" in capsys.readouterr().out
    assert cli.main(["render", str(out / "segments.json"), "--labels"]) == 0
    assert seen["labels"] is True  # the flag must reach render, or labels are silently never burned in
    assert seen["preview"] is False
    assert cli.main(["render", str(out / "segments.json"), "--preview"]) == 0
    assert seen["preview"] is True  # the flag must reach render, or the "fast" render silently stays 4K
    assert seen["zoom"] is False
    assert cli.main(["render", str(out / "segments.json"), "--zoom"]) == 0
    assert seen["zoom"] is True  # the flag must reach render, or the rider is never followed
    # the highlight picker saves its cut one folder down; rendering that file by hand must still find the clips
    (out / "highlight").mkdir()
    (out / "highlight" / "segments.json").write_text((out / "segments.json").read_text())
    assert cli.main(["render", str(out / "highlight" / "segments.json")]) == 0
    assert seen["source_dir"] == src.resolve()
    assert seen["out"] == out.resolve() / "highlight" / "highlight.mp4"


def test_unconfirmed_crash_is_listed_at_rating_zero_and_cut_leaves_hand_edits_alone(src, tmp_path, fakes, monkeypatch):
    # Haiku crash with no sensor impact nearby is demoted at analyze time (user can re-enable it);
    # cut must not re-demote, or the user's hand edit would lose.
    monkeypatch.setattr(events, "detect", lambda tel, aud=None: [])
    monkeypatch.setattr(classify, "classify_sheets",
                        lambda shs, cache_dir, **kw: [FrameLabel(s.clip, 30.0, "crash", 0.9) for s in shs if s.clip == "A.mp4"])
    out = tmp_path / "o"
    run_analyze(src, out)
    rows = segments.read_labels_csv(out / "labels.csv")
    assert [(e.kind, e.rating, e.note.endswith("(no impact)")) for e in rows] == [("crash", 0, True)]
    assert segments.read_segments_json(out / "segments.json") == []
    (out / "labels.csv").write_text((out / "labels.csv").read_text().replace(",crash,0,", ",crash,2,"))
    cli.main(["cut", str(out / "labels.csv")])
    assert len(segments.read_segments_json(out / "segments.json")) == 1


def test_analyze_survives_a_clip_without_audio(src, tmp_path, fakes, monkeypatch, capsys):
    # A GoPro clip with the mic off has no audio stream and ffmpeg fails; that must cost only the talking
    # detector for that clip, never the sensor events or the rest of the run.
    seen = {}

    def detect(tel, aud=None):
        seen[tel.clip] = aud
        return [Event(tel.clip, 10.0, 11.0, "impact", "sensor", 1)]

    monkeypatch.setattr(events, "detect", detect)

    def features(p):
        if p.name == "A.mp4":
            raise RuntimeError("no audio stream")
        return AudioFeatures(p.name, *[np.zeros(60)] * 4)

    monkeypatch.setattr(audio, "features", features)
    out = tmp_path / "o"
    assert run_analyze(src, out, "--no-vision") == 0
    assert seen["A.mp4"] is None and seen["B.MP4"] is not None
    assert {e.clip for e in segments.read_labels_csv(out / "labels.csv")} == {"A.mp4", "B.MP4"}
    assert "A.mp4" in capsys.readouterr().err


def test_sensor_talking_moment_replaces_overlapping_haiku_one_in_labels(src, tmp_path, fakes, monkeypatch):
    # The same moment must not be listed twice for the user to rate: the sensor one has real bounds, the
    # Haiku one is a 1 s guess. A Haiku talking event somewhere else must survive.
    monkeypatch.setattr(events, "detect", lambda tel, aud=None: [
        Event(tel.clip, 28.0, 36.0, "talking_to_camera", "sensor", 2)] if tel.clip == "A.mp4" else [])
    monkeypatch.setattr(classify, "classify_sheets", lambda shs, cache_dir, **kw: [
        FrameLabel("A.mp4", t, label, 0.9) for t, label in
        ((30.0, "talking_to_camera"), (31.0, "cruising"), (50.0, "talking_to_camera"))])
    out = tmp_path / "o"
    run_analyze(src, out)
    rows = segments.read_labels_csv(out / "labels.csv")
    assert [(e.kind, e.source, e.t0) for e in rows if e.kind == "talking_to_camera"] == [
        ("talking_to_camera", "sensor", 28.0), ("talking_to_camera", "haiku", 50.0)]


def test_cut_kinds_keeps_third_person_cut_separate_and_leaves_default_segments_alone(tmp_path, capsys):
    # A first-person jump near a third-person one must not be merged into the third-person video,
    # and writing the second file must not clobber the user's main segments.json.
    (tmp_path / "clips.json").write_text(json.dumps({"source_dir": "x", "clips": {"A.MP4": {"duration": 100.0, "utc_start": None}}}))
    segments.write_labels_csv(tmp_path / "labels.csv", [
        Event("A.MP4", 10.0, 12.0, "jump_self", "surfr", 3, note="height 7 m airtime 6 s"),
        Event("A.MP4", 13.0, 15.0, "jump_other", "surfr", 1, note="height 9 m airtime 7 s"),
    ])
    assert cli.main(["cut", str(tmp_path / "labels.csv")]) == 0
    default = (tmp_path / "segments.json").read_text()
    assert len(segments.read_segments_json(tmp_path / "segments.json")) == 1  # merged: baseline

    third = tmp_path / "segments_third_person.json"
    assert cli.main(["cut", str(tmp_path / "labels.csv"), "--kinds", "jump_other", "-o", str(third)]) == 0
    [s] = segments.read_segments_json(third)
    assert (s.start, s.reasons, [o["text"] for o in s.overlays]) == (10.0, ["jump_other(surfr)"], ["9.0 m  7.0 s"])
    assert (tmp_path / "segments.json").read_text() == default

    assert cli.main(["cut", str(tmp_path / "labels.csv"), "--kinds", "bogus"]) == 1
    err = capsys.readouterr().err
    assert "bogus" in err and "jump_other" in err and "Traceback" not in err


def _carrier_setup(tmp_path):
    clips = {c: {"duration": 100.0, "utc_start": None} for c in ("A.MP4", "B.MP4", "C.MP4")}
    (tmp_path / "clips.json").write_text(json.dumps({"source_dir": "x", "clips": clips}))
    segments.write_labels_csv(tmp_path / "labels.csv", [
        Event("A.MP4", 10.0, 12.0, "jump_self", "surfr", 3),   # wearer
        Event("A.MP4", 30.0, 31.0, "air", "sensor", 2),
        Event("B.MP4", 10.0, 12.0, "jump_other", "surfr", 1),  # friend carried
        Event("B.MP4", 30.0, 31.0, "air", "sensor", 2),        # the friend's own jump
        Event("C.MP4", 30.0, 31.0, "air", "sensor", 2),        # no logged jumps: wearer
    ])
    return tmp_path / "labels.csv"


def test_carrier_wearer_and_other_partition_the_events_and_leave_labels_alone(tmp_path, capsys):
    # A friend's sensor events must stay out of my first-person video and go into theirs, never both or neither.
    labels = _carrier_setup(tmp_path)
    before = labels.read_bytes()

    def clips_of(*flags):
        out = tmp_path / "s.json"
        assert cli.main(["cut", str(labels), *flags, "-o", str(out)]) == 0
        return {s.clip for s in segments.read_segments_json(out)}

    assert clips_of("--carrier", "wearer", "--kinds", "air") == {"A.MP4", "C.MP4"}
    assert clips_of("--carrier", "other", "--kinds", "air") == {"B.MP4"}
    assert "B.MP4" in capsys.readouterr().out
    assert clips_of("--kinds", "air") == {"A.MP4", "B.MP4", "C.MP4"}  # no flag: unchanged
    assert labels.read_bytes() == before
