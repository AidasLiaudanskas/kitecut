import json

import pytest

from kitecut import review, segments
from kitecut.types import Event


@pytest.fixture
def out(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "A.MP4").write_bytes(b"0123456789")
    d = tmp_path / "out"
    d.mkdir()
    (d / "clips.json").write_text(json.dumps({"source_dir": str(src), "clips": {"A.MP4": {"duration": 60.0, "utc_start": None}}}))
    segments.write_labels_csv(d / "labels.csv", [
        Event("A.MP4", 1.0, 2.0, "air", "sensor", 1, "2026-01-01T00:00:00.000Z", "3.2 m, with comma"),
        Event("A.MP4", 5.0, 6.0, "jump_self", "surfr", 2, None, "height 7.4 m airtime 6.0 s"),
    ])
    return d


def body(e, i, rating):
    return {"index": i, "rating": rating, "clip": e.clip, "t0": e.t0, "kind": e.kind}


def test_rating_one_row_touches_nothing_else(out):
    # labels.csv belongs to the user: only the rated field may differ.
    before = segments.read_labels_csv(out / "labels.csv")
    review.rate(out, body(before[1], 1, 3))
    after = segments.read_labels_csv(out / "labels.csv")
    assert after[0] == before[0]
    assert after[1].rating == 3 and after[1].__dict__ == {**before[1].__dict__, "rating": 3}
    assert not [p for p in out.iterdir() if p.name.startswith(".labels-")]


def test_stale_index_is_refused_not_applied_to_the_wrong_jump(out):
    # The user hand-edited the file (a row was removed) while the page was open.
    evs = segments.read_labels_csv(out / "labels.csv")
    stale = body(evs[1], 1, 3)
    segments.write_labels_csv(out / "labels.csv", evs[1:])
    with pytest.raises(review.ReviewError) as err:
        review.rate(out, stale)
    assert err.value.status == 409
    assert segments.read_labels_csv(out / "labels.csv")[0].rating == 2


def test_hand_edit_to_another_row_survives_a_rating(out):
    # The file is re-read before each write, so a spreadsheet edit made meanwhile is kept.
    evs = segments.read_labels_csv(out / "labels.csv")
    req = body(evs[1], 1, 0)
    evs[0].rating = 3
    segments.write_labels_csv(out / "labels.csv", evs)
    review.rate(out, req)
    assert [e.rating for e in segments.read_labels_csv(out / "labels.csv")] == [3, 0]


@pytest.mark.parametrize("bad", [4, -1, "2", 1.5, None, True])
def test_rating_outside_0_to_3_is_refused(out, bad):
    e = segments.read_labels_csv(out / "labels.csv")[0]
    with pytest.raises(review.ReviewError):
        review.rate(out, body(e, 0, bad))
    assert segments.read_labels_csv(out / "labels.csv")[0].rating == 1


@pytest.mark.parametrize("name", ["../clips.json", "..", "B.MP4", "/etc/passwd", "A.MP4/../A.MP4", "labels.csv"])
def test_only_clips_listed_in_clips_json_are_served(out, name):
    # The source folder must not become a file server.
    with pytest.raises(review.ReviewError) as err:
        review.clip_path(out, name)
    assert err.value.status == 404


def test_listed_clip_resolves_to_the_source_file(out):
    assert review.clip_path(out, "A.MP4").read_bytes() == b"0123456789"


@pytest.mark.parametrize("header,want", [
    ("bytes=2-5", (2, 5)),
    ("bytes=4-", (4, 9)),          # browsers ask open-ended while seeking
    ("bytes=-3", (7, 9)),          # suffix: MP4s with moov at the end
    ("bytes=5-999", (5, 9)),       # end past EOF is clamped
    ("bytes=-999", (0, 9)),
    (None, None),
    ("items=1-2", None),
])
def test_range_header_parsing(header, want):
    assert review.parse_range(header, 10) == want


@pytest.mark.parametrize("header", ["bytes=10-", "bytes=20-30", "bytes=5-2", "bytes=-0"])
def test_unsatisfiable_range_is_416(header):
    with pytest.raises(review.ReviewError) as err:
        review.parse_range(header, 10)
    assert err.value.status == 416


# ---- highlight picker -------------------------------------------------------------------------

import threading

from kitecut import render
from kitecut.types import Segment


@pytest.fixture
def hl(tmp_path):
    """Two clips, jumps in both, plus rows that must never be candidates."""
    src = tmp_path / "src"
    src.mkdir()
    d = tmp_path / "out"
    d.mkdir()
    (d / "clips.json").write_text(json.dumps({"source_dir": str(src), "clips": {
        "A.MP4": {"duration": 60.0, "utc_start": "2026-01-01T00:00:00.000Z"},
        "B.MP4": {"duration": 3.0, "utc_start": None}}}))
    segments.write_labels_csv(d / "labels.csv", [
        Event("A.MP4", 10.0, 14.0, "jump_self", "surfr", 2, None, "height 5.0 m airtime 4.0 s"),
        Event("A.MP4", 30.0, 34.0, "jump_other", "surfr", 1, None, "watch wearer 50 m from camera, height 8.0 m airtime 6.0 s"),
        Event("B.MP4", 1.0, 2.0, "jump_self", "surfr", 3, None, "height 6.5 m airtime 5.0 s"),
        Event("A.MP4", 40.0, 44.0, "jump_self", "surfr", 0, None, "height 9.0 m airtime 7.0 s"),   # rated out
        Event("A.MP4", 20.0, 22.0, "jump_other", "haiku", 1, None, "3 frames, mean confidence 0.90"),
        Event("A.MP4", 50.0, 52.0, "air", "sensor", 2, None, "3.2 m"),
        Event("A.MP4", 55.0, 57.0, "jump_self", "surfr", 2, None, "no numbers here"),
    ])
    return d


def pick_body(*keys, **kw):
    return {"items": [{"clip": c, "t0": t, "kind": k} for c, t, k in keys], **kw}


A1, A2, B1 = ("A.MP4", 10.0, "jump_self"), ("A.MP4", 30.0, "jump_other"), ("B.MP4", 1.0, "jump_self")


def test_only_measured_jumps_with_rating_above_zero_are_candidates(hl):
    # A jump's number is on screen: no measured note, no Surfr source or no rating means no card.
    got = review.candidates(hl)
    assert [(c["clip"], c["t0"]) for c in got] == [("A.MP4", 10.0), ("A.MP4", 30.0), ("B.MP4", 1.0)]
    assert [c["person"] for c in got] == ["first", "third", "first"]
    assert (got[1]["height"], got[1]["airtime"]) == (8.0, 6.0)


@pytest.fixture
def talk(hl):
    """hl plus talking moments: one rated, one rated out, one face row, and a clip that only has a filmed jump."""
    evs = segments.read_labels_csv(hl / "labels.csv") + [
        Event("A.MP4", 20.0, 26.0, "talking_to_camera", "haiku", 2, None, "4 frames"),
        Event("A.MP4", 45.0, 48.0, "talking_to_camera", "haiku", 0, None, "rated out"),
        Event("A.MP4", 58.0, 59.0, "face", "sensor", 2, None, "face in view"),
        Event("C.MP4", 5.0, 9.0, "jump_other", "surfr", 1, None, "watch wearer 40 m from camera, height 4.0 m airtime 3.0 s")]
    segments.write_labels_csv(hl / "labels.csv", evs)
    clips = json.loads((hl / "clips.json").read_text())
    clips["clips"]["C.MP4"] = {"duration": 30.0, "utc_start": None}
    (hl / "clips.json").write_text(json.dumps(clips))
    return hl


T1 = ("A.MP4", 20.0, "talking_to_camera")


def test_talking_to_camera_with_rating_is_a_candidate_without_numbers(talk):
    # Talking moments belong in a highlight but have no height or airtime; the page must know to skip rank pills.
    got = {(c["clip"], c["t0"], c["kind"]): c for c in review.candidates(talk)}
    t = got[T1[0], T1[1], T1[2]]
    assert (t["person"], t["height"], t["airtime"], t["length"], t["rating"]) == ("talking", None, None, 6.0, 2)
    assert got["A.MP4", 10.0, "jump_self"]["length"] == 4.0
    assert ("A.MP4", 45.0, "talking_to_camera") not in got  # rating 0 means the user rejected it
    assert not [k for k in got if k[2] == "face"]  # face is a sensor cue, not a moment worth showing


def test_carrier_other_only_for_clips_with_just_filmed_jumps(talk):
    # The friend's camera shows someone else jumping: the page flags it so the user is not misled.
    carrier = {c["clip"]: c["carrier"] for c in review.candidates(talk)}
    assert carrier == {"A.MP4": "wearer", "B.MP4": "wearer", "C.MP4": "other"}


def test_mixed_pick_keeps_order_and_talking_segment_has_no_overlay(talk):
    # A talking moment resolves like a jump, in picked order, but has no number to burn in.
    review.save_pick(talk, pick_body(B1, T1, A1))
    segs = segments.read_segments_json(talk / "highlight" / "segments.json")
    assert [(s.clip, s.start) for s in segs] == [("B.MP4", 0.0), ("A.MP4", 18.0), ("A.MP4", 8.0)]
    assert not segs[1].overlays and segs[0].overlays and segs[2].overlays


def test_saved_segments_follow_the_chosen_order_not_clip_order(hl):
    # Ordering is the point of the page: build() sorts by clip, so one build per jump keeps the pick order.
    review.save_pick(hl, pick_body(B1, A2, A1))
    segs = segments.read_segments_json(hl / "highlight" / "segments.json")
    assert [(s.clip, s.start) for s in segs] == [("B.MP4", 0.0), ("A.MP4", 28.0), ("A.MP4", 8.0)]
    assert json.loads((hl / "highlight" / "pick.json").read_text())["items"][0]["clip"] == "B.MP4"


def test_each_segment_has_its_label_and_padding_clamped_to_the_clip(hl):
    # The number on screen is the reason for the highlight; B.MP4 is 3 s long so 2 s before 1.0 and 1.5 s after 2.0 clamp.
    review.save_pick(hl, pick_body(A1, B1, pre=2.0, post=1.5))
    a, b = segments.read_segments_json(hl / "highlight" / "segments.json")
    assert (a.start, a.end) == (8.0, 15.5)
    assert a.overlays and a.overlays[0]["text"] == "5.0 m  4.0 s"
    assert (b.start, b.end) == (0.0, 3.0)
    assert b.overlays[0]["text"] == "6.5 m  5.0 s" and b.overlays[0]["t1"] <= 3.0


def own_body(*keys, **kw):
    """pick_body whose items may carry their own pre/post: keys are (clip, t0, kind) or (clip, t0, kind, {"pre":..})."""
    return {"items": [{"clip": k[0], "t0": k[1], "kind": k[2], **(k[3] if len(k) > 3 else {})} for k in keys], **kw}


def seg_spans(hl):
    return [(s.start, s.end) for s in segments.read_segments_json(hl / "highlight" / "segments.json")]


def test_own_padding_changes_only_that_items_segment(hl):
    # A jump that needs a longer run-up must not stretch every other jump in the highlight.
    review.save_pick(hl, pick_body(A1, A2, pre=2.0, post=1.5))
    base = seg_spans(hl)
    review.save_pick(hl, own_body((*A1, {"pre": 5.0, "post": 0.0}), A2, pre=2.0, post=1.5))
    got = seg_spans(hl)
    assert got[0] == (5.0, 14.0) and got[1] == base[1]


def test_items_without_own_padding_follow_the_default_when_it_changes(hl):
    # The boxes above the list are defaults: changing them must move exactly the items that have no value of their own.
    body = lambda pre: own_body((*A1, {"post": 0.5}), A2, pre=pre, post=1.5)
    review.save_pick(hl, body(2.0))
    review.save_pick(hl, body(4.0))
    (a0, a1), (b0, b1) = seg_spans(hl)
    assert (a0, a1) == (6.0, 14.5)    # own post 0.5 kept, default pre 4 applied
    assert (b0, b1) == (26.0, 35.5)   # no own values: default pre 4 and post 1.5
    st = review.highlight_state(hl)["items"]
    assert [(i["pre"], i["own_pre"], i["post"], i["own_post"]) for i in st] == [(4.0, False, 0.5, True), (4.0, False, 1.5, False)]


def test_old_pick_json_without_own_padding_loads_unchanged(hl):
    # A pick saved before per-item padding existed (the user has one) must keep its meaning and not grow new keys.
    old = {"items": [{"clip": "A.MP4", "t0": 10.0, "kind": "jump_self"}], "pre": 3.0, "post": 1.0, "target": 45.0}
    (hl / "highlight").mkdir()
    (hl / "highlight" / "pick.json").write_text(json.dumps(old))
    st = review.highlight_state(hl)
    assert st["pick"] == old
    assert (st["items"][0]["start"], st["items"][0]["end"]) == (7.0, 15.0)
    assert not st["items"][0]["own_pre"] and not st["items"][0]["own_post"]


@pytest.mark.parametrize("bad", [{"pre": -1}, {"post": 31}, {"pre": "2"}, {"post": True}, {"pre": None}])
def test_out_of_range_own_padding_is_refused_and_nothing_is_written(hl, bad):
    # Same limits as the default boxes: a typo must not become a 10-minute lead-in.
    with pytest.raises(review.ReviewError):
        review.save_pick(hl, own_body((*A1, bad)))
    assert not (hl / "highlight").exists()


def test_own_padding_survives_a_save_and_read_round_trip(hl):
    # Reloading the page must show the values the user set, and only on the items that have them.
    review.save_pick(hl, own_body((*A1, {"pre": 4.0}), A2, B1, pre=2.0, post=1.5))
    got = review.read_pick(hl)["items"]
    assert got[0]["pre"] == 4.0 and "post" not in got[0]
    assert all("pre" not in i and "post" not in i for i in got[1:])
    assert json.loads((hl / "highlight" / "pick.json").read_text())["items"] == got


def test_a_vanished_event_is_dropped_not_a_crash(hl):
    # labels.csv is hand-edited and re-analysed; a stale pick must still load.
    review.save_pick(hl, pick_body(A1, A2))
    evs = [e for e in segments.read_labels_csv(hl / "labels.csv") if e.t0 != 10.0]
    segments.write_labels_csv(hl / "labels.csv", evs)
    st = review.highlight_state(hl)
    assert [i["t0"] for i in st["items"]] == [30.0]
    assert [d["t0"] for d in st["dropped"]] == [10.0]
    st = review.save_pick(hl, {**st["pick"], "items": [{"clip": "A.MP4", "t0": 10.0, "kind": "jump_self"}, *st["pick"]["items"]]})
    assert len(segments.read_segments_json(hl / "highlight" / "segments.json")) == 1


def test_no_pick_file_starts_empty(hl):
    st = review.highlight_state(hl)
    assert st["items"] == [] and st["exists"] is False and st["pick"]["pre"] == 2.0 and st["pick"]["target"] == 60.0


def test_labels_csv_is_untouched_by_any_highlight_action(hl, monkeypatch):
    # labels.csv belongs to the user; the highlight page only ever writes under highlight/.
    monkeypatch.setattr(render, "render", lambda *a, **k: a[2])
    before = (hl / "labels.csv").read_bytes()
    review.save_pick(hl, pick_body(A2, A1))
    review.highlight_state(hl)
    job = review.RenderJob()
    review.start_render(hl, job)
    job.thread.join()
    review.save_pick(hl, pick_body())
    assert (hl / "labels.csv").read_bytes() == before
    assert not [p for p in hl.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize("bad", [{"items": "x"}, {"items": [{"clip": "A.MP4"}]}, {"items": [], "pre": -1},
                                 {"items": [], "post": "2"}, {"items": [], "target": 0}, {"items": [], "pre": True}])
def test_malformed_picks_are_refused_and_nothing_is_written(hl, bad):
    with pytest.raises(review.ReviewError):
        review.save_pick(hl, bad)
    assert not (hl / "highlight").exists()


def test_second_render_request_while_one_runs_is_refused(hl, monkeypatch):
    # One heavy job at a time: a 4K render saturates this laptop.
    gate, seen = threading.Event(), []
    def fake(segs, src, out, **kw):
        seen.append(([s.clip for s in segs], kw))
        print("cut A.MP4")
        gate.wait(5)
        return out
    monkeypatch.setattr(render, "render", fake)
    review.save_pick(hl, pick_body(B1, A1))
    job = review.RenderJob()
    review.start_render(hl, job)
    with pytest.raises(review.ReviewError) as err:
        review.start_render(hl, job)
    assert err.value.status == 409 and "already running" in str(err.value)
    while "cut A.MP4" not in job.status(hl)["lines"]:
        pass
    assert job.status(hl)["state"] == "running"
    gate.set()
    job.thread.join()
    assert job.status(hl)["state"] in ("done",)
    assert seen == [(["B.MP4", "A.MP4"], {"labels": True, "zoom": True})]  # the saved order reaches render
    review.start_render(hl, job)  # free again afterwards
    job.thread.join()


def test_failed_render_reports_the_error_and_frees_the_slot(hl, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("ffmpeg failed")
    monkeypatch.setattr(render, "render", boom)
    review.save_pick(hl, pick_body(A1))
    job = review.RenderJob()
    review.start_render(hl, job)
    job.thread.join()
    st = job.status(hl)
    assert st["state"] == "failed" and "ffmpeg failed" in st["error"]


def test_rendering_an_empty_highlight_is_refused(hl):
    with pytest.raises(review.ReviewError):
        review.start_render(hl, review.RenderJob())


def test_render_keeps_the_given_segment_order():
    # The page relies on this: render.select() filters but must not sort.
    segs = [Segment("B.MP4", 0, 1, [], 1, True, None), Segment("A.MP4", 5, 6, [], 1, True, None)]
    assert [s.clip for s in render.select(segs, 1)] == ["B.MP4", "A.MP4"]


@pytest.mark.parametrize("rel", ["../labels.csv", "..", "x/../../labels.csv", "/etc/passwd", "x/y/z.jpg", "x/notes.txt",
                                 "x/..", "", "x\\..\\labels.csv", "linked/secret.jpg", "x/link.jpg"])
def test_thumbnail_endpoint_refuses_traversal_and_non_sheets(hl, rel, tmp_path):
    # Only JPEGs really inside candidates/<folder>/ may be served.
    (hl / "candidates" / "x").mkdir(parents=True)
    (hl / "candidates" / "x" / "notes.txt").write_text("no")
    (tmp_path / "secret.jpg").write_bytes(b"secret")
    (hl / "candidates" / "x" / "link.jpg").symlink_to(tmp_path / "secret.jpg")
    with pytest.raises(review.ReviewError) as err:
        review.thumb_path(hl, rel)
    assert err.value.status == 404


def test_thumbnail_is_found_by_clip_t0_and_kind_and_served(hl):
    d = hl / "candidates" / "A_0010.0_jump_self"
    d.mkdir(parents=True)
    (d / "A_sheet000.jpg").write_bytes(b"jpg")
    assert review.candidates(hl)[0]["thumb"] == "A_0010.0_jump_self/A_sheet000.jpg"
    assert review.candidates(hl)[1]["thumb"] is None
    assert review.thumb_path(hl, "A_0010.0_jump_self/A_sheet000.jpg").read_bytes() == b"jpg"


def test_rendered_output_is_served_only_when_it_exists(hl):
    with pytest.raises(review.ReviewError) as err:
        review.highlight_output(hl)
    assert err.value.status == 404
    (hl / "highlight").mkdir()
    (hl / "highlight" / "highlight.mp4").write_bytes(b"x")
    assert review.highlight_output(hl).read_bytes() == b"x"


@pytest.fixture
def after(hl):
    """hl's first-person jump A 10-14 s (landing 14 s) with events to probe the talk-after window."""
    def add(*evs):
        segments.write_labels_csv(hl / "labels.csv", segments.read_labels_csv(hl / "labels.csv") + list(evs))
        return {(c["clip"], c["t0"]): c["talk_after"] for c in review.candidates(hl)}
    return add


def test_talking_after_landing_marks_the_jump_with_offsets_from_landing(after):
    # The user comments right after landing: the page needs to know how far to extend the clip (landing 14 s).
    got = after(Event("A.MP4", 22.0, 27.5, "talking_to_camera", "haiku", 2, None, ""))
    assert got["A.MP4", 10.0] == {"kind": "talking", "start": 8.0, "end": 13.5}


def test_face_alone_is_kind_face_and_talking_wins_when_both(after):
    got = after(Event("A.MP4", 19.0, 21.0, "face", "sensor", 1, None, ""))
    assert got["A.MP4", 10.0] == {"kind": "face", "start": 5.0, "end": 7.0}
    got = after(Event("A.MP4", 25.0, 30.0, "talking_to_camera", "haiku", 1, None, ""))
    assert got["A.MP4", 10.0] == {"kind": "talking", "start": 5.0, "end": 16.0}


def test_event_starting_after_the_window_does_not_count(after):
    # TALK_AFTER_LANDING_S bounds "right after landing": 21 s later is a different scene, 20 s is still in.
    assert after(Event("A.MP4", 35.0, 38.0, "talking_to_camera", "haiku", 2, None, ""))["A.MP4", 10.0] is None
    assert after(Event("A.MP4", 34.0, 38.0, "talking_to_camera", "haiku", 2, None, ""))["A.MP4", 10.0] is not None


def test_rejected_talking_does_not_count(after):
    # Rating 0 means the user rejected it; it must not extend a clip.
    assert after(Event("A.MP4", 20.0, 24.0, "talking_to_camera", "haiku", 0, None, ""))["A.MP4", 10.0] is None


def test_talking_overlapping_the_landing_starts_at_zero(after):
    # Talk that began during the jump still covers the landing: offset is clamped, not negative.
    assert after(Event("A.MP4", 12.0, 18.0, "talking_to_camera", "haiku", 2, None, ""))["A.MP4", 10.0]["start"] == 0.0


def test_filmed_jumps_and_talking_cards_never_get_talk_after(after):
    # After a filmed (jump_other) jump a face is the camera holder, not the jumper; talking cards are not jumps.
    got = after(Event("A.MP4", 36.0, 40.0, "talking_to_camera", "haiku", 2, None, ""))
    assert got["A.MP4", 30.0] is None and got["A.MP4", 36.0] is None


def test_talking_in_another_clip_does_not_count(after):
    assert after(Event("B.MP4", 20.0, 24.0, "talking_to_camera", "haiku", 2, None, ""))["A.MP4", 10.0] is None
