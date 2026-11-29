import pytest

from kitecut import segments as seg
from kitecut.types import DEFAULT_RATING, Event, FrameLabel, Segment

DUR = {"A.MP4": 100.0, "B.MP4": 50.0}
UTC = {"A.MP4": "2026-11-28T10:00:00.000Z", "B.MP4": None}


def ev(clip="A.MP4", t0=10.0, t1=12.0, kind="jump_self", source="surfr", rating=2):
    return Event(clip, t0, t1, kind, source, rating)


# ---- labels_to_events ----

def labels(clip, spec, conf=1.0):
    return [FrameLabel(clip, float(t), lab, conf) for t, lab in spec]


def test_consecutive_same_label_frames_become_one_event_ending_after_last_frame():
    # One jump seen on 3 sampled frames is one jump, and it lasts until the next sample slot.
    out = seg.labels_to_events(labels("A.MP4", [(0, "cruising"), (1, "jump_other"), (2, "jump_other"),
                                                (3, "jump_other"), (4, "cruising")]))
    assert len(out) == 1
    e = out[0]
    assert (e.kind, e.source, e.t0, e.t1) == ("jump_other", "haiku", 1.0, 4.0)
    assert e.rating == DEFAULT_RATING["jump_other"]


def test_single_isolated_frame_still_makes_an_event():
    # A jump lasts 1-2 s; a 1 fps sampler may catch it in only one frame and it must not be lost.
    out = seg.labels_to_events(labels("A.MP4", [(0, "cruising"), (1, "crash"), (2, "cruising")]))
    assert [(e.kind, e.t0, e.t1) for e in out] == [("crash", 1.0, 2.0)]


def test_boring_labels_never_produce_events():
    assert seg.labels_to_events(labels("A.MP4", [(0, "cruising"), (1, "other"), (2, "other")])) == []


def test_haiku_jump_self_is_ignored_but_a_surfr_jump_self_still_makes_footage():
    # Haiku's jump_self matched a real jump 1 time in 20 (measured 2026-11-28): sensors/Surfr decide
    # the carrier's own jumps, so the frame label must never create footage.
    assert seg.labels_to_events(labels("A.MP4", [(0, "jump_self"), (1, "jump_self"), (2, "jump_self")])) == []
    assert len(seg.build([ev(source="surfr")], DUR, UTC)) == 1


def test_label_change_splits_events():
    out = seg.labels_to_events(labels("A.MP4", [(0, "jump_other"), (1, "crash")]))
    assert [e.kind for e in out] == ["jump_other", "crash"]


def test_low_confidence_frames_are_ignored():
    assert seg.labels_to_events(labels("A.MP4", [(0, "jump_other"), (1, "jump_other")],
                                       conf=seg.MIN_CONFIDENCE - 0.01)) == []


def test_same_label_separated_by_a_gap_is_two_events():
    # Frames 0 and 5 are not "consecutive" even if nothing was labelled in between.
    out = seg.labels_to_events(labels("A.MP4", [(0, "face"), (1, "cruising"), (2, "cruising"), (3, "cruising"),
                                                (4, "cruising"), (5, "face")]))
    assert len(out) == 2


def test_events_never_cross_clips_and_unsorted_input_is_handled():
    lab = labels("B.MP4", [(1, "face")]) + labels("A.MP4", [(2, "face"), (1, "face")])
    out = seg.labels_to_events(lab)
    assert [(e.clip, e.t0, e.t1) for e in out] == [("A.MP4", 1.0, 3.0), ("B.MP4", 1.0, 2.0)]


def test_note_reports_mean_confidence():
    lab = [FrameLabel("A.MP4", 0.0, "face", 0.6), FrameLabel("A.MP4", 1.0, "face", 1.0)]
    assert "0.80" in seg.labels_to_events(lab)[0].note


# ---- demote_unconfirmed_crashes ----

def crash(t0=10.0, t1=11.0, clip="A.MP4"):
    return Event(clip, t0, t1, "crash", "haiku", DEFAULT_RATING["crash"], note="1 frames")


def impact(t0, t1=None, clip="A.MP4"):
    return Event(clip, t0, t0 if t1 is None else t1, "impact", "sensor", DEFAULT_RATING["impact"])


def test_crash_without_impact_yields_no_footage_but_stays_listed_with_rating_zero():
    # Haiku crash had an accelerometer impact nearby in only 3 of 26 cases; the user can re-enable the row.
    evs = seg.demote_unconfirmed_crashes([crash(), impact(30.0), impact(10.0, clip="B.MP4")])
    c = evs[0]
    assert c in evs and c.rating == 0 and c.note.endswith(" (no impact)")
    assert [s.reasons for s in seg.build([c], DUR, UTC)] == []


def test_crash_with_an_impact_one_second_away_is_kept():
    c = crash(10.0, 11.0)
    seg.demote_unconfirmed_crashes([c, impact(12.0)])  # 1 s after the end of the crash span
    assert c.rating == DEFAULT_RATING["crash"] and "no impact" not in c.note


def test_crash_window_edge_is_inclusive_and_only_applies_to_haiku_crashes():
    near, far = crash(10.0, 11.0), crash(50.0, 51.0)
    surfr_crash = Event("A.MP4", 70.0, 71.0, "crash", "user", 2)
    seg.demote_unconfirmed_crashes([near, far, surfr_crash, impact(11.0 + seg.CRASH_IMPACT_WINDOW_S),
                                    impact(50.0 - seg.CRASH_IMPACT_WINDOW_S - 0.1)])
    assert (near.rating, far.rating, surfr_crash.rating) == (2, 0, 2)


# ---- build ----

def test_padding_added_before_and_after():
    [s] = seg.build([ev(t0=10, t1=12)], DUR, UTC)
    assert (s.start, s.end) == (7.0, 16.0)


def test_padding_clamped_to_clip_bounds():
    # Otherwise ffmpeg is asked for negative or past-the-end times.
    [a] = seg.build([ev(t0=1, t1=2)], DUR, UTC)
    [b] = seg.build([ev("B.MP4", t0=47, t1=49)], DUR, UTC)
    assert a.start == 0.0
    assert b.end == 50.0


def test_two_jumps_two_seconds_apart_merge_into_one_segment():
    # Otherwise the viewer sees a jump-cut back into the same scene.
    out = seg.build([ev(t0=10, t1=12), ev(t0=14, t1=16)], DUR, UTC)
    assert len(out) == 1
    assert (out[0].start, out[0].end) == (7.0, 20.0)


def test_far_apart_events_stay_separate():
    assert len(seg.build([ev(t0=10, t1=12), ev(t0=40, t1=42)], DUR, UTC)) == 2


def test_merge_gap_is_the_threshold_between_padded_ranges():
    # padded ranges [7,16] and [x-3,...]; gap = x-3-16
    near = seg.build([ev(t0=10, t1=12), ev(t0=21.9, t1=23)], DUR, UTC)   # gap 2.9 < 3
    far = seg.build([ev(t0=10, t1=12), ev(t0=22.1, t1=23)], DUR, UTC)    # gap 3.1 > 3
    assert len(near) == 1 and len(far) == 2


def test_events_in_different_clips_never_merge():
    # A segment spanning clips would ask ffmpeg to cut across files.
    out = seg.build([ev("A.MP4", t0=98, t1=99), ev("B.MP4", t0=0, t1=1)], DUR, UTC)
    assert [s.clip for s in out] == ["A.MP4", "B.MP4"]


def test_rating_zero_events_never_produce_footage():
    assert seg.build([ev(rating=0)], DUR, UTC) == []


def test_stopped_alone_yields_nothing_but_does_not_block_other_events():
    stopped = ev(kind="stopped", source="sensor", rating=DEFAULT_RATING["stopped"])
    assert seg.build([stopped], DUR, UTC) == []
    out = seg.build([stopped, ev(t0=50, t1=52)], DUR, UTC)
    assert len(out) == 1 and out[0].reasons == ["jump_self(surfr)"]


def test_zero_rated_event_does_not_extend_a_neighbouring_segment():
    out = seg.build([ev(t0=10, t1=12), ev(t0=14, t1=16, rating=0)], DUR, UTC)
    assert (out[0].start, out[0].end) == (7.0, 16.0)


def test_segment_rating_is_max_so_min_rating_keeps_one_great_jump():
    [s] = seg.build([ev(t0=10, t1=12, rating=1, kind="impact", source="sensor"),
                     ev(t0=13, t1=14, rating=3)], DUR, UTC)
    assert s.rating == 3


def test_reasons_deduplicated_in_order_of_first_appearance():
    [s] = seg.build([ev(kind="impact", source="sensor", t0=10, t1=11), ev(t0=11, t1=12),
                     ev(kind="impact", source="sensor", t0=12, t1=13)], DUR, UTC)
    assert s.reasons == ["impact(sensor)", "jump_self(surfr)"]


def test_utc_start_is_clip_utc_plus_segment_start():
    [s] = seg.build([ev(t0=10, t1=12)], DUR, UTC)
    assert s.utc_start == "2026-11-28T10:00:07.000Z"


def test_utc_start_none_when_clip_has_no_gps():
    [s] = seg.build([ev("B.MP4")], DUR, UTC)
    assert s.utc_start is None


def test_output_sorted_by_clip_then_start_and_keep_true():
    out = seg.build([ev("B.MP4", t0=30, t1=31), ev("A.MP4", t0=60, t1=61), ev("A.MP4", t0=20, t1=21)], DUR, UTC)
    assert [(s.clip, s.start) for s in out] == [("A.MP4", 17.0), ("A.MP4", 57.0), ("B.MP4", 27.0)]
    assert all(s.keep for s in out)


def test_build_does_not_depend_on_event_order():
    a, b = ev(t0=10, t1=12), ev(t0=14, t1=16, kind="crash")
    assert seg.build([a, b], DUR, UTC)[0].end == seg.build([b, a], DUR, UTC)[0].end


# ---- labels.csv ----

def test_labels_csv_round_trip(tmp_path):
    events = [Event("A.MP4", 1.5, 3.25, "jump_self", "surfr", 3, "2026-11-28T10:00:01.500Z", "height 7.2 m, big"),
              Event("B.MP4", 0.0, 1.0, "stopped", "sensor", 0)]
    p = tmp_path / "labels.csv"
    seg.write_labels_csv(p, events)
    assert seg.read_labels_csv(p) == events


def test_hand_edit_survives_reading(tmp_path):
    # The user edits ratings, adds a row by hand and leaves blank lines; none of that may break the pipeline.
    p = tmp_path / "labels.csv"
    seg.write_labels_csv(p, [ev(t0=10, t1=12, rating=2)])
    text = p.read_text().replace(",2,surfr,", ",0,surfr,")
    text += "\n\nA.MP4,30,32,face,,user,,\n   \n"
    p.write_text(text)
    out = seg.read_labels_csv(p)
    assert out[0].rating == 0
    assert out[1] == Event("A.MP4", 30.0, 32.0, "face", "user", DEFAULT_RATING["face"], None, "")


def test_empty_rating_for_unknown_kind_defaults_to_ok(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text(",".join(seg.CSV_HEADER) + "\nA.MP4,1,2,wipeout,,user,,\n")
    assert seg.read_labels_csv(p)[0].rating == 1


def test_bad_row_error_names_the_line(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text(",".join(seg.CSV_HEADER) + "\nA.MP4,1,2,face,1,user,,\n\nA.MP4,oops,2,face,1,user,,\n")
    with pytest.raises(ValueError, match="line 4"):
        seg.read_labels_csv(p)


def test_out_of_range_rating_is_rejected(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text(",".join(seg.CSV_HEADER) + "\nA.MP4,1,2,face,7,user,,\n")
    with pytest.raises(ValueError, match="line 2"):
        seg.read_labels_csv(p)


# ---- segments.json ----

def test_segments_json_round_trip_rounds_times_to_centiseconds(tmp_path):
    [s] = seg.build([ev(t0=10.123456, t1=12)], DUR, UTC)
    p = tmp_path / "segments.json"
    seg.write_segments_json(p, [s])
    assert "\n  " in p.read_text()  # human readable
    [back] = seg.read_segments_json(p)
    assert back.start == 7.12
    assert (back.clip, back.reasons, back.rating, back.keep, back.utc_start) == (
        s.clip, s.reasons, s.rating, s.keep, s.utc_start)


def test_segments_json_preserves_keep_false(tmp_path):
    [s] = seg.build([ev()], DUR, UTC)
    s.keep = False
    p = tmp_path / "segments.json"
    seg.write_segments_json(p, [s])
    assert seg.read_segments_json(p)[0].keep is False


# ---- overlays ----

SURFR_NOTE = "height 7.4 m airtime 6.04 s"


def surfr_jump(t0=10.0, t1=16.0, note=SURFR_NOTE, kind="jump_self", rating=3):
    return Event("A.MP4", t0, t1, kind, "surfr", rating, note=note)


def air(t0=10.2, t1=14.0, note="6.3 m", rating=3):
    return Event("A.MP4", t0, t1, "air", "sensor", rating, note=note)


def test_surfr_jump_gives_exactly_one_overlay_with_measured_height_and_airtime():
    # The viewer must see the measured numbers, once, from takeoff until a moment after landing.
    [s] = seg.build([surfr_jump()], DUR, UTC)
    assert s.overlays == [{"t0": 10.0, "t1": 16.0 + seg.OVERLAY_LINGER_S, "text": "7.4 m  6.0 s"}]


def test_jump_other_note_with_watch_distance_prefix_still_parses():
    [s] = seg.build([surfr_jump(kind="jump_other", note="watch wearer 41 m from camera, height 8.16 m airtime 6.15 s")],
                    DUR, UTC)
    assert s.overlays[0]["text"].startswith("8.2 m  6.")


def test_air_overlapping_a_surfr_jump_adds_no_second_label():
    # One jump, one label: the Surfr numbers are measured, the sensor height is a GPS estimate.
    [s] = seg.build([surfr_jump(), air()], DUR, UTC)
    assert [o["text"] for o in s.overlays] == ["7.4 m  6.0 s"]


def test_air_far_from_any_surfr_jump_keeps_its_own_label():
    segs = seg.build([surfr_jump(t0=10, t1=12), air(t0=30, t1=32)], DUR, UTC)
    assert [o["text"] for s in segs for o in s.overlays] == ["7.4 m  6.0 s", "~6.3 m"]


def test_lone_air_label_has_tilde_because_gps_height_is_an_estimate():
    [s] = seg.build([air()], DUR, UTC)
    assert [o["text"] for o in s.overlays] == ["~6.3 m"]


def test_other_events_and_rating_zero_events_get_no_overlay():
    evs = [Event("A.MP4", 10, 12, "impact", "sensor", 1, note="4.2 g"), surfr_jump(t0=30, t1=32, rating=0)]
    assert [s.overlays for s in seg.build(evs, DUR, UTC)] == [[]]  # the rating-0 jump makes no segment at all


def test_unparsable_note_gives_no_overlay_and_no_crash():
    # labels.csv notes are hand-edited.
    segs = seg.build([surfr_jump(note="big one!"), air(t0=40, t1=42, note="huge")], DUR, UTC)
    assert len(segs) == 2 and all(s.overlays == [] for s in segs)


def test_overlay_times_are_clamped_to_the_segment():
    # Clip is 100 s; a label may not outlive the piece it is burned into.
    [s] = seg.build([surfr_jump(t0=97, t1=99)], DUR, UTC)
    assert s.end == 100.0 and s.overlays[0]["t1"] == 100.0


def test_segments_json_rounds_overlay_times_and_old_files_without_overlays_load(tmp_path):
    p = tmp_path / "s.json"
    seg.write_segments_json(p, [Segment("A.MP4", 1, 9, overlays=[{"t0": 1.23456, "t1": 4.5678, "text": "x"}])])
    assert seg.read_segments_json(p)[0].overlays == [{"t0": 1.23, "t1": 4.57, "text": "x"}]
    p.write_text('{"segments": [{"clip": "A.MP4", "start": 1.0, "end": 2.0, "reasons": [], "rating": 1, '
                 '"keep": true, "utc_start": null}]}')
    assert seg.read_segments_json(p)[0].overlays == []


# ---- other_carrier_clips ----

def test_clip_with_only_far_logged_jumps_is_someone_elses():
    # Their sensor jumps must not end up in my first-person video, so the clip has to be flagged.
    assert seg.other_carrier_clips([ev(kind="jump_other", rating=0)]) == {"A.MP4"}  # rating 0 is still evidence


def test_one_near_jump_makes_the_clip_the_wearers():
    assert seg.other_carrier_clips([ev(kind="jump_other"), ev(kind="jump_self", t0=50.0, t1=52.0)]) == set()


def test_clip_with_no_logged_jumps_defaults_to_the_wearer():
    assert seg.other_carrier_clips([ev(kind="air", source="sensor"), ev(clip="B.MP4", kind="jump_self")]) == set()


def test_haiku_jump_other_is_not_evidence_of_who_holds_the_camera():
    # A rider in frame says nothing about the carrier.
    assert seg.other_carrier_clips([ev(kind="jump_other", source="haiku")]) == set()


def test_sensor_talking_moment_replaces_the_haiku_guess_for_the_same_moment():
    # Same moment twice would be rated twice and shown twice in review. Haiku talking elsewhere, in other
    # clips, merely touching the moment, or other Haiku kinds must stay.
    sensor = Event("A.MP4", 28.0, 36.0, "talking_to_camera", "sensor", 2)
    keep = [
        Event("A.MP4", 50.0, 52.0, "talking_to_camera", "haiku", 2),
        Event("A.MP4", 36.0, 37.0, "talking_to_camera", "haiku", 2),  # starts exactly where the moment ends
        Event("B.MP4", 30.0, 31.0, "talking_to_camera", "haiku", 2),
        Event("A.MP4", 30.0, 31.0, "face", "haiku", 1),
    ]
    dup = Event("A.MP4", 33.0, 40.0, "talking_to_camera", "haiku", 2)
    assert seg.drop_duplicate_talking([sensor, dup] + keep) == [sensor] + keep
