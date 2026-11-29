import numpy as np

from kitecut import events, segments
from kitecut.types import DEFAULT_RATING, Event, jump_rating

G = events.G


def _spike(tel, t, g, width=0.02):
    mag = tel.accl_mag.copy()
    mag[(tel.accl_t >= t) & (tel.accl_t < t + width)] = g * G
    return mag


def test_impact_groups_close_peaks_and_ignores_hard_riding(make_tel):
    # Chop on waves reaches ~3 g all the time; only real hits (>4 g) are interesting, and a
    # bounce-bounce-bounce crash must be ONE clip event, not three.
    tel = make_tel()
    mag = _spike(tel, 20.0, 6.9)
    mag = np.where((tel.accl_t >= 20.4) & (tel.accl_t < 20.42), 5.0 * G, mag)
    mag = np.where((tel.accl_t >= 40.0) & (tel.accl_t < 40.02), 3.0 * G, mag)
    tel.accl_mag = mag
    found = events.impact(tel)
    assert len(found) == 1
    assert found[0].t0 == 20.0 and 20.4 <= found[0].t1 <= 20.45
    assert found[0].note == "6.9 g"


def test_impact_separate_events_beyond_group_window(make_tel):
    tel = make_tel()
    tel.accl_mag = _spike(tel, 10.0, 5.0)
    tel.accl_mag = np.where((tel.accl_t >= 12.0) & (tel.accl_t < 12.02), 5.0 * G, tel.accl_mag)
    assert len(events.impact(tel)) == 2


def _bump(tel, t0, t1, height):
    alt = tel.gps_alt.copy()
    sel = (tel.gps_t >= t0) & (tel.gps_t < t1)
    alt[sel] = height * np.sin(np.linspace(0, np.pi, sel.sum()))
    return alt


def test_air_detects_one_bump_at_the_right_time(make_tel):
    tel = make_tel()
    tel.gps_alt = _bump(tel, 30.0, 33.0, 5.0)
    found = events.air(tel)
    assert len(found) == 1
    e = found[0]
    # A sine bump crosses +2 m about 0.7 s after its start, so the event is the shorter, high part.
    assert 30.0 <= e.t0 <= 31.0 and 32.0 <= e.t1 <= 33.2
    assert e.note == "5.0 m"
    assert e.utc.startswith("2026-11-28T17:00:3")


def test_air_ignores_noise_slow_climb_and_gps_glitch(make_tel):
    # Flat noisy water, a steady climb (baro drift, 0.1 m/s) and a 0.2 s GPS
    # glitch are not jumps; reporting them would fill the edit with garbage.
    rng = np.random.default_rng(0)
    tel = make_tel()
    tel.gps_alt = rng.normal(0, 0.3, len(tel.gps_t))
    assert events.air(tel) == []
    tel.gps_alt = 0.1 * tel.gps_t
    assert events.air(tel) == []
    tel.gps_alt = _bump(tel, 30.0, 30.2, 5.0)
    assert events.air(tel) == []


def test_air_skips_samples_without_fix(make_tel):
    tel = make_tel()
    alt = tel.gps_alt.copy()
    alt[300:320] = 50.0  # garbage altitude while the receiver has no fix
    fix = tel.gps_fix.copy()
    fix[300:320] = 0
    tel.gps_alt, tel.gps_fix = alt, fix
    assert events.air(tel) == []


def _faces(tel, present_seconds):
    tel.face_present = np.isin(tel.face_t, present_seconds)


def test_face_bridges_a_one_payload_dropout_and_drops_blips(make_tel):
    # Detector flicker inside a talk-to-camera shot must not split it; a lone 1 s blip is a false hit.
    tel = make_tel()
    _faces(tel, [10, 11, 12, 14, 15, 16, 30])
    found = events.face(tel)
    assert len(found) == 1
    assert found[0].t0 == 10.0 and found[0].t1 == 17.0


def test_face_rejects_a_long_gap_split(make_tel):
    tel = make_tel()
    _faces(tel, [10, 11, 12, 20, 21, 22])
    assert len(events.face(tel)) == 2


def test_stopped_needs_three_seconds_and_a_gps_fix(make_tel):
    tel = make_tel()
    speed = tel.gps_speed.copy()
    speed[(tel.gps_t >= 10) & (tel.gps_t < 14)] = 0.2  # 4 s stop
    speed[(tel.gps_t >= 30) & (tel.gps_t < 32)] = 0.2  # 2 s, too short
    speed[(tel.gps_t >= 40) & (tel.gps_t < 50)] = 0.0  # no fix: speed is meaningless
    fix = tel.gps_fix.copy()
    fix[(tel.gps_t >= 40) & (tel.gps_t < 50)] = 0
    tel.gps_speed, tel.gps_fix = speed, fix
    found = events.stopped(tel)
    assert len(found) == 1
    assert abs(found[0].t0 - 10.0) < 0.15 and abs(found[0].t1 - 14.0) < 0.15


def test_detect_labels_sorts_and_defaults_ratings(make_tel):
    tel = make_tel()
    tel.accl_mag = _spike(tel, 40.0, 6.0)
    tel.gps_alt = _bump(tel, 20.0, 23.0, 5.0)
    out = events.detect(tel)
    assert [e.kind for e in out] == ["air", "impact"]
    assert all(e.source == "sensor" and e.clip == tel.clip for e in out)
    assert [e.rating for e in out] == [jump_rating(5.0), DEFAULT_RATING["impact"]]
    assert all(e.utc for e in out)


def test_air_rating_follows_height_like_surfr_so_min_rating_keeps_the_big_jump(make_tel):
    # Footage without a Surfr log must rank jumps the same way: 2.5 m is ok, 7 m is best.
    tel = make_tel()
    tel.gps_alt = _bump(tel, 20.0, 23.0, 2.5)
    small = events.air(tel)
    tel.gps_alt = _bump(tel, 20.0, 23.0, 7.0)
    big = events.air(tel)
    assert [e.rating for e in small] == [1] and [e.rating for e in big] == [3]
    segs = segments.build(small + [Event(e.clip, e.t0 + 60, e.t1 + 60, e.kind, e.source, e.rating) for e in big],
                          {tel.clip: 600.0}, {})
    assert [s.rating for s in segs if s.rating >= 3] == [3] and len(segs) == 2


def _audio(tel, speech_seconds, p=0.9):
    from kitecut.types import AudioFeatures

    t = np.arange(0, tel.duration, 1.0)
    speech = np.where(np.isin(t, speech_seconds), p, 0.0)
    return AudioFeatures(tel.clip, t, np.zeros(len(t)), np.zeros(len(t)), speech)


def test_talking_needs_speech_and_face_widens_to_the_speech_and_rates_two(make_tel):
    # The user's own words: "audio and face of me". The moment must cover the whole talk (speech started
    # a second before the face was found), not just the face run, and rank above a bare face (rating 1).
    tel = make_tel()
    _faces(tel, [10, 11, 12, 13])
    found = events.talking(tel, _audio(tel, [9, 10, 11, 12]))
    assert len(found) == 1
    e = found[0]
    assert (e.kind, e.source, e.rating, e.clip) == ("talking_to_camera", "sensor", DEFAULT_RATING["talking_to_camera"], tel.clip)
    assert e.t0 == 9.0 and e.t1 == 14.0
    assert "4 s speech" in e.note and e.utc.startswith("2026-11-28T17:00:09")


def test_speech_without_a_face_is_not_talking_to_camera(make_tel):
    # Measured: speech with no face anywhere near was 1-5 s stretches at clip starts, never a long
    # stretch. Nothing says who is talking or to whom, so it must not become an edit highlight.
    tel = make_tel()
    assert events.talking(tel, _audio(tel, range(10, 30))) == []


def test_a_face_without_speech_stays_only_a_face(make_tel):
    # Most face runs (20 of 24 measured) have no VAD speech; those remain plain `face` events.
    tel = make_tel()
    _faces(tel, [10, 11, 12])
    assert events.talking(tel, _audio(tel, [])) == []
    assert [e.kind for e in events.detect(tel, _audio(tel, []))] == ["face"]


def test_one_second_of_speech_is_chance_two_is_a_talk(make_tel):
    # 12% of face-only seconds reach the speech threshold, so a lone hit inside a 3 s face run is noise.
    tel = make_tel()
    _faces(tel, [10, 11, 12])
    assert events.talking(tel, _audio(tel, [11])) == []
    assert len(events.talking(tel, _audio(tel, [11, 12]))) == 1


def test_speech_threshold_is_applied_to_the_probability(make_tel):
    tel = make_tel()
    _faces(tel, [10, 11, 12])
    assert events.talking(tel, _audio(tel, [10, 11, 12], p=events.SPEECH_PROB_MIN - 0.05)) == []
    assert len(events.talking(tel, _audio(tel, [10, 11, 12], p=events.SPEECH_PROB_MIN))) == 1


def test_speech_only_counts_when_it_is_close_to_the_face_run(make_tel):
    tel = make_tel()
    _faces(tel, [10, 11, 12])  # run 10-13; near window is 8-15
    assert events.talking(tel, _audio(tel, [20, 21, 22])) == []
    assert events.talking(tel, _audio(tel, [15, 16])) == []  # starts 2 s after the face run ends
    assert len(events.talking(tel, _audio(tel, [13, 14]))) == 1


def test_pauses_in_the_talk_do_not_cut_the_moment_short(make_tel):
    # Speech seconds of one talk have 1-2 s gaps; the moment must reach the last burst, not stop at the pause.
    tel = make_tel()
    _faces(tel, [20, 21])
    found = events.talking(tel, _audio(tel, [20, 21, 23, 25]))
    assert [(e.t0, e.t1) for e in found] == [(20.0, 26.0)]


def test_two_face_runs_inside_one_talk_are_one_moment(make_tel):
    # Face detection flickers off for 2+ s mid-sentence; listing two events for one sentence is wrong.
    tel = make_tel()
    _faces(tel, [10, 11, 15, 16])
    found = events.talking(tel, _audio(tel, range(10, 17)))
    assert [(e.t0, e.t1) for e in found] == [(10.0, 17.0)]


def test_detect_without_audio_has_no_talking_events(make_tel):
    # Clips without usable audio must still get all sensor events.
    tel = make_tel()
    _faces(tel, [10, 11, 12])
    assert [e.kind for e in events.detect(tel)] == ["face"]
    assert [e.kind for e in events.detect(tel, _audio(tel, [10, 11, 12]))] == ["face", "talking_to_camera"]


def test_talking_moment_ends_with_the_clip_not_after_it(make_tel):
    # Speech is counted in whole seconds; a clip of 12.4 s must not get a moment ending at 13.
    tel = make_tel(duration=12.4)
    _faces(tel, [9, 10, 11])
    found = events.talking(tel, _audio(tel, [10, 11, 12]))
    assert [e.t1 for e in found] == [12.4]
