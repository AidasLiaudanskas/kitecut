from datetime import datetime, timedelta, timezone

from kitecut import surfr
from kitecut.types import Jump

from conftest import T0_EPOCH


def _utc(offset_s: float) -> str:
    dt = datetime.fromtimestamp(T0_EPOCH, timezone.utc) + timedelta(seconds=offset_s)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def test_load_jumps_parses_csv(tmp_path):
    p = tmp_path / "jumps.csv"
    p.write_text("utc_time,height_m,airtime_s\n2026-11-28T17:00:10.500Z,7.2,4.1\n")
    assert surfr.load_jumps(p) == [Jump("2026-11-28T17:00:10.500Z", 7.2, 4.1)]


def test_jump_maps_to_the_clip_containing_its_utc(make_tel):
    # Two consecutive clips; the jump at +70 s belongs to the second one, at 10 s into it.
    a = make_tel("A.MP4", duration=60.0, utc_start=T0_EPOCH)
    b = make_tel("B.MP4", duration=60.0, utc_start=T0_EPOCH + 60.0)
    (e,) = surfr.to_events([Jump(_utc(70.0), 4.0, 2.5)], [a, b])
    assert e.clip == "B.MP4"
    assert abs(e.t0 - 10.0) < 0.01 and abs(e.t1 - 12.5) < 0.01
    assert (e.kind, e.source, e.rating) == ("jump_self", "surfr", 2)
    assert e.note == "height 4 m airtime 2.5 s"


def test_jump_outside_every_clip_is_dropped(make_tel):
    # A jump recorded while the camera was off must not be pinned to the nearest clip.
    tel = make_tel()
    assert surfr.to_events([Jump(_utc(-30.0), 5.0, 3.0), Jump(_utc(500.0), 5.0, 3.0)], [tel]) == []


def test_clip_without_gps_fix_never_matches(make_tel):
    import numpy as np

    tel = make_tel(gps_fix=np.zeros(600))
    assert surfr.to_events([Jump(_utc(10.0), 5.0, 3.0)], [tel]) == []


def test_rating_scales_with_height(make_tel):
    tel = make_tel()
    jumps = [Jump(_utc(10), 2.9, 1.0), Jump(_utc(20), 3.0, 1.0), Jump(_utc(30), 5.9, 1.0), Jump(_utc(40), 6.0, 1.0)]
    assert [e.rating for e in surfr.to_events(jumps, [tel])] == [1, 2, 2, 3]


def test_jump_at_camera_position_is_the_carriers_own(make_tel):
    # Watch and camera are on the same person: the jump happens on screen, first person.
    tel = make_tel()  # camera sits at 35.0, -75.0
    (e,) = surfr.to_events([Jump(_utc(10), 7.0, 3.0, 35.0, -75.0)], [tel])
    assert (e.kind, e.rating) == ("jump_self", 3)


def test_jump_far_from_camera_is_not_the_carriers_own(make_tel):
    # Someone else carried the camera. Cutting this as a first-person jump would show a jump that never
    # happens on screen, and it is unconfirmed the jumper is even in frame, so rating 1 until Haiku confirms.
    tel = make_tel()
    lat_100m_north = 35.0 + 100 / 111_195
    (e,) = surfr.to_events([Jump(_utc(10), 7.0, 3.0, lat_100m_north, -75.0)], [tel])
    assert (e.kind, e.source, e.rating) == ("jump_other", "surfr", 1)
    assert e.note == "watch wearer 100 m from camera, height 7 m airtime 3 s"


def test_jump_without_position_stays_jump_self(make_tel, tmp_path):
    # Older 3-column logs have no takeoff position: nothing to compare, keep the old behaviour.
    p = tmp_path / "jumps.csv"
    p.write_text(f"utc_time,height_m,airtime_s\n{_utc(10)},4.0,2.0\n")
    (j,) = surfr.load_jumps(p)
    assert (j.takeoff_lat, j.takeoff_lon) == (None, None)
    (e,) = surfr.to_events([j], [make_tel()])
    assert e.kind == "jump_self"


def test_load_jumps_reads_takeoff_position(tmp_path):
    p = tmp_path / "jumps.csv"
    p.write_text("utc_time,height_m,airtime_s,takeoff_lat,takeoff_lon\n2026-11-28T17:00:10.500Z,7.2,4.1,35.1,-75.2\n")
    assert surfr.load_jumps(p) == [Jump("2026-11-28T17:00:10.500Z", 7.2, 4.1, 35.1, -75.2)]
