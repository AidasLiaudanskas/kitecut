import io
import zipfile

import pytest

from kitecut import cli, fit, surfr
from kitecut.types import Jump

ZERO = {"jump": (0.0, 0.0, 0.0, 0.0), "gps": (0.0, 0.0, 0.0, 0.0), "timestamps": (0, 0, 0)}
T1 = 1795884017  # 2026-11-28T16:40:17Z


def _jump(ts, h=5.1414, air=5.61, lat=10.0, lon=20.0):
    return {"jump": (h, air, 30.0, 7.4), "gps": (lat, lon, lat + 0.001, lon), "timestamps": (ts + 1, ts, ts + 6)}


def _rec(**fields):
    return ("record", {"timestamp": None, **fields})


@pytest.fixture
def fake_fit(monkeypatch):
    """Replace the fitdecode adapter with a canned message list; no real FIT data in tests."""
    def install(messages):
        monkeypatch.setattr(fit, "_messages", lambda data: iter(messages))
    return install


def _write(tmp_path, name="a.fit", data=b"fake"):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_a_jump_repeated_on_every_record_is_one_jump(tmp_path, fake_fit):
    # Surfr repeats the latest jump on each record until the next one lands; counting records would inflate the log.
    fake_fit([_rec(**ZERO), _rec(**_jump(T1)), _rec(**_jump(T1)), _rec(**_jump(T1)), ("session", {"jumpcount": 1})])
    jumps, count = fit.read_jumps(_write(tmp_path))
    assert jumps == [Jump("2026-11-28T16:40:17.000Z", 5.1414, 5.61, 10.0, 20.0)]  # takeoff = timestamps[1]
    assert count == 1


def test_zeros_before_the_first_jump_are_not_a_jump(tmp_path, fake_fit):
    # Before the first jump every field is zero; a "jump at 1970" would sit in the log forever.
    fake_fit([_rec(**ZERO), _rec(**ZERO)])
    assert fit.load_jumps(_write(tmp_path)) == []


def test_two_jumps_come_out_in_order(tmp_path, fake_fit):
    fake_fit([_rec(**ZERO), _rec(**_jump(T1, h=3.0)), _rec(**_jump(T1, h=3.0)), _rec(**_jump(T1 + 30, h=8.0))])
    jumps = fit.load_jumps(_write(tmp_path))
    assert [(j.utc_time, j.height_m) for j in jumps] == [("2026-11-28T16:40:17.000Z", 3.0), ("2026-11-28T16:40:47.000Z", 8.0)]


def test_jump_without_gps_position_has_none(tmp_path, fake_fit):
    # A (0, 0) takeoff is "no fix", not a point in the Atlantic; the distance check would call it far from the camera.
    fake_fit([_rec(**_jump(T1, lat=0.0, lon=0.0) | {"gps": (0.0, 0.0, 0.0, 0.0)})])
    (j,) = fit.load_jumps(_write(tmp_path))
    assert (j.takeoff_lat, j.takeoff_lon) == (None, None)


def test_file_without_surfr_fields_is_refused(tmp_path, fake_fit):
    # A normal Garmin activity would otherwise silently produce an empty log and the user would not know why.
    fake_fit([_rec(heart_rate=100), ("session", {})])
    with pytest.raises(ValueError, match="Surfr"):
        fit.load_jumps(_write(tmp_path))


def test_not_a_fit_file_is_a_value_error(tmp_path):
    with pytest.raises(ValueError, match="not a FIT file"):
        fit.load_jumps(_write(tmp_path, data=b"this is plain text, not FIT"))


def test_zip_input_is_read_in_memory_and_leaves_the_folder_alone(tmp_path, monkeypatch):
    # Garmin Connect exports a zip; the source folder must not gain an extracted copy.
    seen = []
    monkeypatch.setattr(fit, "_messages", lambda data: (seen.append(data), iter([_rec(**_jump(T1))]))[1])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("123_ACTIVITY.fit", b"fake fit bytes")
    p = _write(tmp_path, "x.fit.zip", buf.getvalue())
    assert len(fit.load_jumps(p)) == 1
    assert seen == [b"fake fit bytes"]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["x.fit.zip"]


def test_zip_without_a_fit_member_is_refused(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("notes.txt", b"x")
    with pytest.raises(ValueError, match="one .fit file"):
        fit.load_jumps(_write(tmp_path, "x.zip", buf.getvalue()))


def test_write_then_load_gives_the_same_jumps(tmp_path):
    # The CSV is the hand-off to `analyze --jumps`; anything lost here changes which jumps get labelled.
    jumps = [Jump("2026-11-28T16:40:17.000Z", 5.14, 5.61, 10.123456, 20.5), Jump("2026-11-28T16:41:00.000Z", 7.3, 4.0)]
    p = tmp_path / "j.csv"
    surfr.write_jumps(p, jumps)
    assert surfr.load_jumps(p) == jumps
    assert p.read_text().splitlines()[0] == "utc_time,height_m,airtime_s,takeoff_lat,takeoff_lon"


def test_write_rounds_to_two_and_six_decimals(tmp_path):
    p = tmp_path / "j.csv"
    surfr.write_jumps(p, [Jump("2026-11-28T16:40:17.000Z", 5.14141, 5.6149, 10.12345678, 20.0)])
    assert p.read_text().splitlines()[1] == "2026-11-28T16:40:17.000Z,5.14,5.61,10.123457,20.0"


# ---- CLI ----

def _fake_files(monkeypatch, per_file):
    """per_file: {filename: (jumps, session count)}"""
    monkeypatch.setattr(fit, "read_jumps", lambda p: per_file[p.name])


def _j(sec, h=4.0):
    return Jump(f"2026-11-28T16:40:{sec:02d}.000Z", h, 3.0, 10.0, 20.0)


def test_jumps_command_merges_sorts_and_drops_duplicate_takeoffs(tmp_path, monkeypatch, capsys):
    # Garmin splits one outing into several files and exports overlap; the log must be one sorted timeline without double rows.
    _fake_files(monkeypatch, {"b.fit": ([_j(30), _j(50)], 2), "a.fit": ([_j(10), _j(30)], 2)})
    out = tmp_path / "jumps.csv"
    assert cli.main(["jumps", "b.fit", "a.fit", "-o", str(out)]) == 0
    assert [j.utc_time[-7:-5] for j in surfr.load_jumps(out)] == ["10", "30", "50"]
    text = capsys.readouterr().out
    assert "b.fit: 2 jumps" in text and "a.fit: 2 jumps" in text and f"3 jumps -> {out}" in text


def test_jumps_command_warns_when_count_differs_from_the_session(tmp_path, monkeypatch, capsys):
    # A mismatch means the decoder missed or invented jumps; the user has to see it.
    _fake_files(monkeypatch, {"a.fit": ([_j(10)], 3)})
    cli.main(["jumps", "a.fit", "-o", str(tmp_path / "j.csv")])
    assert "warning" in capsys.readouterr().out


def test_jumps_command_requires_output(capsys):
    # Without -o the log would have no home; argparse must refuse rather than guess a path.
    with pytest.raises(SystemExit):
        cli.main(["jumps", "a.fit"])


def test_jumps_command_error_is_one_line(tmp_path, capsys):
    p = _write(tmp_path, data=b"nope")
    assert cli.main(["jumps", str(p), "-o", str(tmp_path / "j.csv")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and len(err.strip().splitlines()) == 1
    assert not (tmp_path / "j.csv").exists()
