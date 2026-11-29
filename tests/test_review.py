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
