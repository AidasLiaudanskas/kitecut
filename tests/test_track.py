"""Pure-logic tests for kitecut.track (no video)."""

import numpy as np

from kitecut.track import CONT_MIN_CHAIN, FULL_H, FULL_W, SCALE, Blob, dark_blobs, extend, follow, pick_track, smooth


def _line(n=20, fps=5.0, x0=500.0, vx=40.0):
    return [(i / fps, x0 + vx * i, 1500.0, 80.0) for i in range(n)]


def test_gaps_are_interpolated_so_the_crop_keeps_moving_when_detection_drops():
    pts = [p for i, p in enumerate(_line()) if not 6 <= i <= 12]
    out = smooth(pts, 0.0, 3.8, 10)
    mid = next(x for t, x, _ in out if abs(t - 2.0) < 1e-6)  # true x at t=2.0 is 500+40*10
    assert abs(mid - 900) < 40


def test_single_outlier_does_not_yank_the_path():
    pts = _line()
    pts[10] = (pts[10][0], 2000.0, 3000.0, 80.0)  # one false detection on the carrier's gear
    out = smooth(pts, 0.0, 3.8, 10)
    clean = smooth(_line(), 0.0, 3.8, 10)
    assert max(abs(a[1] - b[1]) for a, b in zip(out, clean)) < 30
    assert max(abs(a[2] - b[2]) for a, b in zip(out, clean)) < 30


def test_output_is_continuous_and_clamped_to_the_frame():
    pts = [(0.0, -50.0, 3900.0, 80.0), (0.2, 10.0, 3850.0, 80.0), (0.4, 2300.0, 3900.0, 80.0), (0.6, 2200.0, 3900.0, 80.0)]
    out = smooth(pts, 0.0, 0.6, 30)
    assert all(0 <= x <= FULL_W and 0 <= y <= FULL_H for _, x, y in out)
    # a crop window must never jump: step per output frame stays far below the frame size
    assert max(abs(b[1] - a[1]) for a, b in zip(out, out[1:])) < 600


def test_path_covers_requested_window_even_if_detections_do_not():
    out = smooth([(1.0, 800.0, 1500.0, 80.0), (1.2, 810.0, 1500.0, 80.0)], 0.0, 3.0, 10)
    assert out[0][0] == 0.0 and abs(out[-1][0] - 3.0) < 1e-9
    assert abs(out[0][1] - 800) < 30 and abs(out[-1][1] - 810) < 30


def test_no_detections_gives_no_path():
    assert smooth([], 0.0, 3.0, 10) == []


def _b(x, y, w=24, h=60):
    return Blob(x, y, w, h, 60.0, 0.9)


def test_track_prefers_continuous_chain_over_a_stronger_stray_blob():
    # rider drifts slowly; a high-contrast blob far away appears in the middle frame only
    frames = [(i * 0.2, [_b(1000 + 20 * i, 1500)]) for i in range(6)]
    stray = Blob(100, 300, 24, 60, 99.0, 0.9)
    frames[3] = (frames[3][0], frames[3][1] + [stray])
    chain = pick_track(frames)
    assert len(chain) == 6 and all(abs(b.x - 1000) < 200 for _, b in chain)


# --- continuing a track with the relaxed follower ------------------------------------------
# Frames are half-resolution gray, 400 wide x 500 tall (full-res coordinates are twice the pixel index).

def _frame(seed, figure=None, extra=None):
    """Textured sky (so the strict smooth-ring test cannot pass) with an optional thin dark rider."""
    rng = np.random.default_rng(seed)
    g = 170 + rng.normal(0, 20, (500, 400)) + np.linspace(0, 15, 500)[:, None]
    if figure is not None:
        x, y = figure  # half-res centre of a 4 x 16 px figure
        g[y - 8:y + 8, x - 2:x + 2] = 35
    if extra is not None:
        extra(g)
    return np.clip(g, 0, 255).astype(np.uint8)


def _rider_blob(x, y):
    return Blob(2 * x - 4, 2 * y - 16, 8, 32, 100.0, 0.9)


def _path(n):
    """The figure drifts 8 half-res px (16 full-res px) per frame, like a rider seen from a swinging camera."""
    return [(120 + 8 * i, 200 + 3 * i) for i in range(n)]


def test_follower_keeps_a_rider_the_strict_rule_rejects_but_who_stays_near_the_prediction():
    # The user's complaint: the zoom ended 2.5 s before landing because the strict ring test failed in front of
    # cloud. The same frames must therefore be rejected by the strict rule and still be followed.
    path = _path(12)
    frames = [_frame(i, p) for i, p in enumerate(path)]
    for f, (x, y) in zip(frames, path):
        assert not any(abs(b.cx - 2 * x) < 60 and abs(b.cy - 2 * y) < 60 for b in dark_blobs(cv2_quarter(f), SCALE))
    found = follow(frames, 0, _rider_blob(*path[0]), +1)
    assert len(found) == 11
    assert all(abs(b.cx - 2 * path[i][0]) < 30 and abs(b.cy - 2 * path[i][1]) < 30 for i, b in found.items())


def test_follower_stops_when_the_rider_is_gone_instead_of_drifting_to_a_lookalike_far_away():
    # After the rider leaves, a lookalike far outside the search radius must not be adopted by growing the net.
    path = _path(6)
    decoy = (300, 420)  # about 500 full-res px from the last rider position, beyond CONT_RADIUS_MAX_PX
    frames = [_frame(i, p) for i, p in enumerate(path)] + [_frame(10 + i, decoy) for i in range(10)]
    found = follow(frames, 0, _rider_blob(*path[0]), +1)
    assert max(found) == len(path) - 1


def test_follower_does_not_jump_to_a_big_blob_on_the_frame_edge_such_as_the_carriers_gear():
    # The carrier's bar and arms are dark, large and attached to the frame edge, close to where a rider
    # last was. They are far brighter-contrast than the rider, so only the size/shape gates keep them out.
    path = _path(6)

    def gear(g):
        g[200:400, 230:400] = 30  # 170 x 200 px dark slab on the right edge, within reach of the rider's last position

    frames = [_frame(i, p) for i, p in enumerate(path)] + [_frame(20 + i, None, gear) for i in range(8)]
    found = follow(frames, 0, _rider_blob(*path[0]), +1)
    assert max(found) == len(path) - 1


def test_follower_does_not_adopt_a_wide_dark_blob_floating_near_the_rider_such_as_their_kite():
    # The kite hangs above the rider and is wider; once the rider is lost it is the nearest dark thing.
    path = _path(6)

    def kite(g):
        g[170:190, 140:190] = 30  # 50 x 20 half-res px, within reach of the last rider position

    frames = [_frame(i, p) for i, p in enumerate(path)] + [_frame(30 + i, None, kite) for i in range(8)]
    found = follow(frames, 0, _rider_blob(*path[0]), +1)
    assert max(found) == len(path) - 1


def test_extend_fills_a_gap_inside_the_track_so_the_zoom_does_not_let_go_mid_jump():
    long_path = _path(30)
    frames = [_frame(i, p) for i, p in enumerate(long_path)]
    strict = {i: _rider_blob(*long_path[i]) for i in range(0, 30, 2) if i not in (10, 12, 14)}
    full = extend(frames, strict)
    assert all(i in full for i in range(8, 17))


def test_extend_leaves_a_short_chain_alone_because_it_is_probably_not_the_rider():
    # Chains under CONT_MIN_CHAIN were hands, kites and spray; growing them is how a wrong zoom gets approved.
    path = _path(30)
    frames = [_frame(i, p) for i, p in enumerate(path)]
    strict = {i: _rider_blob(*path[i]) for i in range(0, 10, 2)}  # five samples, below CONT_MIN_CHAIN
    assert len(strict) < CONT_MIN_CHAIN
    assert extend(frames, strict) == strict


def cv2_quarter(g):
    import cv2
    return cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
