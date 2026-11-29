"""Pure-logic tests for kitecut.track (no video)."""

import numpy as np

from kitecut.track import FULL_H, FULL_W, Blob, pick_track, smooth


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


