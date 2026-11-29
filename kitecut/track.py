"""Locate a distant kitesurfer in GoPro frames so a renderer can zoom in on them.

Method (see the research notes in the spike report): the target is a small dark figure that
sits in clear sky, so it is the only thing in the frame that is both much darker than its
surroundings and surrounded by smooth background. Water, wake, the filming rider's own gear
and clouds all fail the "smooth ring" test or the size test. The target's own kite passes the
same test, so the two blobs are told apart by size and position and the rider is the smaller
one below the kite.

Coordinates everywhere are upright full-resolution pixels (2160 wide x 3840 tall for a GoPro
4K clip with the -90 degree rotation tag), x to the right, y down.
"""

import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

FULL_W, FULL_H = 2160, 3840  # upright GoPro 4K frame
SCALE = 0.25  # detector resolution; measured: 0.25 finds the same rider as 0.5, 1.0 needs retuned kernels

CLOSE_KERNEL_PX = 121  # full-res px: must be larger than the biggest blob we want to see as "dark"
DARK_STEP = 15  # grey levels below the local background for a pixel to count as dark
MIN_HEIGHT_PX = 12  # full-res; smaller blobs are sensor noise, birds, spray
MAX_HEIGHT_PX = 600  # full-res; larger is the filming rider's own kite or a cloud edge
MIN_RING_SMOOTH = 0.7  # fraction of the surrounding ring that must be textureless (sky)
MIN_CONTRAST = 35  # ring brightness minus blob brightness; water clutter stays below ~25
RING_PAD_PX = 60  # full-res search margin around a blob for its surrounding ring


@dataclass
class Blob:
    x: float
    y: float
    w: float
    h: float
    contrast: float
    smooth: float
    conf: float = 1.0  # 1.0 = strict detection under a kite, lower = relaxed search

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> float:
        return self.w * self.h


def _k(px: float, scale: float) -> int:
    """Odd kernel size for `px` full-resolution pixels at the working scale."""
    return max(3, int(round(px * scale)) | 1)


def dark_blobs(gray: np.ndarray, scale: float) -> list[Blob]:
    """Compact dark blobs surrounded by smooth, brighter background, in full-res coordinates."""
    H, W = gray.shape
    g = gray.astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k(CLOSE_KERNEL_PX, scale),) * 2)
    tophat = cv2.morphologyEx(g, cv2.MORPH_CLOSE, kern) - g
    mask = (tophat > DARK_STEP).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((_k(14, scale),) * 2, np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)

    k9 = _k(18, scale)
    mean = cv2.blur(g, (k9, k9))
    tex = np.sqrt(np.maximum(cv2.blur(g * g, (k9, k9)) - mean * mean, 0))
    pad = _k(RING_PAD_PX, scale)
    k_out, k_in = _k(80, scale), _k(20, scale)
    out: list[Blob] = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if h / scale < MIN_HEIGHT_PX or h / scale > MAX_HEIGHT_PX or w / scale > 900:
            continue
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            continue  # touching the frame edge: not a free-flying rider
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        sub = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        outer = cv2.dilate(sub, np.ones((k_out, k_out), np.uint8)) > 0
        ring = outer & (cv2.dilate(sub, np.ones((k_in, k_in), np.uint8)) == 0)
        if not ring.any():
            continue
        smooth = float((tex[y0:y1, x0:x1][ring] < 4).mean())
        contrast = float(g[y0:y1, x0:x1][ring].mean() - g[y0:y1, x0:x1][sub > 0].mean())
        if smooth < MIN_RING_SMOOTH or contrast < MIN_CONTRAST:
            continue
        out.append(Blob(x / scale, y / scale, w / scale, h / scale, contrast, smooth))
    return out


def decode(path: Path, t0: float, t1: float, fps: float, scale: float = 0.5):
    """Yield (t, gray frame) for the window, one ffmpeg process, upright via autorotate."""
    w, h = int(FULL_W * scale), int(FULL_H * scale)
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(path),
        "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # corrupt packets in a source are decoder noise here: the frame count is unchanged
    try:
        k = 0
        while True:
            buf = proc.stdout.read(w * h)
            if len(buf) < w * h:
                break
            yield t0 + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w)
            k += 1
    finally:
        proc.stdout.close()
        proc.wait()


# --- finding the rider under a kite --------------------------------------------------------

BELOW_MIN_TOPHAT = 22  # relaxed darkness for the rider search under a kite (no smooth-ring test)
BELOW_KERNEL_PX = 101  # full-res closing kernel for that search


def find_below(g_half: np.ndarray, kite: Blob) -> Blob | None:
    """Most rider-like small dark blob under `kite` (half-res gray in, full-res Blob out).

    The rider hangs on lines roughly 3-10 kite-sizes below the kite, so search a tall box there.
    Used when the strict smooth-ring test failed because the rider is against cloud or horizon.
    """
    H, W = g_half.shape
    kh = max(kite.h, kite.w)
    x0 = int(max(0, kite.cx - 4 * kh) / 2); x1 = int(min(FULL_W, kite.cx + 4 * kh) / 2)
    y0 = int(max(0, kite.y + kite.h + 0.5 * kh) / 2); y1 = int(min(FULL_H, kite.y + kite.h + 12 * kh) / 2)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    sub = g_half[y0:y1, x0:x1].astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k(BELOW_KERNEL_PX, 0.5),) * 2)
    th = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, kern) - sub
    mask = cv2.morphologyEx((th > BELOW_MIN_TOPHAT).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    best, best_s = None, 0.0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        hh = 2 * h
        if hh < MIN_HEIGHT_PX or hh > 0.9 * kh or 2 * w > 1.2 * kh:
            continue
        if x <= 1 or y <= 1 or x + w >= x1 - x0 - 1 or y + h >= y1 - y0 - 1:
            continue  # clipped by the search box: probably part of something bigger
        score = float(th[lab == i].mean()) * np.sqrt(a)
        if score > best_s:
            best_s, best = score, Blob(2 * (x0 + x), 2 * (y0 + y), 2 * w, hh, float(th[lab == i].max()), 0.0)
    return best


# --- choosing ONE track -----------------------------------------------------------------

MAX_FRAME_BLOBS = 4  # more candidates than this means clutter (gear, spray): frame is dropped
MAX_CY_FRAC = 0.68  # the target is above the horizon; below this is water or the carrier's gear
RIDER_MIN_ASPECT = 1.5  # h/w at or above this is a standing rider, whatever its size

MAX_STEP_PX = 600  # allowed jump between consecutive samples (per sampled frame gap)
MAX_GAP_FRAMES = 3  # frames a track may skip when the rider is momentarily missed
LINK_PENALTY_PX = 400  # distance that costs one point of track score
MIN_TRACK_LEN = 3  # a "track" of fewer detections than this is noise


KITE_MAX_H_PX = 280  # full-res; taller dark blobs are the filming rider's own kite
LONE_CONF = 0.8  # score weight of a tall blob taken as the rider with no kite evidence
BELOW_CONF = 0.6  # score weight of a rider found by the relaxed search under a kite
LONE_MIN_H_PX = 60  # a tall blob with no kite above/rider below is only a rider if this big
RIDER_AREA_FRAC = 0.4  # a rider's blob is smaller than this fraction of its kite's blob


def frame_candidates(g_half: np.ndarray) -> list[Blob]:
    """Rider candidates in one half-resolution frame.

    Every strong dark blob may be the target's kite; the rider is whatever hangs below it.
    A tall, big strong blob is also offered as a rider (the kite may be out of frame). Small tall
    blobs are not: far away the kite is a small tall blob and must not be reported as the rider.
    """
    q = cv2.resize(g_half, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    strong = [b for b in dark_blobs(q, SCALE) if b.cy < MAX_CY_FRAC * FULL_H and b.h <= KITE_MAX_H_PX]
    if not strong or len(strong) > MAX_FRAME_BLOBS:
        return []
    out: list[Blob] = []
    for a in sorted(strong, key=lambda b: -b.area)[:3]:
        kh = max(a.h, a.w)
        below = [
            b for b in strong
            if b is not a and b.area < RIDER_AREA_FRAC * a.area and a.cy < b.cy < a.cy + 12 * kh
            and abs(b.cx - a.cx) < 5 * kh
        ]
        if below:
            out.append(max(below, key=lambda b: b.contrast))
            continue
        r = find_below(g_half, a)
        if r is not None:
            r.conf = BELOW_CONF
            out.append(r)
        if a.h / max(a.w, 1) >= RIDER_MIN_ASPECT and a.h >= LONE_MIN_H_PX:
            out.append(replace(a, conf=LONE_CONF))
    return out


def pick_track(frames: list[tuple[float, list[Blob]]]) -> list[tuple[float, Blob]]:
    """Best single chain of rider-like blobs: high contrast, small hops between samples."""
    nodes: list[tuple[int, float, Blob]] = []
    for fi, (t, blobs) in enumerate(frames):
        for b in blobs:
            nodes.append((fi, t, b))
    best = [0.0] * len(nodes)
    prev = [-1] * len(nodes)
    for i, (fi, _, b) in enumerate(nodes):
        best[i] = b.conf + b.contrast / 100
        for j in range(i - 1, -1, -1):
            fj, _, c = nodes[j]
            if fi - fj > MAX_GAP_FRAMES:
                break
            if fj == fi:
                continue
            dist = float(np.hypot(b.cx - c.cx, b.cy - c.cy))
            if dist > MAX_STEP_PX * (fi - fj):
                continue
            s = best[j] - dist / LINK_PENALTY_PX + b.conf + b.contrast / 100
            if s > best[i]:
                best[i], prev[i] = s, j
    if not nodes:
        return []
    i = int(np.argmax(best))
    chain = []
    while i >= 0:
        chain.append((nodes[i][1], nodes[i][2]))
        i = prev[i]
    chain.reverse()
    return chain if len(chain) >= MIN_TRACK_LEN else []


# --- continuing a confident track --------------------------------------------------------
#
# The strict detector needs a smooth sky ring, so it drops the rider as soon as they descend in front
# of cloud or onto the horizon, although they stay plainly visible. Once a confident track exists the
# rider is followed from its ends and across its gaps with a much weaker test, which is affordable
# because it only looks near where the rider just was. Measured on a typical rider, the matched
# filter "thin dark figure on a brighter surround" peaks at 100-140 where the strict ring test fails,
# and the best clutter peak in the same search circle is about 40-55.

DENSE_FACTOR = 2  # frames decoded per strict sample: the camera swings, so follow at twice the strict rate
CONT_MIN_RESP = 50  # matched-filter response (grey levels) a followed rider must keep
CONT_SCALES = (6, 9, 13)  # centre heights in half-res px: the response drops fast when the box is far from the rider's size
CONT_RADIUS_PX = 250  # full-res search radius around the predicted position
CONT_RADIUS_GROW_PX = 80  # added per consecutive missed frame
CONT_RADIUS_MAX_PX = 400  # cap: a wider net after misses is how a follower ends up on the kite
CONT_MAX_MISS = 5  # dense frames without a rider before the follower gives up
CONT_MAX_WIDTH_GROWTH = 1.8  # a dark run wider than this times the rider's width (+8 px) is the kite or gear
CONT_MIN_CHAIN = 10  # strict detections needed before a track is extended: weaker chains were hands, kites and spray
CONT_MIN_NCC = 0.4  # shape match with the last accepted patch: rider to rider 0.55-0.86, rider to kite 0.1-0.3
CONT_AGREE_PX = 200  # forward and backward followers must agree this closely inside a gap


def _resp_map(g: np.ndarray, ch: int) -> np.ndarray:
    """Surround mean minus centre mean for a centre box ch tall and ch/3 wide: high on thin dark figures."""
    cw = max(2, round(ch / 3))
    sw, sh = cw + 8, ch + 10
    c = cv2.boxFilter(g, -1, (cw, ch))
    s = cv2.boxFilter(g, -1, (sw, sh))
    nc, ns = cw * ch, sw * sh
    return (s * ns - c * nc) / (ns - nc) - c


def _dark_width(g: np.ndarray, x: int, y: int, resp: float) -> float | None:
    """Median width in px of the dark run through (x, y) over 7 rows; None if the peak is not dark enough."""
    H, W = g.shape
    x0, x1 = max(0, x - 24), min(W, x + 25)
    rows = g[max(0, y - 3):y + 4, x0:x1]
    thr = g[max(0, y - 3):y + 4, max(0, x - 1):x + 2].mean() + 0.5 * resp  # halfway between rider and surround
    widths = []
    for row in rows:
        d = row < thr
        cx = min(max(x - x0, 0), len(d) - 1)
        if not d[cx]:
            continue
        lo = hi = cx
        while lo > 0 and d[lo - 1]:
            lo -= 1
        while hi < len(d) - 1 and d[hi + 1]:
            hi += 1
        widths.append(hi - lo + 1)
    return float(np.median(widths)) if widths else None


PATCH_HW, PATCH_HH, PATCH_SHIFT = 9, 18, 3  # half-res half-sizes of the appearance patch, search slack


def _patch(g: np.ndarray, x: int, y: int, slack: int = 0) -> np.ndarray | None:
    """Half-res patch around (x, y), grown by `slack` on every side; None if it leaves the frame."""
    hw, hh = PATCH_HW + slack, PATCH_HH + slack
    if x - hw < 0 or y - hh < 0 or x + hw + 1 > g.shape[1] or y + hh + 1 > g.shape[0]:
        return None
    return g[y - hh:y + hh + 1, x - hw:x + hw + 1].astype(np.float32)


def _ncc(template: np.ndarray, g: np.ndarray, x: int, y: int) -> float:
    """Best normalised correlation of `template` with the frame around (x, y), allowing a small shift."""
    area = _patch(g, x, y, PATCH_SHIFT)
    if area is None:
        return -1.0
    return float(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED).max())


def follow(frames: list[np.ndarray], start: int, last: Blob, direction: int, stop: int | None = None) -> dict[int, Blob]:
    """Follow the rider from frame `start` (where `last` was found) one frame at a time.

    `frames` are half-resolution gray. Returns {frame index: Blob} for the frames where the rider was
    found, stopping after CONT_MAX_MISS frames without one, at the end of `frames`, or before `stop`.
    A candidate must be a thin dark figure near the predicted position and not much wider than the
    rider was: the kite and the carrier's gear are wider, and larger gear touches the frame edge.
    """
    H, W = frames[0].shape
    pos = np.array([last.cx, last.cy])
    vel = np.zeros(2)
    w0, h0, miss, found = last.w, last.h, 0, {}
    template = _patch(frames[start], int(pos[0] / 2), int(pos[1] / 2))
    if template is None:
        return found
    i = start + direction
    while 0 <= i < len(frames) and (stop is None or (i < stop if direction > 0 else i > stop)):
        R = min(CONT_RADIUS_PX + CONT_RADIUS_GROW_PX * miss, CONT_RADIUS_MAX_PX)
        pred = pos + 0.5 * vel
        x0, x1 = int(max(0, (pred[0] - R) / 2)), int(min(W, (pred[0] + R) / 2))
        y0, y1 = int(max(0, (pred[1] - R) / 2)), int(min(H, (pred[1] + R) / 2))
        if x1 - x0 < 8 or y1 - y0 < 8:
            break
        g = frames[i][max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20].astype(np.float32)
        oy, ox = max(0, y0 - 20), max(0, x0 - 20)
        r = np.max([_resp_map(g, ch) for ch in CONT_SCALES], axis=0)[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        peaks = np.argwhere((r == cv2.dilate(r, np.ones((15, 15), np.uint8))) & (r > CONT_MIN_RESP))
        best, best_s = None, 0.0
        for yy, xx in peaks:
            px, py = x0 + int(xx), y0 + int(yy)
            d = float(np.hypot(2 * px - pred[0], 2 * py - pred[1]))
            if d > R or px < 4 or py < 4 or px > W - 5 or py > H - 5:
                continue
            score = float(r[yy, xx]) / (1 + 2 * (d / R) ** 2)
            if score <= max(best_s, CONT_MIN_RESP):
                continue
            wd = _dark_width(g, px - ox, py - oy, float(r[yy, xx]))
            if wd is None or 2 * wd > CONT_MAX_WIDTH_GROWTH * w0 + 8:
                continue
            if _ncc(template, frames[i], px, py) < CONT_MIN_NCC:
                continue
            best_s, best = score, (px, py, 2 * wd, float(r[yy, xx]))
        if best is None:
            miss += 1
            if miss > CONT_MAX_MISS:
                break
        else:
            px, py, wd, resp = best
            new = np.array([2.0 * px, 2.0 * py])
            vel = 0.5 * vel + 0.5 * (new - pos) / (miss + 1)
            pos, miss = new, 0
            template = _patch(frames[i], px, py)
            if template is None:
                break
            w0 = 0.7 * w0 + 0.3 * wd  # the height is not measured here: keep the strict one
            found[i] = Blob(pos[0] - w0 / 2, pos[1] - h0 / 2, w0, h0, resp, 0.0, conf=0.5)
        i += direction
    return found


def extend(frames: list[np.ndarray], chain: dict[int, Blob]) -> dict[int, Blob]:
    """Strict detections {frame index: Blob} plus the followed frames before, between and after them."""
    idx = sorted(chain)
    if len(idx) < CONT_MIN_CHAIN:
        return dict(chain)
    out = dict(chain)
    out.update(follow(frames, idx[-1], chain[idx[-1]], +1))
    out.update(follow(frames, idx[0], chain[idx[0]], -1))
    for a, b in zip(idx, idx[1:]):
        if b - a <= DENSE_FACTOR:
            continue
        fwd = follow(frames, a, chain[a], +1, stop=b)
        bwd = follow(frames, b, chain[b], -1, stop=a)
        for i in range(a + 1, b):
            f, g = fwd.get(i), bwd.get(i)
            if f is not None and g is not None:
                if np.hypot(f.cx - g.cx, f.cy - g.cy) <= CONT_AGREE_PX:
                    out[i] = f
            elif f is not None or g is not None:
                out[i] = f or g  # one follower lost it: its own chain of evidence is still unbroken
    return out


def track_frames(frames: list[np.ndarray], ts: list[float]) -> list[tuple[float, Blob]]:
    """The rider track in dense `frames` (half-res gray, DENSE_FACTOR per strict sample)."""
    strict = [(i, frame_candidates(frames[i])) for i in range(0, len(frames), DENSE_FACTOR)]
    picked = pick_track([(ts[i], c) for i, c in strict])
    by_t = {round(ts[i], 3): i for i, _ in strict}
    chain = {by_t[round(t, 3)]: b for t, b in picked}
    full = extend(frames, chain)
    # Report on the strict sampling grid only: callers count detections per strict sample.
    return [(ts[i], full[i]) for i in sorted(full) if i % DENSE_FACTOR == 0 or i in chain]


def locate(path: Path, t0: float, t1: float, fps: float = 5.0) -> list[tuple[float, float, float, float]]:
    """(t, cx, cy, size) per sampled frame where the rider was found, upright full-res pixels."""
    dense = list(decode(path, t0, t1, fps * DENSE_FACTOR))
    if not dense:
        return []
    ts, frames = [t for t, _ in dense], [g for _, g in dense]
    return [(t, b.cx, b.cy, b.h) for t, b in track_frames(frames, ts)]


# --- turning detections into a camera path ------------------------------------------------

OUTLIER_PX = 500  # a point this far from the median of its neighbours is dropped
SMOOTH_SIGMA_S = 0.4  # low-pass width; the crop is half the frame, so lag of this size is fine


def smooth(points, t0: float, t1: float, out_fps: float) -> list[tuple[float, float, float]]:
    """Interpolate gaps, drop lone outliers, low-pass; returns (t, cx, cy) on a regular grid.

    Before the first / after the last detection the path holds the nearest detection. Output is
    clamped to the upright frame. Empty input gives an empty path (caller keeps a static crop).
    """
    pts = sorted((float(p[0]), float(p[1]), float(p[2])) for p in points)
    if not pts:
        return []
    t = np.array([p[0] for p in pts])
    xy = np.array([[p[1], p[2]] for p in pts])
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        nb = [j for j in range(max(0, i - 2), min(len(pts), i + 3)) if j != i]
        if len(nb) >= 2 and np.hypot(*(xy[i] - np.median(xy[nb], axis=0))) > OUTLIER_PX:
            keep[i] = False
    if not keep.any():  # degenerate input: trust it rather than return nothing
        keep[:] = True
    t, xy = t[keep], xy[keep]
    n = max(int(round((t1 - t0) * out_fps)) + 1, 2)
    grid = np.linspace(t0, t1, n)
    path = np.stack([np.interp(grid, t, xy[:, c]) for c in range(2)], axis=1)
    sigma = SMOOTH_SIGMA_S * out_fps
    half = int(3 * sigma) + 1
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(path, ((half, half), (0, 0)), mode="edge")
    path = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(2)], axis=1)
    path[:, 0] = np.clip(path[:, 0], 0, FULL_W)
    path[:, 1] = np.clip(path[:, 1], 0, FULL_H)
    return [(float(g), float(x), float(y)) for g, (x, y) in zip(grid, path)]
