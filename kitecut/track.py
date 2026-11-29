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


def locate(path: Path, t0: float, t1: float, fps: float = 5.0) -> list[tuple[float, float, float, float]]:
    """(t, cx, cy, size) per sampled frame where the rider was found, upright full-res pixels."""
    frames = [(t, frame_candidates(g)) for t, g in decode(path, t0, t1, fps)]
    return [(t, b.cx, b.cy, b.h) for t, b in pick_track(frames)]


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
