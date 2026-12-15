"""Local video position labeler: which of several same-pitch positions is being played.

Input per task: two video frames just after a note onset, and 2-5 candidate positions
``{string, fret}`` that all sound the same pitch. Output: the chosen option letter, a
confidence in 0-1, or "X" when no fretboard / fretting hand is found.

Pipeline (classical CV + optional MediaPipe hand keypoints):

1. Neck: long near-parallel lines (strings) from Canny + Hough; the densest bundle is the
   neck. Its outer lines give the band; the image is resampled into a straight "strip" whose
   x axis runs along the neck (``u``) and whose y axis crosses it (``t`` in 0..1 between the
   outer strings).
2. Fret wires: thin bright vertical ridges in the strip (shear-searched so slanted frets
   count). Peaks are fitted with the projective equal-temperament grid
   ``u(m) = (a + b g^m) / (1 + c g^m)``, ``g = 2^(-1/12)``, by RANSAC over peak triples.
   This gives a continuous relative fret index ``m(u)``; absolute fret = ``m + k``.
3. Numbering ``k``: the grid is self-similar, so ``k`` needs anchors: a nut (last wire with
   no wires beyond it), inlay dots in the right fret spaces (3,5,7,9,12,15,17...), and the
   ratio of fret spacing to the string spread (shrinks ~7%/fret). Each candidate ``k``
   gets a log score; a softmax gives a posterior.
4. Fretting hand: skin pixels inside the fretboard band (per column), plus MediaPipe
   fingertips when the hand is detected. Both are mapped to continuous fret coordinates.
5. Choice: each option's fret ``f`` is compared with the hand evidence (finger sits in the
   space ``(f-1, f)``); open strings win when no fretted option is near the hand. Option
   probabilities are averaged over the numbering posterior; confidence = top probability.

The pure-geometry helpers at the top (grid model, option scoring) use numpy only, so they
can be unit-tested without OpenCV/MediaPipe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 2.0 ** (-1.0 / 12.0)
INLAY_SPACES = {3: 1.0, 5: 1.0, 7: 1.0, 9: 1.0, 12: 1.5, 15: 1.0, 17: 1.0, 19: 0.7, 21: 0.7}
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}


# --------------------------------------------------------------------------------------
# Pure geometry (numpy only)
# --------------------------------------------------------------------------------------

def fret_distance(n: float, scale: float = 1.0) -> float:
    """Distance from the nut to fret ``n`` for a string of length ``scale``."""
    return scale * (1.0 - G ** n)


def fit_grid(us, ms):
    """Least-squares fit of ``u = (a + b g^m) / (1 + c g^m)`` to fret positions.

    ``us``: pixel positions, ``ms``: integer (relative) fret indices. Needs >= 3 points.
    Returns (a, b, c). Linear in the unknowns after multiplying out:
    ``a + b g^m - c u g^m = u``.
    """
    us = np.asarray(us, float)
    gm = G ** np.asarray(ms, float)
    A = np.stack([np.ones_like(us), gm, -us * gm], axis=1)
    sol, *_ = np.linalg.lstsq(A, us, rcond=None)
    return tuple(float(x) for x in sol)


def grid_u(params, m):
    a, b, c = params
    gm = G ** np.asarray(m, float)
    return (a + b * gm) / (1.0 + c * gm)


def grid_m(params, u):
    """Inverse of :func:`grid_u`: continuous relative fret index at pixel ``u`` (nan if outside)."""
    a, b, c = params
    u = np.asarray(u, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (u - a) / (b - c * u)
        out = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)) / math.log(G), np.nan)
    return out


def option_distance(fret: int, hand_frets, finger_offset: float = 0.35, tol: float = 0.5) -> float:
    """Distance (in frets) between a fretted option and the hand evidence.

    ``hand_frets``: list of (lo, hi) continuous fret intervals where the fretting hand's
    fingers are (a fingertip is an interval with lo == hi). A finger stopping fret ``f``
    sits in the space between wires ``f-1`` and ``f``, near ``f - finger_offset``.
    """
    if not hand_frets:
        return float("inf")
    c = fret - finger_offset
    best = float("inf")
    for lo, hi in hand_frets:
        if lo > hi:
            lo, hi = hi, lo
        d = 0.0 if lo - tol <= c <= hi + tol else min(abs(c - lo), abs(c - hi)) - tol
        best = min(best, d)
    return best


OPEN_DIST = 0.3  # open string wins unless a fretted option lies within ~0.3 fret of the hand
                 # (chosen leave-one-lesson-out, see scripts/video_position_bench.py)


def option_probs(options: dict, hand_frets, open_dist: float = OPEN_DIST, tau: float = 0.7,
                 finger_offset: float = 0.35, tol: float = 0.5):
    """Softmax over options from distances to hand evidence.

    ``options``: {letter: {"string": s, "fret": f}}. Open strings (fret 0) get the constant
    distance ``open_dist``: they win when no fretted option is close to the hand. An open note
    can ring while the hand holds other strings nearby, so a fretted option must sit under the
    hand itself (not merely near it) to beat the open string.
    """
    letters = sorted(options)
    d = []
    for L in letters:
        f = int(options[L]["fret"])
        d.append(open_dist if f == 0 else option_distance(f, hand_frets, finger_offset, tol))
    d = np.array(d, float)
    if not np.isfinite(d).any():
        return {L: 1.0 / len(letters) for L in letters}
    d = np.where(np.isfinite(d), d, 50.0)
    z = np.exp(-(d - d.min()) / tau)
    z /= z.sum()
    return {L: float(p) for L, p in zip(letters, z)}


def lowest_fret_letter(options: dict) -> str:
    return min(options, key=lambda L: (options[L]["fret"], L))


# --------------------------------------------------------------------------------------
# Image processing (OpenCV)
# --------------------------------------------------------------------------------------

@dataclass
class Neck:
    c: float
    s: float
    angle: float
    umin: float
    umax: float
    top: tuple  # (a, b): v = a + b*u
    bot: tuple
    n_lines: int

    def v_top(self, u):
        return self.top[0] + self.top[1] * np.asarray(u, float)

    def v_bot(self, u):
        return self.bot[0] + self.bot[1] * np.asarray(u, float)

    def to_uv(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return x * self.c + y * self.s, -x * self.s + y * self.c

    def to_ut(self, x, y):
        u, v = self.to_uv(x, y)
        tp, bt = self.v_top(u), self.v_bot(u)
        return u, (v - tp) / np.maximum(bt - tp, 1e-6)

    def to_xy(self, u, t):
        u = np.asarray(u, float)
        v = self.v_top(u) + np.asarray(t, float) * (self.v_bot(u) - self.v_top(u))
        return u * self.c - v * self.s, u * self.s + v * self.c


def _lines(gray, canny=(50, 150)):
    import cv2

    e = cv2.Canny(gray, canny[0], canny[1])
    L = cv2.HoughLinesP(e, 1, np.pi / 360, 80, minLineLength=150, maxLineGap=10)
    if L is None:
        return np.zeros((0, 4))
    return np.asarray(L).reshape(-1, 4).astype(float)


def find_neck(gray, angle_prior: float | None = None) -> Neck | None:
    """Find the guitar neck as the densest bundle of long near-parallel lines."""
    c = find_necks(gray, angle_prior, max_n=1)
    return c[0] if c else None


def find_necks(gray, angle_prior: float | None = None, max_n: int = 3, canny=(50, 150),
               n_angles: int = 1) -> list:
    """Candidate necks (bundles of long near-parallel lines), best first.

    ``n_angles``: how many dominant line directions to try (a second direction catches the
    neck when the frame has other long straight structure, e.g. a picture-in-picture panel).
    """
    L = _lines(gray, canny)
    if len(L) < 3:
        return []
    ang = np.degrees(np.arctan2(L[:, 3] - L[:, 1], L[:, 2] - L[:, 0]))
    ang = (ang + 90) % 180 - 90
    ln = np.hypot(L[:, 3] - L[:, 1], L[:, 2] - L[:, 0])
    keep = np.abs(ang) < 50
    L, ang, ln = L[keep], ang[keep], ln[keep]
    if len(L) < 3:
        return []
    h, _ = np.histogram(ang, bins=100, range=(-50, 50), weights=ln)
    h = np.convolve(h, [1, 2, 3, 2, 1], "same")
    if angle_prior is not None:
        centers = np.arange(100) - 50 + 0.5
        h = h * np.exp(-0.5 * ((centers - angle_prior) / 6.0) ** 2) + 1e-9
    doms = []
    hh = h.copy()
    for _ in range(n_angles):
        i = int(np.argmax(hh))
        if hh[i] <= 0 or (doms and hh[i] < 0.2 * h[doms[0]]):
            break
        doms.append(i)
        hh[max(0, i - 6):i + 7] = 0
    out = []
    for i in doms:
        out += _necks_at_angle(L, ang, ln, float(i - 50 + 0.5), max_n)
    return out


def _necks_at_angle(L, ang, ln, dom, max_n):
    sel = np.abs(ang - dom) < 4
    L, ln = L[sel], ln[sel]
    if len(L) < 3:
        return []
    th = math.radians(dom)
    c, s = math.cos(th), math.sin(th)
    u1 = L[:, 0] * c + L[:, 1] * s
    v1 = -L[:, 0] * s + L[:, 1] * c
    u2 = L[:, 2] * c + L[:, 3] * s
    v2 = -L[:, 2] * s + L[:, 3] * c
    vm = (v1 + v2) / 2
    order = np.argsort(vm)
    clusters, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if vm[b] - vm[a] < 25:
            cur.append(b)
        else:
            clusters.append(cur)
            cur = [b]
    clusters.append(cur)

    def cl_score(cl):
        cl = np.array(cl)
        return ln[cl].sum() * (1 + np.ptp(vm[cl]) / 20.0)

    # neighbouring bundles may be parts of one neck (strings on a light board are faint)
    merged = []
    for i in range(len(clusters) - 1):
        a, b = clusters[i], clusters[i + 1]
        if vm[b].min() - vm[a].max() < 60 and np.ptp(vm[np.r_[a, b]]) < 260:
            merged.append(list(a) + list(b))
    out = []
    ranked = sorted(clusters, key=cl_score, reverse=True)[:max_n]
    ranked += sorted(merged, key=cl_score, reverse=True)[:max(1, max_n // 2)]
    for cl in ranked:
        cl = np.array(cl)
        if len(cl) < 3 or np.ptp(vm[cl]) < 12:
            continue
        out.append(_neck_from_cluster(cl, u1, v1, u2, v2, vm, c, s, dom))
    return out


def shift_neck(neck: Neck, x0: float, y0: float) -> Neck:
    """Neck found in a crop whose top-left corner is (x0, y0), in full-image coordinates."""
    du = x0 * neck.c + y0 * neck.s
    dv = -x0 * neck.s + y0 * neck.c

    def ln(e):
        return (e[0] + dv - e[1] * du, e[1])

    return Neck(c=neck.c, s=neck.s, angle=neck.angle, umin=neck.umin + du, umax=neck.umax + du,
                top=ln(neck.top), bot=ln(neck.bot), n_lines=neck.n_lines)


def _neck_from_cluster(cl, u1, v1, u2, v2, vm, c, s, dom):
    slopes = (v2[cl] - v1[cl]) / (u2[cl] - u1[cl] + 1e-9)
    slope = float(np.median(slopes))
    uc = float(np.median(np.r_[u1[cl], u2[cl]]))
    vc = vm[cl] + slope * (uc - (u1[cl] + u2[cl]) / 2)  # each line's v at uc

    def edge(which):
        lo = vc.min() if which == "top" else vc.max()
        pick = cl[np.abs(vc - lo) < 6]
        pu = np.r_[u1[pick], u2[pick]]
        pv = np.r_[v1[pick], v2[pick]]
        if np.ptp(pu) > 80:
            b, a = np.polyfit(pu, pv, 1)
            if abs(b - slope) > 0.05:
                b = slope
                a = float(np.median(pv - b * pu))
        else:
            b = slope
            a = float(np.median(pv - b * pu))
        return float(a), float(b)

    top, bot = edge("top"), edge("bot")
    return Neck(c=c, s=s, angle=dom, umin=float(min(u1[cl].min(), u2[cl].min())),
                umax=float(max(u1[cl].max(), u2[cl].max())), top=top, bot=bot, n_lines=int(len(cl)))


def make_strip(img, neck: Neck, H: int = 64, pad: float = 0.25, margin: float = 250.0, region=None,
               t_range=None):
    """Resample the neck into a straight strip. Returns (strip, us, ts, valid).

    ``region``: optional (x0, y0, x1, y1) panel; pixels outside it are not valid.
    """
    import cv2

    hgt, wid = img.shape[:2]
    # u range limited to image bounds along the neck line
    corners = np.array([[0, 0], [wid, 0], [0, hgt], [wid, hgt]], float)
    cu = corners[:, 0] * neck.c + corners[:, 1] * neck.s
    us = np.arange(max(cu.min(), neck.umin - margin), min(cu.max(), neck.umax + margin))
    ts = np.linspace(-pad, 1 + pad, H) if t_range is None else np.linspace(t_range[0], t_range[1], H)
    U, T = np.meshgrid(us, ts)
    X, Y = neck.to_xy(U, T)
    st = cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if region is None:
        region = (0, 0, wid, hgt)
    x0, y0, x1, y1 = region
    valid = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
    return st, us, ts, valid


def fret_profile(strip_gray, ts, valid):
    """Per-column fret-wire evidence (fraction of inner rows with a thin bright ridge)."""
    import cv2

    g = cv2.GaussianBlur(strip_gray.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=2.0)
    rows = np.where((ts > 0.12) & (ts < 0.88))[0]
    inner = g[rows]
    vinner = valid[rows]
    h = inner.shape[0]
    best = None
    thr0 = None
    for sh in np.linspace(-0.8, 0.8, 17):
        M = np.float32([[1, sh, -sh * h / 2], [0, 1, 0]])
        sg = cv2.warpAffine(inner, M, (inner.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
        sv = cv2.warpAffine(vinner.astype(np.uint8), M, (inner.shape[1], h), flags=cv2.INTER_NEAREST) > 0
        gl, gr = np.roll(sg, 2, 1), np.roll(sg, -2, 1)
        r = (2 * sg - gl - gr) - 1.0 * np.abs(gl - gr)
        r = np.clip(r, 0, None)
        r[~sv] = 0
        if thr0 is None:  # threshold from the first shear; percentiles are the slow part
            thr0 = max(np.percentile(r[sv], 90) if sv.any() else 1.0, 4.0)
        thr = thr0
        frac = (r > thr).mean(0)
        sc = np.sort(frac)[-25:].sum()
        if best is None or sc > best[0]:
            best = (sc, sh, frac)
    _, sh, frac = best
    frac = np.convolve(frac, [0.25, 0.5, 0.25], "same")
    return frac, sh


def find_peaks(prof, min_sep: int = 4, rel: float = 0.25, max_n: int = 34):
    p = np.asarray(prof)
    if p.max() <= 0:
        return np.zeros(0, int)
    cand = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]))[0] + 1
    top = np.sort(p[cand])[-12:] if len(cand) else np.array([1.0])
    thr = max(0.12, rel * float(np.median(top)))
    cand = cand[p[cand] >= thr]
    cand = cand[np.argsort(-p[cand])]
    chosen = []
    for c in cand:
        if all(abs(c - d) >= min_sep for d in chosen):
            chosen.append(c)
        if len(chosen) >= max_n:
            break
    return np.array(sorted(chosen), int)


@dataclass
class Grid:
    params: tuple
    inlier_ms: list
    inlier_us: list
    score: float
    m_lo: int
    m_hi: int


def fit_fret_grid(peaks_u, weights, rng_seed: int = 0) -> Grid | None:
    """RANSAC the equal-temperament grid through fret-wire peaks."""
    P = np.asarray(peaks_u, float)
    W = np.asarray(weights, float)
    n = len(P)
    if n < 4:
        return None
    best = None
    steps = [(1, 1), (1, 2), (2, 1)]
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            for l in range(j + 1, min(n, j + 4)):
                for s1, s2 in steps:
                    us = [P[i], P[j], P[l]]
                    ms = [0, s1, s1 + s2]
                    d1 = (P[j] - P[i]) / s1
                    d2 = (P[l] - P[j]) / s2
                    if d1 < 6 or d2 < 6:
                        continue
                    q = d2 / d1
                    if not (0.86 < q < 0.995 or 1 / 0.995 < q < 1 / 0.86):
                        continue
                    if q > 1:  # spacing grows to the right: the nut is on the right
                        ms = [-x for x in ms]
                    try:
                        prm = fit_grid(us, ms)
                    except np.linalg.LinAlgError:
                        continue
                    g = _score_grid(prm, P, W)
                    if g is not None and (best is None or g.score > best.score):
                        best = g
    if best is None:
        return None
    for _ in range(3):  # refine
        if len(best.inlier_us) < 4:
            break
        prm = fit_grid(best.inlier_us, best.inlier_ms)
        g = _score_grid(prm, P, W)
        if g is None or g.score < best.score * 0.9:
            break
        best = g
    if best.m_hi - best.m_lo > 22:
        best = _trim_grid(best)
    return best


def _trim_grid(g: Grid, max_gap: int = 2) -> Grid | None:
    """Keep the strongest near-contiguous run of inlier wires (drops far spurious ones)."""
    ms, us = g.inlier_ms, g.inlier_us
    runs, cur = [], [0]
    for i in range(1, len(ms)):
        if ms[i] - ms[i - 1] <= max_gap:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    r = max(runs, key=len)
    while ms[r[-1]] - ms[r[0]] > 22:
        r = r[1:] if len(r) > 1 else r
        if len(r) <= 1:
            break
    if len(r) < 4:
        return g
    return Grid(params=g.params, inlier_ms=[ms[i] for i in r], inlier_us=[us[i] for i in r],
                score=g.score, m_lo=int(ms[r[0]]), m_hi=int(ms[r[-1]]))


def _score_grid(prm, P, W, tol: float = 0.15):
    m = grid_m(prm, P)
    if not np.isfinite(m).any():
        return None
    mr = np.round(m)
    res = np.abs(m - mr)
    ok = np.isfinite(m) & (res < tol)
    if ok.sum() < 4:
        return None
    # spacing sanity: local spacing must be >= 6 px
    us_ok, ms_ok, w_ok = P[ok], mr[ok].astype(int), W[ok]
    # one peak per index (best weight)
    best_by_m = {}
    for u, mm, w, r in zip(us_ok, ms_ok, w_ok, res[ok]):
        sc = w * (1 - r / tol)
        if mm not in best_by_m or sc > best_by_m[mm][1]:
            best_by_m[mm] = (u, sc)
    ms = sorted(best_by_m)
    if len(ms) < 4:
        return None
    sp = np.diff(grid_u(prm, np.arange(ms[0] - 1, ms[-1] + 2)))
    if np.any(np.abs(sp) < 5) or np.any(np.sign(sp) != np.sign(sp[0])):
        return None
    q = np.abs(sp[1:]) / np.abs(sp[:-1])  # spacing must shrink with m (toward the body)
    if np.any(q < 0.84) or np.any(q > 0.998):
        return None
    # contiguity bonus: count indices in the longest near-contiguous run
    score = sum(v[1] for v in best_by_m.values())
    gaps = np.diff(ms)
    score -= 0.15 * np.sum(np.maximum(gaps - 1, 0))
    return Grid(params=prm, inlier_ms=ms, inlier_us=[best_by_m[k][0] for k in ms],
                score=float(score), m_lo=int(ms[0]), m_hi=int(ms[-1]))


def skin_mask(bgr):
    import cv2

    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycc[..., 0].astype(int), ycc[..., 1].astype(int), ycc[..., 2].astype(int)
    return (Cr > 138) & (Cr < 180) & (Cb > 77) & (Cb < 130) & (Y > 70)


def hand_mask(strip_bgr, board_region, kw: int = 9, ts=None):
    """Skin pixels that are clearly brighter than the fretboard, as blobs (not wires/strings).

    ``board_region``: boolean mask of strip pixels that are on the fretboard; its median
    luma is the reference (the hand covers only part of it).
    """
    import cv2

    ycc = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2YCrCb)
    Y = ycc[..., 0].astype(float)
    ymed = float(np.median(Y[board_region])) if board_region.any() else 60.0
    Cr = ycc[..., 1].astype(float)
    Cb = ycc[..., 2].astype(float)
    # bright skin is often overexposed (low chroma), so the chroma test is loose
    if ymed < 120:  # dark (rosewood/ebony) board: skin is much brighter
        m = (Y > ymed + 40) & (Cr > 131) & (Cr < 180) & (Cr - Cb > 6) & (Cb > 77)
    else:  # light (maple) board: skin differs by hue (less yellow), not brightness
        lab = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2LAB).astype(float)
        A, B = lab[..., 1] - 128.0, lab[..., 2] - 128.0
        a0 = float(np.median(A[board_region])) if board_region.any() else 15.0
        b0 = float(np.median(B[board_region])) if board_region.any() else 35.0
        dist = np.hypot(A - a0, B - b0)
        chroma = np.hypot(A, B)
        m = (dist > 11) & (chroma > 9) & (A > 3) & (Y > 50) & (Y < 250)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, kw), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if ts is not None:
        # fingers reach over the edge of the fretboard; inlay dots sit inside it
        n, lab = cv2.connectedComponents(m)
        inside = (ts > 0.04) & (ts < 0.96)
        keep = np.zeros(n, bool)
        outside_rows = ~inside
        if n > 1:
            touched = np.unique(lab[outside_rows][lab[outside_rows] > 0])
            keep[touched] = True
        m = keep[lab].astype(np.uint8)
    return m > 0


# --------------------------------------------------------------------------------------
# Per-frame analysis
# --------------------------------------------------------------------------------------

@dataclass
class FrameGeom:
    ok: bool
    reason: str = ""
    neck: Neck | None = None
    grid: Grid | None = None
    k_post: dict = field(default_factory=dict)  # absolute fret = m + k
    hand_m: list = field(default_factory=list)  # (lo, hi) in relative m
    tips_m: list = field(default_factory=list)
    cues: dict = field(default_factory=dict)
    debug: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)


@dataclass
class Cand:
    """One neck hypothesis with its fret grid and validation features."""
    neck: Neck
    region: tuple
    grid: Grid | None = None
    channel: str = "bright"
    feats: dict = field(default_factory=dict)
    val: float = 0.0


CHANNELS = ("bright", "desat", "dark")


def _channel(st, name):
    import cv2

    if name == "bright":
        return cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
    if name == "dark":
        return 255 - cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
    if name == "desat":  # metal wires are grey; wood (maple, rosewood) is coloured
        return 255 - cv2.cvtColor(st, cv2.COLOR_BGR2HSV)[..., 1]
    raise ValueError(name)


def _row_profile(img, neck: Neck, u_lo, u_hi, t_lo, t_hi, H, region=None, edges=False):
    """Per-row profiles across the neck, as medians along its length (``u_lo..u_hi``).

    Returns (t, ridge) or, with ``edges``, (t, ridge, step): ``ridge`` = thin-line strength
    (strings), ``step`` = signed brightness step (board edges). None when too little is valid.
    """
    import cv2
    import warnings

    st, us, ts, valid = make_strip(img, neck, H=H, pad=0.0, margin=0.0, region=region,
                                   t_range=(t_lo, t_hi))
    g = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), sigmaX=4.0, sigmaY=0.7)
    uc = 0.5 * (u_lo + u_hi)
    w = float(neck.v_bot(uc) - neck.v_top(uc))
    px_row = max((t_hi - t_lo) * w / max(H - 1, 1), 1e-3)
    o = int(max(1, round(2.5 / px_row)))  # offset ~ a string's width
    gl, gc, gr = g[:-2 * o], g[o:-o], g[2 * o:]
    step = np.abs(gl - gr)  # thin lines (strings) count; one-sided steps (board edges) do not
    d2 = np.maximum(np.maximum(2 * gc - gl - gr, gl + gr - 2 * gc) - step, 0.0)
    cols = (us >= u_lo) & (us <= u_hi)
    m = valid[:-2 * o] & valid[2 * o:] & cols[None, :]
    tr = ts[o:-o]
    none = (tr, None, None) if edges else (tr, None)
    if m.sum() < 200:
        return none
    ok = m.sum(1) > 0.3 * cols.sum()
    if ok.sum() < len(tr) // 2:
        return none
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prof = np.nanmedian(np.where(m, d2, np.nan), axis=1)
        sprof = np.nanmedian(np.where(m, gr - gl, np.nan), axis=1) if edges else None
    prof = np.interp(tr, tr[ok], prof[ok])
    if not edges:
        return tr, prof
    sprof = np.where(ok, sprof, 0.0)
    return tr, prof, np.nan_to_num(sprof)


def _comb_scores(tr, prof, D, T0):
    """Six-line comb contrast for arrays of (spacing ``D``, first line ``T0``), in -1..1."""
    D = np.asarray(D, float)[:, None]
    T0 = np.asarray(T0, float)[:, None]
    pon = np.interp(T0 + D * np.arange(6)[None, :], tr, prof)
    poff = np.interp(T0 + D * (np.arange(5)[None, :] + 0.5), tr, prof)
    # every string must show up, so mix the mean with a low quantile of the peaks
    on_v = 0.5 * pon.mean(1) + 0.5 * np.sort(pon, 1)[:, 1]
    off = poff.mean(1)
    sc = (on_v - off) / (on_v + off + 1.0)
    sc[(T0[:, 0] < tr[0]) | (T0[:, 0] + 5 * D[:, 0] > tr[-1])] = -9.0
    return sc


def _comb(tr, prof, d_range, t0_range, n_d=14, n_t0=40):
    """Best six-line comb in a row profile: (score, t_first, spacing)."""
    Dg, Tg = np.meshgrid(np.linspace(d_range[0], d_range[1], n_d),
                         np.linspace(t0_range[0], t0_range[1], n_t0), indexing="ij")
    sc = _comb_scores(tr, prof, Dg.ravel(), Tg.ravel())
    i = int(np.argmax(sc))
    return float(sc[i]), float(Tg.ravel()[i]), float(Dg.ravel()[i])


def string_score(img, neck: Neck, u_lo: float, u_hi: float, region=None, H: int = 128):
    """How strongly six evenly spaced long lines (strings) run along the band ``t`` in 0..1.

    Text, panel borders and other straight structure lack the six-line comb, so they score
    low. Returns (score, spacing) with spacing in ``t``.
    """
    tr, prof = _row_profile(img, neck, u_lo, u_hi, -0.25, 1.25, H, region)
    if prof is None:
        return 0.0, 0.0
    sc, t0, d = _comb(tr, prof, (0.13, 0.24), (-0.12, 0.25), n_d=12, n_t0=19)
    return sc, d


def _band_neck(neck: Neck, t0: float, t1: float) -> Neck:
    """The neck with its band moved to ``t0..t1`` of the current band (keeps the taper)."""
    top = (neck.top[0] + t0 * (neck.bot[0] - neck.top[0]), neck.top[1] + t0 * (neck.bot[1] - neck.top[1]))
    bot = (neck.top[0] + t1 * (neck.bot[0] - neck.top[0]), neck.top[1] + t1 * (neck.bot[1] - neck.top[1]))
    return Neck(c=neck.c, s=neck.s, angle=neck.angle, umin=neck.umin, umax=neck.umax,
                top=top, bot=bot, n_lines=neck.n_lines)


def refine_band(img, neck: Neck, u_lo: float, u_hi: float, region=None):
    """Re-place the band edges on the outer strings.

    The line bundle that proposed the neck may hold only some strings, or a board edge, so
    its outer lines need not be strings 1 and 6. Two estimates, both required to overlap the
    proposed band: (1) six evenly spaced thin lines (strings; dark boards, sharp video);
    (2) the strongest pair of opposite brightness steps 45-260 px apart (the board edges;
    light boards and soft video, where strings vanish), with the strings put 7% inside.
    Returns a list of (neck, kind, score).
    """
    w = float(np.median(neck.v_bot(np.array([u_lo, u_hi])) - neck.v_top(np.array([u_lo, u_hi]))))
    if w < 4:
        return []
    ext = max(1.6, 110.0 / w)
    t_lo, t_hi = -ext, 1.0 + ext
    H = int(np.clip((t_hi - t_lo) * w / 2.0, 120, 400))
    tr, prof, sprof = _row_profile(img, neck, u_lo, u_hi, t_lo, t_hi, H, region, edges=True)
    if prof is None:
        return []
    out = []
    d_lo, d_hi = 8.0 / w, 45.0 / w  # string spacing 8-45 px: smaller necks are unreadable
    Ds, Ts = [], []
    for d in np.linspace(d_lo, d_hi, 24):
        t0 = np.linspace(max(t_lo, -0.5 - 5 * d), min(1.5, t_hi - 5 * d), 50)
        # the comb must overlap the proposed band by half of the smaller of the two
        ov = np.minimum(t0 + 5 * d, 1.0) - np.maximum(t0, 0.0)
        t0 = t0[ov >= 0.5 * min(5 * d, 1.0)]
        Ds.append(np.full(len(t0), d))
        Ts.append(t0)
    Ds, Ts = np.concatenate(Ds), np.concatenate(Ts)
    best = (-9.0, 0.0, 0.0)
    if len(Ds):
        sc = _comb_scores(tr, prof, Ds, Ts)
        i = int(np.argmax(sc))
        best = (float(sc[i]), float(Ts[i]), float(Ds[i]))
    if best[0] > 0:
        sc, t0, d = best
        out.append((_band_neck(neck, t0, t0 + 5 * d), "strings", sc))
    # board edges: opposite steps; local extrema of the step profile
    sp = sprof
    ext_i = [i for i in range(1, len(sp) - 1) if abs(sp[i]) >= abs(sp[i - 1]) and abs(sp[i]) >= abs(sp[i + 1])
             and abs(sp[i]) > 6]
    bestp = None
    for i in ext_i:
        for j in ext_i:
            if j <= i or np.sign(sp[i]) == np.sign(sp[j]):
                continue
            wpx = (tr[j] - tr[i]) * w
            if not (45 <= wpx <= 260):
                continue
            ov = min(tr[j], 1.0) - max(tr[i], 0.0)
            if ov < 0.5 * min(tr[j] - tr[i], 1.0):
                continue
            inner = sp[i + 1:j]
            sc = min(abs(sp[i]), abs(sp[j])) - 0.5 * (np.max(np.abs(inner)) if len(inner) else 0.0)
            if bestp is None or sc > bestp[0]:
                bestp = (sc, tr[i], tr[j])
    if bestp is not None and bestp[0] > 4:
        sc, ta, tb = bestp
        out.append((_band_neck(neck, ta + 0.07 * (tb - ta), tb - 0.07 * (tb - ta)), "edges", float(sc)))
    return out


def neck_candidates(img, regions=None, angle_prior=None):
    """Neck hypotheses from every panel and two edge thresholds (deduplicated), interleaved
    so that a cap on how many are evaluated keeps the best of each source."""
    import cv2

    hgt, wid = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    regions = regions or [(0, 0, wid, hgt)]
    sources = []
    for reg in regions:
        x0, y0, x1, y1 = (int(v) for v in reg)
        if x1 - x0 < 160 or y1 - y0 < 60:
            continue
        crop = gray[y0:y1, x0:x1]
        for canny in ((50, 150), (20, 60)):
            sources.append([Cand(neck=shift_neck(nk, x0, y0), region=(x0, y0, x1, y1))
                            for nk in find_necks(crop, angle_prior, max_n=3, canny=canny, n_angles=2)])
    out = []
    for i in range(max((len(x) for x in sources), default=0)):
        for src in sources:
            if i >= len(src):
                continue
            nk = src[i].neck
            dup = False
            for c in out:
                o = c.neck
                if abs(o.angle - nk.angle) < 2.5 and c.region == src[i].region:
                    uc = 0.5 * (nk.umin + nk.umax)
                    if abs(o.v_top(uc) - nk.v_top(uc)) < 10 and abs(o.v_bot(uc) - nk.v_bot(uc)) < 10:
                        dup = True
                        break
            if not dup:
                out.append(src[i])
    return out


def evaluate_candidate(img, cand: Cand, H: int = 64) -> Cand:
    """Fit the fret grid (best of three wire polarities) for the proposed band and for the
    refined bands (strings / board edges), compute validation features for each, and keep the
    most plausible."""
    def fit(neck):
        st, us, ts, valid = make_strip(img, neck, H=H, region=cand.region)
        best = None
        for ch in CHANNELS:
            prof, shear = fret_profile(_channel(st, ch), ts, valid)
            pk = find_peaks(prof)
            grid = fit_fret_grid(us[pk], prof[pk]) if len(pk) >= 4 else None
            if grid is None or len(grid.inlier_ms) < 5:
                continue
            if best is None or grid.score > best[0].score:
                best = (grid, ch, shear, len(pk))
        return best, (st, us, ts, valid)

    neck0 = cand.neck
    best0, strip0 = fit(neck0)
    if best0 is not None:
        g0 = best0[0]
        u_lo, u_hi = sorted((float(grid_u(g0.params, g0.m_lo)), float(grid_u(g0.params, g0.m_hi))))
    else:
        u_lo, u_hi = neck0.umin, neck0.umax
    options = [(neck0, "lines", best0, strip0)] if best0 is not None else []
    for neck2, kind, _sc in refine_band(img, neck0, u_lo, u_hi, region=cand.region):
        best2, strip2 = fit(neck2)
        if best2 is not None:
            options.append((neck2, kind, best2, strip2))
    if not options:
        cand.grid = None
        cand.val = 0.0
        cand.feats = {"reason": "no fret grid"}
        return cand
    scored = []
    for neck, kind, best, strip in options:
        f = _cand_features(img, cand.region, neck, best, strip)
        f["band"] = kind
        scored.append((validation_score(f), f, neck, best))
    val, f, neck, best = max(scored, key=lambda x: x[0])
    cand.neck, cand.grid, cand.channel, cand.feats, cand.val = neck, best[0], best[1], f, val
    return cand


def _cand_features(img, region, neck, best, strip):
    import cv2

    st, us, ts, valid = strip
    grid, ch, shear, npk = best
    prm = grid.params
    u_a, u_b = sorted((float(grid_u(prm, grid.m_lo)), float(grid_u(prm, grid.m_hi))))
    spread = neck.v_bot(us) - neck.v_top(us)
    col = np.clip(np.round(0.5 * (u_a + u_b) - us[0]).astype(int), 0, len(us) - 1)
    spread_px = float(spread[col])
    # board colour inside the band, between the outermost wires
    rows_in = (ts > 0.15) & (ts < 0.85)
    colmask = (us >= u_a) & (us <= u_b)
    reg = rows_in[:, None] & colmask[None, :] & valid
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)
    luma = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
    board_y = float(np.median(luma[reg])) if reg.any() else 0.0
    board_s = float(np.median(hsv[..., 1][reg])) if reg.any() else 0.0
    # spacing / spread vs. physics, for the best numbering
    ratio_obs = []
    for m in grid.inlier_ms[1:]:
        if m - 1 not in grid.inlier_ms:
            continue
        u1, u0 = grid_u(prm, m), grid_u(prm, m - 1)
        c = int(round((u0 + u1) / 2 - us[0]))
        if 0 <= c < len(spread) and spread[c] > 5:
            ratio_obs.append((int(m), float(abs(u1 - u0) / spread[c])))
    ratio_dev = 9.0
    if ratio_obs:
        for k in range(-grid.m_lo + 1, 23 - grid.m_hi + 1):
            n = np.array([m + k for m, _ in ratio_obs], float)
            obs = np.array([r for _, r in ratio_obs])
            dev = float(np.median(np.abs(np.log(obs) - np.log(_expected_ratio(n)))))
            ratio_dev = min(ratio_dev, dev)
    # strings (six-line comb) and board edges (opposite steps just outside the outer strings)
    tr, prof, sprof = _row_profile(img, neck, u_a, u_b, -0.45, 1.45, 160, region, edges=True)
    if prof is None:
        ss, edge = 0.0, 0.0
    else:
        ss = _comb(tr, prof, (0.17, 0.23), (-0.08, 0.08), n_d=7, n_t0=9)[0]
        lo = sprof[(tr > -0.4) & (tr < 0.05)]
        hi = sprof[(tr > 0.95) & (tr < 1.4)]
        edge = 0.0
        if len(lo) and len(hi):
            e1 = max(lo.max(), -hi.min())  # brighter board
            e2 = max(-lo.min(), hi.max())  # darker board
            edge = float(max(min(lo.max(), -hi.min()), min(-lo.min(), hi.max()), 0.0))
            del e1, e2
    n_inl = len(grid.inlier_ms)
    span = grid.m_hi - grid.m_lo + 1
    return dict(
        n_inl=n_inl, inl_frac=n_inl / span, grid_score=float(grid.score), n_peaks=int(npk),
        wire_cov=float(grid.score / n_inl), shear=float(shear), strings=float(ss), edge=edge,
        ratio_dev=float(ratio_dev), spread_px=spread_px, length_px=float(u_b - u_a),
        board_y=board_y, board_s=board_s, light=bool(board_y > 115), channel=ch,
        angle=float(neck.angle),
    )


def validation_score(f: dict) -> float:
    """0..1 plausibility that a candidate is a real fretboard (physical checks only)."""
    if not f or "n_inl" not in f:
        return 0.0
    s_str = max(float(np.clip((f["strings"] - 0.15) / 0.35, 0, 1)),
                float(np.clip((f.get("edge", 0.0) - 8.0) / 25.0, 0, 1)))  # strings or board edges
    s_grid = float(np.clip((f["n_inl"] - 4) / 6.0, 0, 1)) * float(np.clip(f["inl_frac"] / 0.8, 0, 1))
    s_ratio = float(math.exp(-((f["ratio_dev"] / 0.4) ** 2)))
    s_size = float(np.clip((f["spread_px"] - 25) / 35.0, 0, 1))
    return float(s_str * (0.5 + 0.5 * s_grid) * (0.4 + 0.6 * s_ratio) * (0.3 + 0.7 * s_size))


def frame_candidates(img, regions=None, angle_prior=None, max_eval: int = 8) -> list:
    """All evaluated neck candidates of a frame, best validation first."""
    cands = neck_candidates(img, regions, angle_prior)[:max_eval]
    cands = [evaluate_candidate(img, c) for c in cands]
    return sorted(cands, key=lambda c: -c.val)


def analyse_frame(img, hands=None, angle_prior=None, H: int = 64, regions=None,
                  hand_model=None, cand: Cand | None = None) -> FrameGeom:
    """Neck, fret grid, numbering posterior and hand evidence for one frame.

    ``hands``: optional list of MediaPipe hands (21 (x, y) pixel points each) from the full
    frame; ``hand_model``: a MediaPipe HandLandmarker, run on straightened crops along the
    chosen neck (finds small hands, and hands on light fretboards). ``cand``: use this
    already evaluated neck candidate instead of searching (lesson-level selection).
    """
    if cand is None:
        cands = frame_candidates(img, regions, angle_prior)
        cands = [c for c in cands if c.grid is not None]
        if not cands:
            return FrameGeom(ok=False, reason="no neck")
        cand = cands[0]
    if cand.grid is None:
        return FrameGeom(ok=False, reason="no fret grid", neck=cand.neck)
    return finalize(img, cand, hands=hands, hand_model=hand_model, H=H)


def finalize(img, cand: Cand, hands=None, hand_model=None, H: int = 64) -> FrameGeom:
    """Numbering cues, posterior and hand evidence for a chosen neck candidate."""
    import cv2

    neck, grid = cand.neck, cand.grid
    st, us, ts, valid = make_strip(img, neck, H=H, region=cand.region)
    sg = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY)
    prof, shear = fret_profile(_channel(st, cand.channel), ts, valid)
    pk = find_peaks(prof)
    light = bool(cand.feats.get("light", False))
    geom = FrameGeom(ok=True, neck=neck, grid=grid)
    geom.feats = dict(cand.feats, val=cand.val)
    geom.debug = dict(shear=float(shear), n_peaks=int(len(pk)), n_inl=len(grid.inlier_ms))
    if hand_model is not None:
        hands = list(hands or []) + detect_hands_on_neck(hand_model, img, neck, grid)

    # m increases toward the body (smaller spacing); absolute fret = m + k
    prm = grid.params

    def col(u):
        return int(round(u - us[0]))

    def prof_at(u):
        c = col(u)
        if c < 1 or c >= len(prof) - 1:
            return None
        return float(prof[max(0, c - 2):c + 3].max())

    rows_in = (ts > 0.12) & (ts < 0.88)
    lo_u = min(grid_u(prm, grid.m_lo), grid_u(prm, grid.m_hi))
    hi_u = max(grid_u(prm, grid.m_lo), grid_u(prm, grid.m_hi))
    board_region = rows_in[:, None] & valid & ((us >= lo_u) & (us <= hi_u))[None, :]
    spacing_med = float(np.median(np.abs(np.diff(grid.inlier_us)) / np.maximum(np.diff(grid.inlier_ms), 1)))
    kw = int(np.clip((0.35 if light else 0.2) * spacing_med, 5, 25))  # wider than a fret wire
    skin = hand_mask(st, board_region, kw=kw, ts=ts)
    skin_col = (skin[rows_in] & valid[rows_in]).mean(0)
    valid_col = valid[rows_in].mean(0) > 0.8
    # bright bars (nut, also wide fret wires): share of inner rows much brighter than the board
    Y = cv2.cvtColor(st, cv2.COLOR_BGR2YCrCb)[..., 0].astype(float)
    ymed = float(np.median(Y[board_region])) if board_region.any() else 60.0
    bar_thr = ymed + float(np.clip(0.6 * (255.0 - ymed), 20.0, 50.0))  # nut/bars on light boards too
    bar = ((Y[rows_in] > bar_thr) & ~skin[rows_in]).mean(0)
    bar = np.convolve(bar, np.ones(3) / 3, "same")

    ks = list(range(-grid.m_lo, 23 - grid.m_hi + 1))
    if not ks:
        return FrameGeom(ok=False, reason="grid too long", neck=neck, grid=grid)
    med_peak = float(np.median([prof_at(u) or 0 for u in grid.inlier_us]))

    def bar_at(u, m):
        c = col(u)
        if c < 1 or c >= len(bar) - 1:
            return None
        sp = abs(grid_u(prm, m) - grid_u(prm, m + 1))
        w = int(max(3, 0.12 * sp))
        return float(bar[max(0, c - w):c + w + 1].max())

    def something_at(u, m):
        p, br = prof_at(u), bar_at(u, m)
        if p is None:
            return None
        return p >= 0.35 * med_peak or (br is not None and br > 0.5)

    # nut evidence for nut at relative index m0: a bar/wire there, nothing at m0-1, m0-2
    def nut_score(m0):
        u0 = grid_u(prm, m0)
        if not np.isfinite(u0) or prof_at(u0) is None:
            return 0.0  # nut outside the image: neutral
        c0 = col(u0)
        if not valid_col[min(max(c0, 0), len(valid_col) - 1)]:
            return 0.0
        sc = 0.0
        br = bar_at(u0, m0) or 0.0
        sc += 1.0 if br > 0.55 else (0.0 if something_at(u0, m0) else -1.0)
        for dm in (1, 2):
            ub = grid_u(prm, m0 - dm)
            if not np.isfinite(ub):
                continue
            c = col(ub)
            st_ = something_at(ub, m0 - dm)
            if st_ is None or not (0 <= c < len(valid_col)) or not valid_col[c] or skin_col[c] > 0.3:
                continue
            sc += -1.0 if st_ else 1.0
        return sc

    blobs = _inlay_strength(sg, us, ts, prm, grid, skin, valid, light=light)
    spread = neck.v_bot(us) - neck.v_top(us)
    ratio_obs = []
    for m in grid.inlier_ms[1:]:
        if m - 1 not in grid.inlier_ms:
            continue
        u1, u0 = grid_u(prm, m), grid_u(prm, m - 1)
        c = col((u0 + u1) / 2)
        if 0 <= c < len(spread) and spread[c] > 5:
            ratio_obs.append((int(m), float(abs(u1 - u0) / spread[c])))
    geom.cues = dict(
        ks=ks,
        nut={k: nut_score(-k) for k in ks},
        blobs=blobs,
        ratio=ratio_obs,
    )
    geom.k_post = numbering_posterior(geom.cues)

    # ---- hand evidence in relative m
    fb_lo = min(grid_u(prm, grid.m_lo - 1.5), grid_u(prm, grid.m_hi + 1.5))
    fb_hi = max(grid_u(prm, grid.m_lo - 1.5), grid_u(prm, grid.m_hi + 1.5))
    hand_cols = np.where((skin_col > 0.1) & (us >= fb_lo) & (us <= fb_hi))[0]
    runs = _runs(hand_cols, gap=6)
    ivs = []
    for a, b in runs:
        if b - a < 8:
            continue
        ma, mb = grid_m(prm, us[a]), grid_m(prm, us[b])
        if np.isfinite(ma) and np.isfinite(mb):
            ivs.append((float(min(ma, mb)), float(max(ma, mb)), int(b - a)))
    geom.hand_m = ivs
    tips = []
    for hpts in hands or []:
        pts = np.asarray(hpts, float)
        u, t = neck.to_ut(pts[:, 0], pts[:, 1])
        for j in (8, 12, 16, 20):
            if -0.35 < t[j] < 1.35 and fb_lo <= u[j] <= fb_hi:
                mm = grid_m(prm, u[j])
                if np.isfinite(mm):
                    tips.append(float(mm))
    geom.tips_m = tips
    geom.feats.update(n_hands=len(hands or []), n_tips=len(tips), n_skin_iv=len(ivs),
                      tips_span=float(np.ptp(tips)) if tips else -1.0,
                      skin_frac=float(np.mean(skin_col[(us >= fb_lo) & (us <= fb_hi)])) if np.any((us >= fb_lo) & (us <= fb_hi)) else 0.0)
    kmap = max(geom.k_post, key=geom.k_post.get)
    geom.debug.update(k_map=int(kmap), k_p=float(geom.k_post[kmap]), blobs=blobs)
    return geom


def numbering_posterior(cues, log_rho: float = 0.0, ratio_sigma: float = 0.18,
                        w_nut: float = 1.2, w_inlay: float = 1.5, w_ratio: float = 1.0):
    """Posterior over the numbering offset k (absolute fret = relative m + k).

    ``log_rho``: per-lesson log correction of the spacing/spread ratio (camera foreshortening),
    estimated from confidently numbered frames of the same lesson; 0 = frontal view.
    """
    lps = {}
    for k in cues["ks"]:
        lp = w_nut * cues["nut"][k]
        for m, (strength, seen) in cues["blobs"].items():
            if not seen:
                continue
            exp = INLAY_SPACES.get(m + k, 0.0)
            if exp > 0:
                lp += w_inlay * (strength - 0.3) * exp
            else:
                lp -= w_inlay * max(strength - 0.3, 0)
        if cues["ratio"] and w_ratio > 0:
            n = np.array([m + k for m, _ in cues["ratio"]], float)
            obs = np.array([r for _, r in cues["ratio"]])
            valid = n >= 1
            if valid.any():
                z = (np.log(obs[valid]) - log_rho - np.log(_expected_ratio(n[valid]))) / ratio_sigma
                lp += -0.5 * w_ratio * np.mean(z ** 2) * min(int(valid.sum()), 4)
            if (~valid).any():
                lp -= 5.0
        lps[k] = lp
    kk = np.array(list(lps))
    lv = np.array([lps[k] for k in kk])
    pv = np.exp(lv - lv.max())
    pv /= pv.sum()
    return {int(k): float(p) for k, p in zip(kk, pv)}


def _expected_ratio(n):
    """Fret spacing (wire n-1 to n) divided by outer-string spread near that fret."""
    n = np.asarray(n, float)
    scale = 648.0
    spacing = scale * (G ** (n - 1) - G ** n)
    d = (fret_distance(n - 0.5, 1.0))
    spreadmm = 35.0 + (53.0 - 35.0) * d
    return spacing / spreadmm


def _inlay_strength(sg, us, ts, prm, grid, skin, valid, light=None):
    """For each relative fret space, how strongly a bright blob (inlay) sits in it.

    Strings are removed by subtracting each row's median along the neck; the score is the
    upper percentile of what is left in the middle half of the space.
    """
    out = {}
    g = sg.astype(np.float32)
    rows_in = (ts > 0.05) & (ts < 0.95)
    lo_u = min(grid_u(prm, grid.m_lo), grid_u(prm, grid.m_hi))
    hi_u = max(grid_u(prm, grid.m_lo), grid_u(prm, grid.m_hi))
    cols = (us >= lo_u) & (us <= hi_u)
    if cols.sum() < 20:
        return out
    gi = g[rows_in]
    board = gi[:, cols].copy()
    bmask = (~skin[rows_in][:, cols]) & valid[rows_in][:, cols]
    board[~bmask] = np.nan
    rowmed = np.nanmedian(board, axis=1)
    R = gi - np.nan_to_num(rowmed, nan=0.0)[:, None]
    if light is None:
        light = np.nanmedian(board) > 130
    if light:  # light board: inlays are dark dots
        R = -R
    vals = []
    for m in range(grid.m_lo + 1, grid.m_hi + 1):
        u0, u1 = grid_u(prm, m - 1), grid_u(prm, m)
        a, b = sorted((int(round(u0 - us[0])), int(round(u1 - us[0]))))
        w = b - a
        if w < 6:
            continue
        ca, cb = a + int(0.25 * w), b - int(0.25 * w)
        if ca < 0 or cb > g.shape[1] or cb <= ca:
            continue
        seen = skin[rows_in][:, a:b].mean() < 0.05 and valid[rows_in][:, a:b].mean() > 0.9
        reg = R[:, ca:cb]
        # brightest compact blob: mean of the top 4% pixels
        v = float(np.mean(np.sort(reg.ravel())[-max(3, reg.size // 25):]))
        vals.append((m, v, seen))
    seen_v = np.array([v for _, v, s in vals if s])
    if len(seen_v) < 3:
        return {m: (0.0, False) for m, _, _ in vals}
    lo, hi = np.percentile(seen_v, 25), np.percentile(seen_v, 95)
    span = max(hi - lo, 12.0)
    for m, v, s in vals:
        out[m] = (float(np.clip((v - lo) / span, 0, 1.2)), bool(s))
    return out


def _runs(idx, gap=4):
    if len(idx) == 0:
        return []
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    return runs


# --------------------------------------------------------------------------------------
# Task level
# --------------------------------------------------------------------------------------

def _hand_intervals(g):
    """Skin intervals, minus those far from the fingertips when the hand was found: a fretting
    hand spans about four frets, so skin-coloured blobs elsewhere are not fingers."""
    if len(g.tips_m) < 2:
        return g.hand_m
    lo_t, hi_t = min(g.tips_m) - 1.5, max(g.tips_m) + 1.5
    return [iv for iv in g.hand_m if iv[1] >= lo_t and iv[0] <= hi_t]


def _span(g):
    """Width in frets of the hand evidence (fingertips and skin intervals) of a frame."""
    xs = list(g.tips_m) + [v for lo, hi, _ in _hand_intervals(g) for v in (lo, hi)]
    return float(np.ptp(xs)) if xs else 0.0


def decide(options: dict, geoms: list, **kw) -> dict:
    """Combine per-frame geometry into a choice, a raw probability and confidence features.

    ``confidence`` here is the averaged option probability; :func:`confidence` turns the
    returned ``feats`` into a calibrated confidence that also accounts for the checks.
    """
    letters = sorted(options)
    good = [g for g in geoms if g.ok and (g.hand_m or g.tips_m)]
    if not good:
        reasons = ",".join(g.reason or "no hand" for g in geoms)
        return {"choice": "X", "confidence": 0.0, "why": reasons, "feats": {}}
    acc = {L: 0.0 for L in letters}
    per_frame = []
    for g in good:
        fr = {L: 0.0 for L in letters}
        for k, pk in g.k_post.items():
            if pk < 1e-3:
                continue
            ev = [(max(lo + k, 0.0), min(hi + k, 21.0)) for lo, hi, _ in _hand_intervals(g)
                  if hi + k > 0 and lo + k < 21]
            ev += [(t + k, t + k) for t in g.tips_m if 0 < t + k < 21]
            if not ev:
                continue
            pr = option_probs(options, ev, **kw)
            for L in letters:
                fr[L] += pk * pr[L]
                acc[L] += pk * pr[L] / len(good)
        per_frame.append(max(fr, key=fr.get))
    choice = max(acc, key=acc.get)
    srt = sorted(acc.values(), reverse=True)
    oks = [g for g in geoms if g.ok]
    feats = dict(
        p=float(acc[choice]),
        margin=float(srt[0] - (srt[1] if len(srt) > 1 else 0.0)),
        n_good=len(good),
        agree=float(len(good) == 2 and len(set(per_frame)) == 1),
        k_p=float(min(max(g.k_post.values()) for g in good)),
        val=float(min(g.feats.get("val", 0.0) for g in oks)) if oks else 0.0,
        hand=float(np.mean([hand_score(g.feats) for g in good])),
        tips=float(np.mean([min(g.feats.get("n_tips", 0), 4) for g in good])),
        light=float(any(g.feats.get("light") for g in good)),
        n_options=len(letters),
        # an open string can ring under a hand that frets nearby: the hardest confusion
        open_alt=float(int(options[choice]["fret"]) > 0 and any(int(o["fret"]) == 0 for o in options.values())),
        choice_open=float(int(options[choice]["fret"]) == 0),
        hand_span=float(np.median([_span(g) for g in good])),
    )
    return {"choice": choice, "confidence": round(float(acc[choice]), 3), "probs": acc, "feats": feats}


CONF_FEATURES = ["p", "margin", "agree", "k_p", "val", "hand", "tips", "light", "two_frames",
                 "lesson_support", "on_mode", "lesson_ok", "nut_agree", "lesson_nut_agree",
                 "open_alt", "choice_open", "hand_span"]
# Logistic-regression weights (intercept first) for the calibrated confidence, fitted on the
# 10 development lessons by scripts/video_position_bench.py (--fit-confidence).
CONF_COEF: list | None = [0.4517, 1.5981, 0.8076, 0.3192, 1.4007, 1.3574, 0.667, -0.1154, -0.3465, 1.5429, -2.5388, 0.0, -5.1252, 0.833, 4.0791, -0.7206, -0.8353, -0.0145]
# Recommended keep threshold: >= 0.5 keeps exactly the tasks that pass consistency_gate.
CONF_THRESHOLD: float = 0.5


def conf_vector(f: dict) -> np.ndarray:
    return np.array([float(f.get(k, 0.0)) for k in CONF_FEATURES], float)


def consistency_gate(f: dict) -> bool:
    """Checks that fail when the wrong object or the wrong numbering is used: both frames
    choose the same option, the fret numbering is unambiguous (posterior >= 0.9), both frames
    put the nut where the rest of the lesson puts it (static camera), the hand evidence is
    hand-sized, and a fretted choice beats an open-string alternative clearly."""
    if not (f.get("agree", 0.0) == 1.0 and f.get("k_p", 0.0) >= 0.9 and f.get("nut_agree", 0.0) == 1.0):
        return False
    if f.get("hand_span", 0.0) > 6.0:  # a fretting hand covers ~4 frets: evidence is not a hand
        return False
    # an open string can ring under a hand fretting nearby: a fretted choice over an open
    # alternative must be clearly under a finger
    if f.get("open_alt", 0.0) == 1.0 and f.get("margin", 0.0) < 0.3:
        return False
    return True


def confidence(f: dict, coef=None) -> float:
    """Probability-like confidence that the choice is right: a logistic model on the
    :func:`decide` and lesson features, halved when :func:`consistency_gate` fails (so a
    threshold of 0.5 or more keeps only tasks that pass every consistency check)."""
    coef = CONF_COEF if coef is None else coef
    if not f:
        return 0.0
    if coef is None:
        c = float(f.get("p", 0.0))
    else:
        z = coef[0] + float(np.dot(coef[1:], conf_vector(f)))
        c = float(1.0 / (1.0 + math.exp(-z)))
    return c if consistency_gate(f) else 0.5 * c


def fit_logistic(X, y, l2: float = 1.0, iters: int = 50):
    """Newton-fitted L2 logistic regression on standardised features; returns weights for raw
    features (intercept first)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + R @ w
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + R
        w -= np.linalg.solve(Hm, g)
    raw = np.r_[w[0] - np.sum(w[1:] * mu / sd), w[1:] / sd]
    return [float(v) for v in raw]


def load_hand_model(path: str | Path):
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), num_hands=4,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
        running_mode=vision.RunningMode.IMAGE)
    return vision.HandLandmarker.create_from_options(opts)


def detect_hands(model, img_bgr):
    import mediapipe as mp

    h, w = img_bgr.shape[:2]
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])
    res = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [[(q.x * w, q.y * h) for q in pts] for pts in res.hand_landmarks]


def detect_hands_on_neck(model, img_bgr, neck: Neck, grid: Grid, tile: int = 256):
    """MediaPipe hands on straightened, upscaled square crops along the fretted part of the neck.

    Small hands (wide shots) and hands over light (maple) fretboards are often missed on
    the full frame; on a crop centred on the board, rotated so the neck runs horizontally,
    the palm detector sees them at a usable size. Returns hands as lists of 21 (x, y)
    pixel points in the full image (duplicates across overlapping crops are merged).
    """
    import cv2
    import mediapipe as mp

    prm = grid.params
    u_a, u_b = sorted((float(grid_u(prm, grid.m_lo - 1.5)), float(grid_u(prm, grid.m_hi + 1.5))))
    uc_mid = 0.5 * (u_a + u_b)
    spread = float(neck.v_bot(uc_mid) - neck.v_top(uc_mid))
    if not np.isfinite(spread) or spread < 8:
        return []
    S = float(np.clip(3.2 * spread, 120.0, 900.0))
    n = max(1, int(math.ceil((u_b - u_a) / (0.6 * S))))
    if n > 4:  # at most four crops: grow them instead
        S = min(900.0, (u_b - u_a) / (0.6 * 4))
        n = 4
    centers = np.linspace(u_a + 0.5 * S, u_b - 0.5 * S, n) if u_b - u_a > S else [uc_mid]
    c, s_ = neck.c, neck.s
    out = []
    for uc in centers:
        vc = 0.5 * (neck.v_top(uc) + neck.v_bot(uc)) + 0.35 * spread
        k = S / tile
        ox, oy = uc - S / 2, vc - S / 2
        # dst (px, py) -> src (x, y)
        M = np.float32([[c * k, -s_ * k, ox * c - oy * s_],
                        [s_ * k, c * k, ox * s_ + oy * c]])
        crop = cv2.warpAffine(img_bgr, M, (tile, tile), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgb = np.ascontiguousarray(crop[..., ::-1])
        res = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for pts in res.hand_landmarks:
            P = np.array([[q.x * tile, q.y * tile] for q in pts])
            X = M[0, 0] * P[:, 0] + M[0, 1] * P[:, 1] + M[0, 2]
            Y = M[1, 0] * P[:, 0] + M[1, 1] * P[:, 1] + M[1, 2]
            h = np.stack([X, Y], 1)
            if any(np.median(np.hypot(*(np.asarray(o) - h).T)) < 0.3 * spread for o in out):
                continue
            out.append([(float(x), float(y)) for x, y in h])
    return out


# --------------------------------------------------------------------------------------
# Lesson level: the camera and layout are mostly static within a lesson
# --------------------------------------------------------------------------------------

def neck_signature(neck: Neck, grid: Grid) -> tuple:
    """(x, y, angle, spread, orientation) at the middle of the fitted fret range."""
    um = 0.5 * (float(grid_u(grid.params, grid.m_lo)) + float(grid_u(grid.params, grid.m_hi)))
    x, y = neck.to_xy(um, 0.5)
    # direction of the body along the neck in image terms (+1: toward +x of the neck axis)
    orient = float(np.sign(grid_u(grid.params, grid.m_lo + 1) - grid_u(grid.params, grid.m_lo)))
    return (float(x), float(y), float(neck.angle), float(neck.v_bot(um) - neck.v_top(um)), orient)


def same_neck(a: tuple, b: tuple) -> bool:
    """Whether two signatures are the same neck seen from the same camera: similar angle and
    width, and centres on the same line across the neck (the hand may slide along it)."""
    if abs(a[2] - b[2]) > 5 or not (0.67 < a[3] / max(b[3], 1e-6) < 1.5):
        return False
    th = math.radians(a[2])
    nx, ny = -math.sin(th), math.cos(th)  # normal to the neck
    d = abs((b[0] - a[0]) * nx + (b[1] - a[1]) * ny)
    return d < 0.6 * max(a[3], b[3])


def hand_score(feats: dict) -> float:
    """0..1 evidence that a fretting hand is on the board (fingertips, skin blobs)."""
    t = float(np.clip(feats.get("n_tips", 0) / 3.0, 0, 1))
    sk = 1.0 if feats.get("n_skin_iv", 0) > 0 else 0.0
    return 0.7 * t + 0.3 * sk


def lesson_mode(sigs: list, weights: list):
    """The neck most frames agree on: the signature with the largest weighted support.

    Returns (signature, support share of the total weight) or (None, 0)."""
    if not sigs:
        return None, 0.0
    w = np.asarray(weights, float)
    tot = float(w.sum())
    if tot <= 0:
        return None, 0.0
    sup = np.array([sum(w[j] for j, b in enumerate(sigs) if same_neck(a, b)) for a in sigs])
    i = int(np.argmax(sup))
    return sigs[i], float(sup[i] / tot)


def nut_positions(g: "FrameGeom", mode: tuple) -> dict:
    """For each numbering offset k of a frame, where the nut would be, in pixels along the
    lesson's neck axis (projection onto the mode signature's direction)."""
    th = math.radians(mode[2])
    cx, cy = math.cos(th), math.sin(th)
    out = {}
    for k in g.k_post:
        u = float(grid_u(g.grid.params, -k))
        if not np.isfinite(u):
            continue
        x, y = g.neck.to_xy(u, 0.5)
        out[k] = float((x - mode[0]) * cx + (y - mode[1]) * cy)
    return out


def lesson_numbering(geoms: list, mode: tuple, sigma_rel: float = 0.3, power: float = 1.0,
                     floor: float = 0.05, return_agreement: bool = False):
    """Sharpen each frame's numbering posterior with the other frames of the lesson.

    With a static camera the nut stays at about the same place in the image, so each frame's
    posterior over k is a distribution over the nut's position along the lesson's neck axis.
    The other frames' distributions are pooled (leave-this-frame-out) and multiplied in.
    ``sigma_rel``: tolerance for the guitar moving, as a fraction of the string spread.
    Returns new posteriors (dicts), same order as ``geoms``; frames without geometry get {}.
    With ``return_agreement`` also returns, per frame, whether its own best numbering puts the
    nut within ``sigma`` of the lesson's consensus nut position, and the share of frames that do.
    """
    sig = sigma_rel * mode[3]
    pos = [nut_positions(g, mode) if g.ok and g.k_post else {} for g in geoms]
    contrib = []
    for g, ps in zip(geoms, pos):
        contrib.append([(ps[k], g.k_post[k]) for k in ps if g.k_post[k] > 1e-3])
    allpts = np.array([s for c in contrib for s, _ in c]) if any(contrib) else np.zeros(0)
    allw = np.array([w for c in contrib for _, w in c]) if any(contrib) else np.zeros(0)
    idx = np.cumsum([0] + [len(c) for c in contrib])
    n_frames = max(1, sum(1 for c in contrib if c))
    out = []
    for i, (g, ps) in enumerate(zip(geoms, pos)):
        if not ps:
            out.append(dict(g.k_post) if g.ok else {})
            continue
        mask = np.ones(len(allpts), bool)
        mask[idx[i]:idx[i + 1]] = False
        new = {}
        for k, pk in g.k_post.items():
            if k not in ps:
                new[k] = pk * floor
                continue
            if mask.any():
                d = np.sum(allw[mask] * np.exp(-0.5 * ((allpts[mask] - ps[k]) / sig) ** 2)) / max(1, n_frames - 1)
            else:
                d = 1.0
            new[k] = pk * (floor + d) ** power
        z = sum(new.values()) or 1.0
        out.append({k: v / z for k, v in new.items()})
    if not return_agreement:
        return out
    # consensus nut position: peak of the pooled density over all frames' best numberings
    best_pos = [pos[i][max(g.k_post, key=g.k_post.get)] if pos[i] and max(g.k_post, key=g.k_post.get) in pos[i]
                else None for i, g in enumerate(geoms)]
    pts = np.array([b for b in best_pos if b is not None])
    if len(pts) == 0:
        return out, [0.0] * len(geoms), 0.0
    dens = [np.sum(np.exp(-0.5 * ((pts - x) / sig) ** 2)) for x in pts]
    peak = float(pts[int(np.argmax(dens))])
    agree = [float(b is not None and abs(b - peak) < sig) for b in best_pos]
    share = float(np.mean([abs(x - peak) < sig for x in pts]))
    return out, agree, share
