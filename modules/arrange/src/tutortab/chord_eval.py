"""Chord accuracy with mir_eval's comparison functions (root, majmin, sevenths), duration weighted.

Reference spans may leave gaps (GuitarZero2Hero lessons label only the time a chord name is highlighted): only time
inside reference spans is scored. Both sides are sampled on a 20 Hz grid, so every sample weighs 50 ms; mir_eval
returns -1 for a reference chord outside a metric's vocabulary, and those samples are left out of that metric (the
seconds counted are reported per metric). Bootstrap intervals resample whole files.
"""
from __future__ import annotations

import numpy as np

from . import chord_vocab as cv

GRID = 0.05
METRICS = ("root", "majmin", "sevenths")


def _labels_at(segs, times):
    """segs [(t0, t1, harte)] sorted -> label at each time ('N' outside)."""
    out = np.array(["N"] * len(times), dtype=object)
    for t0, t1, lab in segs:
        m = (times >= t0) & (times < t1)
        out[m] = lab
    return out


def score_file(ref, est) -> dict:
    """ref, est: [(t0, t1, chord tuple or harte str)]. Returns per metric {"s": scored seconds, "hit": seconds right}."""
    import mir_eval
    to_h = lambda c: c if isinstance(c, str) else cv.to_harte(c)  # noqa: E731
    ref = [(a, b, to_h(c)) for a, b, c in ref if b > a]
    est = sorted([(a, b, to_h(c)) for a, b, c in est if b > a])
    if not ref:
        return {m: {"s": 0.0, "hit": 0.0} for m in METRICS}
    times = []
    rl = []
    for a, b, lab in ref:
        tt = np.arange(a + GRID / 2, b, GRID)
        times.append(tt)
        rl += [lab] * len(tt)
    times = np.concatenate(times) if times else np.zeros(0)
    el = list(_labels_at(est, times))
    out = {}
    for m in METRICS:
        f = getattr(mir_eval.chord, m)
        sc = np.asarray(f(rl, el), float)
        ok = sc >= 0
        out[m] = {"s": float(ok.sum() * GRID), "hit": float(sc[ok].sum() * GRID)}
    return out


def aggregate(per_file: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """per_file {id: score_file result} -> {metric: {acc, seconds, files, ci95}} (file-level bootstrap)."""
    ids = sorted(per_file)
    rng = np.random.default_rng(seed)
    res = {}
    for m in METRICS:
        s = np.array([per_file[i][m]["s"] for i in ids])
        h = np.array([per_file[i][m]["hit"] for i in ids])
        tot = s.sum()
        acc = float(h.sum() / tot) if tot else None
        ci = None
        if tot and len(ids) > 1:
            bs = []
            for _ in range(n_boot):
                j = rng.integers(0, len(ids), len(ids))
                if s[j].sum() > 0:
                    bs.append(h[j].sum() / s[j].sum())
            ci = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        res[m] = {"acc": None if acc is None else round(acc, 4), "seconds": round(float(tot), 1), "files": int((s > 0).sum()),
                  "ci95": ci}
    return res


def collapse(segs, min_s: float = 0.0):
    """Chord sequence without repeats (and without spans shorter than min_s and N)."""
    out = []
    for a, b, c in segs:
        if b - a < min_s:
            continue
        h = c if isinstance(c, str) else cv.to_harte(c)
        if h == "N":
            continue
        if not out or out[-1] != h:
            out.append(h)
    return out


def sequence_agreement(ref_seq: list[str], est_seq: list[str], metric: str = "root") -> dict:
    """Weak-reference check for a recording vs a lesson's chord sequence (same progression, different timing):
    Needleman-Wunsch alignment (match = mir_eval metric 1, mismatch 0, gap -0.5) of the two collapsed sequences;
    agreement = matches / len(ref_seq)."""
    import mir_eval
    f = getattr(mir_eval.chord, metric)
    n, m = len(ref_seq), len(est_seq)
    if n == 0:
        return {"matches": 0, "ref_len": 0, "est_len": m, "agreement": None}
    sim = np.zeros((n, m))
    for i, r in enumerate(ref_seq):
        if m:
            sc = np.asarray(f([r] * m, est_seq), float)
            sim[i] = np.where(sc > 0, sc, 0.0)
    G = -0.5
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1) * G
    D[0, :] = np.arange(m + 1) * G
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = max(D[i - 1, j - 1] + sim[i - 1, j - 1], D[i - 1, j] + G, D[i, j - 1] + G)
    i, j, hits = n, m, 0.0
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + sim[i - 1, j - 1]:
            hits += sim[i - 1, j - 1]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + G:
            i -= 1
        else:
            j -= 1
    return {"matches": round(hits, 2), "ref_len": n, "est_len": m, "agreement": round(hits / n, 4)}
