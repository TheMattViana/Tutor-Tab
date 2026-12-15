"""Third check (round 5): is a third sounding in a chord span? Renames a decoded maj/min span to a power chord (5)
when the check says no third. Features: span-mean chroma rotated to the span's root, in three registers (treble
from E1 up, guitar register C3-B4, bass C1-B2), plus the third's share of root + third + fifth, and the detected notes in the span (pitch classes rotated to the root): out of fold on train, CQT alone barely beats
"always a triad" (accuracy .857 vs .854), CQT + notes reaches .898. Gradient-boosted trees fitted by
scripts/power_check.py (train side only): models/chords/power_check.json (threshold) + .pkl (classifier)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import chord_data as cd

FEATURES = ["treble_rot12", "guitar_rot12", "bass_rot12", "third_share_treble", "third_share_guitar",
            "notes_rot12 (duration-weighted pitch classes of the detected notes overlapping the span)", "log1p(n_notes)"]


def _fold(L, lo, hi):
    ch = np.zeros(12, np.float64)
    for b in range(lo, hi, 2):
        ch[(b // 2) % 12] += L[b]
    return ch / (np.linalg.norm(ch) + 1e-6)


def note_features(notes, t0: float, t1: float, root: int):
    """notes: array (n, 3) of start, end, MIDI pitch. -> 13 values (rotated pitch-class durations, log count)."""
    v = np.zeros(12)
    k = 0
    if notes is not None and len(notes):
        m = (notes[:, 0] < t1) & (notes[:, 1] > t0)
        for s, e, p in notes[m]:
            v[(int(p) - int(root)) % 12] += min(e, t1) - max(s, t0)
        k = int(m.sum())
    return np.concatenate([v / (v.sum() + 1e-6), [np.log1p(k)]])


def notes_array(notes: list[dict]) -> np.ndarray:
    """Pipeline notes [{t, dur, pitch}] -> (n, 3)."""
    return np.array([(n["t"], n["t"] + (n.get("dur") or 0.1), n["pitch"]) for n in notes], float).reshape(-1, 3)


def span_features(C: np.ndarray, t0: float, t1: float, root: int, notes=None):
    """C: (T, 168) CQT magnitude (chord_data.features); notes (n, 3) or None. -> feature vector or None."""
    a, b = int(t0 * cd.FPS), int(np.ceil(t1 * cd.FPS))
    seg = C[max(0, a):min(len(C), b)]
    if len(seg) == 0 or root is None:
        return None
    if not hasattr(span_features, "_p99") or span_features._C is not C:
        span_features._C, span_features._p99 = C, float(np.percentile(C, 99)) + 1e-9
    L = np.log1p(seg / span_features._p99).mean(0)
    tre, gui, bas = _fold(L, 16, cd.NBINS), _fold(L, 48, 96), _fold(L, 0, 48)
    rot = lambda v: np.roll(v, -int(root))  # noqa: E731
    tre, gui, bas = rot(tre), rot(gui), rot(bas)
    share = lambda v: max(v[3], v[4]) / (v[0] + max(v[3], v[4]) + v[7] + 1e-6)  # noqa: E731
    return np.concatenate([tre, gui, bas, [share(tre), share(gui)], note_features(notes, t0, t1, root)])


def load(path) -> dict | None:
    """models/chords/power_check.json (metadata, threshold) + power_check.pkl (the fitted classifier)."""
    import pickle
    p = Path(path)
    if not p.exists() or not p.with_suffix(".pkl").exists():
        return None
    meta = json.loads(p.read_text())
    meta["model"] = pickle.loads(p.with_suffix(".pkl").read_bytes())
    return meta


def p_power(check: dict, f: np.ndarray) -> float:
    return float(check["model"].predict_proba(np.asarray(f, float)[None])[0, 1])


def apply(segs: list, C: np.ndarray, check: dict, thr: float | None = None, notes=None) -> list:
    """segs [(t0, t1, (root, quality, bass))]: maj / min spans the check calls power chords become (root, '5', bass)."""
    thr = check["thr"] if thr is None else thr
    out = []
    for t0, t1, ch in segs:
        ch = tuple(ch) if ch is not None else (None, None, None)
        if ch[0] is not None and ch[1] in ("maj", "min"):
            f = span_features(C, t0, t1, ch[0], notes)
            if f is not None and p_power(check, f) >= thr:
                ch = (ch[0], "5", ch[2] if len(ch) > 2 else None)
        out.append((t0, t1, ch))
    return out
