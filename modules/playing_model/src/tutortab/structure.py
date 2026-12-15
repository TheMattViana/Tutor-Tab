"""Song structure from beat-synced chroma, and "teach once, label every repeat" propagation.

1. structure(): segment a recording into sections and group repeats (A, B, A, C, ...).
   - stack chroma with a short time-delay embedding, build a cosine self-similarity matrix
   - novelty from a checkerboard kernel along the diagonal -> boundaries
   - segments compared by their best diagonal alignment -> repeats share a letter
2. find_occurrences(): locate a taught passage (tutorial chroma) everywhere it occurs in the
   original via subsequence DTW, over all 12 transpositions (capo / tuning / key changes).
3. propagate(): copy fingering events from the tutorial span onto every occurrence through the
   warping path. Copied events still go through the pitch check before they count.

Inputs are data/chroma/<id>.npz (beat_times, chroma[12, beats]); numpy + scipy only.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=0, keepdims=True)
    return x / np.maximum(n, 1e-9)


def embed(chroma: np.ndarray, k: int = 4) -> np.ndarray:
    """Stack k consecutive beats (time-delay embedding) so similarity reflects short patterns."""
    c = _norm(chroma.astype(np.float32))
    pads = [np.pad(c, ((0, 0), (i, 0)), mode="edge")[:, : c.shape[1]] for i in range(k)]
    return _norm(np.vstack(pads))


def self_similarity(chroma: np.ndarray, k: int = 4) -> np.ndarray:
    e = embed(chroma, k)
    return e.T @ e


def novelty(S: np.ndarray, w: int = 8) -> np.ndarray:
    """Checkerboard-kernel novelty along the diagonal (Foote 2000)."""
    n = S.shape[0]
    g = np.outer(np.hanning(2 * w), np.hanning(2 * w))
    ker = g * np.block([[np.ones((w, w)), -np.ones((w, w))], [-np.ones((w, w)), np.ones((w, w))]])
    Sp = np.pad(S, w, mode="edge")
    nov = np.array([np.sum(Sp[i:i + 2 * w, i:i + 2 * w] * ker) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() or 1)


def _segment_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best mean cosine along any diagonal (allows slightly different lengths)."""
    sim = _norm(a).T @ _norm(b)
    best = 0.0
    for off in range(-(sim.shape[0] - 1), sim.shape[1]):
        d = np.diagonal(sim, offset=off)
        if len(d) >= 0.75 * min(sim.shape):
            best = max(best, float(d.mean()))
    return best


@dataclass
class Section:
    start_beat: int
    end_beat: int
    label: str


def structure(chroma: np.ndarray, phrase: int = 16, bar: int = 4, same_threshold: float = 0.85) -> list[Section]:
    """Phrase-level structure: bar-aligned phrases of `phrase` beats, grouped by sound, runs merged.

    Pop/rock/blues sections are built from 4- or 8-bar phrases, so labelling phrases is robust even
    when sections share chords (where novelty-based boundaries fail). The phrase grid offset (pickups,
    intros) is chosen to make repeated phrases line up best.
    """
    n = chroma.shape[1]
    e = embed(chroma, k=bar)
    best = None
    for off in range(0, phrase, bar):
        cuts = [0] + list(range(off if off else phrase, n, phrase)) + [n]
        segs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= bar]
        full = [(a, b) for a, b in segs if b - a == phrase]
        if len(full) < 2:
            continue
        # how well does each phrase find a twin elsewhere? (repetition strength of this grid)
        score = np.mean([max(_segment_similarity(e[:, a:b], e[:, c:d]) for c, d in full if (c, d) != (a, b))
                         for a, b in full])
        if best is None or score > best[0]:
            best = (score, segs)
    segs = best[1] if best else [(0, n)]
    labels, protos = [], []
    for a, b in segs:
        match = next((li for li, (pa, pb) in enumerate(protos)
                      if _segment_similarity(e[:, a:b], e[:, pa:pb]) >= same_threshold), None)
        if match is None:
            protos.append((a, b))
            match = len(protos) - 1
        labels.append(chr(ord("A") + match) if match < 26 else f"S{match}")
    out: list[Section] = []
    for (a, b), lab in zip(segs, labels):
        if out and out[-1].label == lab and out[-1].end_beat == a:
            out[-1].end_beat = b
        else:
            out.append(Section(a, b, lab))
    return out


def subsequence_dtw(query: np.ndarray, ref: np.ndarray):
    """Subsequence DTW with steps (1,1), (1,2), (2,1): local tempo 0.5x-2x, no stalls, row-vectorized.

    Returns (normalized end cost per ref beat, accumulated D, step-choice table, local cost C).
    """
    C = 1.0 - _norm(query).T @ _norm(ref)          # (q, r)
    q, r = C.shape
    D = np.full((q, r), np.inf)
    B = np.zeros((q, r), dtype=np.int8)             # 0: (1,1)  1: (1,2)  2: (2,1)
    D[0] = C[0]                                     # a match may start anywhere in the reference
    for i in range(1, q):
        diag = np.full(r, np.inf)
        diag[1:] = D[i - 1, :-1]
        skip = np.full(r, np.inf)
        skip[2:] = D[i - 1, :-2]
        stretch = np.full(r, np.inf)
        if i >= 2:
            stretch[1:] = D[i - 2, :-1] + C[i - 1, 1:]
        opts = np.vstack([diag, skip, stretch])
        B[i] = np.argmin(opts, axis=0)
        D[i] = C[i] + opts.min(axis=0)
    return D[-1] / q, D, B, C


def _backtrack(B: np.ndarray, end: int) -> list[tuple[int, int]]:
    i, j = B.shape[0] - 1, end
    path = [(i, j)]
    while i > 0:
        step = B[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i, j = i - 1, j - 2
        else:
            path.append((i - 1, j))
            i, j = i - 2, j - 1
        path.append((i, j))
    return path[::-1]


@dataclass
class Occurrence:
    start_beat: int
    end_beat: int
    cost: float
    transpose: int                 # semitones to add to tutorial pitches to match the original
    path: list[tuple[int, int]]    # (query beat, ref beat)


def find_occurrences(query: np.ndarray, ref: np.ndarray, max_cost: float = 0.25,
                     try_transpositions: bool = True, tempo_range: tuple[float, float] = (0.7, 1.5),
                     slack: float = 0.08) -> list[Occurrence]:
    """Occurrences must span tempo_range x the query length and cost within `slack` of the best."""
    best_t, best = 0, None
    for t in (range(12) if try_transpositions else [0]):
        cost, _, B, _ = subsequence_dtw(np.roll(query, t, axis=0), ref)
        if best is None or cost.min() < best[0].min():
            best_t, best = t, (cost, B)
    cost, B = best
    q = query.shape[1]
    # pad so a match ending on the very last beat (or the first) can still be a peak
    padded = np.concatenate([[np.inf], cost, [np.inf]])
    ends, _ = find_peaks(-padded, distance=max(2, q // 2))
    ends = ends - 1
    occ = []
    floor = cost.min()
    for end in sorted(ends, key=lambda j: cost[j]):
        if cost[end] > min(max_cost, floor + slack):
            continue
        path = _backtrack(B, int(end))
        start = path[0][1]
        span = end - start + 1
        if not (tempo_range[0] * q <= span <= tempo_range[1] * q):
            continue
        if any(not (end < o.start_beat or start > o.end_beat) for o in occ):
            continue
        occ.append(Occurrence(int(start), int(end), float(cost[end]), best_t, path))
    return sorted(occ, key=lambda o: o.start_beat)


def map_time(t: float, q_times: np.ndarray, r_times: np.ndarray, path: list[tuple[int, int]]) -> float:
    """Map a tutorial time inside the query span to the original via the warping path."""
    qb = np.array([q_times[min(i, len(q_times) - 1)] for i, _ in path])
    rb = np.array([r_times[min(j, len(r_times) - 1)] for _, j in path])
    order = np.argsort(qb, kind="stable")
    return float(np.interp(t, qb[order], rb[order]))


def propagate(events: list[dict], q_times: np.ndarray, r_times: np.ndarray, occs: list[Occurrence],
              original_id: str) -> list[dict]:
    """Copy events (with played_time inside the query span) onto each occurrence in the original."""
    out = []
    for k, o in enumerate(occs):
        for e in events:
            t = e.get("played_time")
            if t is None:
                continue
            ne = dict(e)
            ne["video_id"] = original_id
            ne["event_id"] = f"{original_id}-p{k}-{e['event_id']}"
            ne["played_time"] = round(map_time(t, q_times, r_times, o.path), 3)
            ne["source"] = f"propagated:{e['event_id']}"
            ne["verified"] = None  # must pass the pitch check again in the original
            if o.transpose:
                # find_occurrences rolls the tutorial chroma UP by `transpose` to match the original
                ne["candidates"] = [{**c, "midi": c["midi"] + o.transpose} for c in e.get("candidates", [])]
                if ne.get("grounded") and ne["grounded"].get("midi") is not None:
                    ne["grounded"] = {**ne["grounded"], "midi": ne["grounded"]["midi"] + o.transpose}
            out.append(ne)
    return out
