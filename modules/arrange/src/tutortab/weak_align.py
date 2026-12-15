"""Weak chord labels for full-band recordings, from the chord sequence a lesson teaches (lesson -> original).

A GZ2H lesson gives chord spans in sounding pitch (tutortab.chord_data.lesson_labels). Lessons teach a song section by
section and often out of order, so the lesson's chords are cut into *phrases* (a run of chords without a long pause,
inside one lesson segment). The phrases are then aligned to the original recording's beat-synchronous chroma by a
Viterbi over a phrase graph:

    background  <->  any position of phrase p: 0 -> 1 -> ... -> L_p-1  (self-loops: a chord lasts any number of beats)
    the end of any phrase -> the start of any phrase (repeats, skips, out of order); any position -> background

Emission: log P(chord | beat) under a softmax (temperature 1/beta) of the chroma-template cosines over the lesson's
chord vocabulary in all 12 keys, relative to a uniform guess; background emission: log kappa. A phrase only claims
beats where its chord is kappa times likelier than a uniform pick from that (key-independent) vocabulary. A global transposition (0..11 semitones: another key, a capo, a down-tuned recording) is chosen by
the best path score.

Confidence per aligned occurrence: its beat-weighted chroma fit against a null of the same beat runs with the chord
labels shuffled (R permutations). Only occurrences that beat >= conf of the shuffles, span >= min_beats and contain
>= 2 different chords become labels. Nothing here is per-song or hand-set.
"""
from __future__ import annotations

import numpy as np

from . import chord_data as cd
from . import chord_vocab as cv

DEFAULTS = {"beta": 20.0, "log_kappa": 1.0, "stay": 0.8, "p_enter": 0.05, "p_exit": 0.02, "gap_s": 4.0,
            "conf": 0.95, "R": 100, "min_beats": 4}


def beat_chroma(C: np.ndarray, beats, duration: float) -> np.ndarray:
    """(n_beats, 12) mean treble chroma over [beat_i, beat_i+1), L2 normalized."""
    ch = cd.chroma(C)
    T = len(ch)
    edges = list(beats) + [duration]
    out = np.zeros((len(beats), 12), np.float32)
    for i in range(len(beats)):
        a, b = int(edges[i] * cd.FPS), max(int(edges[i] * cd.FPS) + 1, int(edges[i + 1] * cd.FPS))
        a, b = min(a, T - 1), min(b, T)
        m = ch[a:max(b, a + 1)].mean(0)
        out[i] = m / (np.linalg.norm(m) + 1e-9)
    return out


def phrases(spans: list[dict], gap_s: float = DEFAULTS["gap_s"]) -> list[dict]:
    """Lesson chord spans (dicts with t, t_end, chord, mode) -> phrases: consecutive chords (repeats merged) with no
    pause longer than gap_s and the same lesson mode. Phrases with fewer than 2 different chords are dropped."""
    sp = sorted([s for s in spans if s["chord"] and s["chord"][0] is not None], key=lambda s: s["t"])
    out, cur, last = [], [], None
    for s in sp:
        ch = tuple(s["chord"])
        if last is not None and (s["t"] - last["t_end"] > gap_s or s.get("mode") != last.get("mode")):
            out.append(cur)
            cur = []
        if not cur or cur[-1]["chord"] != ch:
            cur.append({"chord": ch, "t": s["t"], "mode": s.get("mode")})
        last = s
    if cur:
        out.append(cur)
    res = []
    for ph in out:
        if len({c["chord"] for c in ph}) >= 2:
            res.append({"chords": [c["chord"] for c in ph], "t": ph[0]["t"], "mode": ph[0]["mode"]})
    return res


def _viterbi(E: np.ndarray, bg: np.ndarray, lens: list[int], p: dict):
    """E: (n_beats, S) chord-state emissions (phrase positions concatenated), bg: (n_beats,) background emission.
    Local alignment: a phrase may be entered from background at any position and left to background from any
    position (a recording plays part of a taught phrase); a phrase end may also jump to any phrase start (repeats,
    skips, out of order). Returns (score, path) with path[t] = -1 for background or the state index."""
    n, S = E.shape
    m = len(lens)
    starts = np.cumsum([0] + lens[:-1])
    ends = starts + np.array(lens) - 1
    ls = np.log(p["stay"])
    la = np.log(1 - p["stay"] - p["p_exit"])
    l_enter = np.log(p["p_enter"] / S)
    l_bgstay = np.log(1 - p["p_enter"])
    l_exit = np.log(p["p_exit"])
    l_end_next = la + np.log(1.0 / m)
    is_start = np.zeros(S, bool)
    is_start[starts] = True
    is_end = np.zeros(S, bool)
    is_end[ends] = True
    prev_idx = np.arange(S) - 1
    d = l_enter + E[0]
    dbg = bg[0]
    bp = np.zeros((n, S), np.int32)     # -2 self, -1 from background, >= 0 from that state
    bpb = np.zeros(n, np.int32)         # background: -1 from background, >= 0 from that state
    for t in range(1, n):
        best_end = int(ends[np.argmax(d[ends])])
        v_end = d[best_end]
        best_any = int(np.argmax(d))
        nd = d + ls
        nb = np.full(S, -2, np.int32)
        adv = np.full(S, -np.inf)
        adv[1:] = d[:-1] + la
        adv[is_start] = -np.inf
        m1 = adv > nd
        nd[m1] = adv[m1]
        nb[m1] = prev_idx[m1]
        from_bg = dbg + l_enter
        m2 = from_bg > nd
        nd[m2] = from_bg
        nb[m2] = -1
        from_end = v_end + l_end_next
        m3 = is_start & (from_end > nd)
        nd[m3] = from_end
        nb[m3] = best_end
        b_stay, b_exit = dbg + l_bgstay, d[best_any] + l_exit
        if b_stay >= b_exit:
            ndbg, bpb[t] = b_stay, -1
        else:
            ndbg, bpb[t] = b_exit, best_any
        d = nd + E[t]
        dbg = ndbg + bg[t]
        bp[t] = nb
    path = np.full(n, -1, np.int32)
    cur = -1 if dbg >= d.max() else int(np.argmax(d))
    score = max(dbg, d.max())
    for t in range(n - 1, -1, -1):
        path[t] = cur
        if t == 0:
            break
        if cur == -1:
            cur = int(bpb[t])
        else:
            b = int(bp[t, cur])
            cur = cur if b == -2 else b
    return float(score), path


def align(B: np.ndarray, phs: list[dict], params: dict | None = None) -> dict:
    """Align phrases to beat chroma B over 12 transpositions. Returns the best transposition, its path and per-shift
    scores (path score minus the all-background score, per beat)."""
    p = {**DEFAULTS, **(params or {})}
    vocab = sorted({c for ph in phs for c in ph["chords"]}, key=str)
    # background: the best chord of the lesson's vocabulary in ANY of the 12 keys (the same for every shift)
    G = np.stack([cd.template(cv.transpose(c, r)) for c in vocab for r in range(12)])
    SG = p["beta"] * (B @ G.T)
    lse = np.log(np.exp(SG - SG.max(1, keepdims=True)).sum(1)) + SG.max(1)
    # emission = log P(chord | beat) under a softmax over that vocabulary, relative to uniform; background = log kappa
    norm = lse - np.log(G.shape[0])
    bg = np.full(len(B), p["log_kappa"])
    out = {"shift_scores": {}}
    best = None
    for k in range(12):
        states = [cv.transpose(c, k) for ph in phs for c in ph["chords"]]
        T = np.stack([cd.template(c) for c in states])           # (S, 12)
        E = p["beta"] * (B @ T.T) - norm[:, None]
        sc, path = _viterbi(E, bg, [len(ph["chords"]) for ph in phs], p)
        rel = (sc - bg.sum()) / max(1, len(B))
        out["shift_scores"][k] = round(rel, 4)
        if best is None or rel > best[0]:
            best = (rel, k, path, states)
    order = sorted(out["shift_scores"].values(), reverse=True)
    out.update({"shift": best[1], "path": best[2], "states": best[3], "score": best[0],
                "shift_margin": round(order[0] - order[1], 4) if len(order) > 1 else None})
    return out


def occurrences(path: np.ndarray, phs: list[dict], states: list) -> list[dict]:
    """Maximal stretches of the path inside one phrase pass (positions non-decreasing, entered at or after position
    0), as runs of beats with one chord each."""
    owner, pos = [], []
    for pi, ph in enumerate(phs):
        for j in range(len(ph["chords"])):
            owner.append(pi)
            pos.append(j)
    occ, cur = [], None
    for t, s in enumerate(path):
        if s < 0:
            if cur:
                occ.append(cur)
            cur = None
            continue
        if cur is None or owner[s] != cur["phrase"] or pos[s] < cur["last_pos"]:
            if cur:
                occ.append(cur)
            cur = {"phrase": owner[s], "runs": [], "last_pos": pos[s]}
        if cur["runs"] and cur["runs"][-1][2] == s:
            cur["runs"][-1][1] = t + 1
        else:
            cur["runs"].append([t, t + 1, s])
        cur["last_pos"] = pos[s]
    if cur:
        occ.append(cur)
    for o in occ:
        o["runs"] = [(a, b, states[s]) for a, b, s in o["runs"]]
        o.pop("last_pos", None)
    return occ


def occurrence_confidence(B: np.ndarray, occ: dict, rng, R: int = DEFAULTS["R"]) -> dict:
    runs = occ["runs"]
    w = np.array([b - a for a, b, _ in runs], float)
    T = np.stack([cd.template(c) for _, _, c in runs])
    M = np.stack([B[a:b].mean(0) for a, b, _ in runs])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    fit = float((w * (M * T).sum(1)).sum() / w.sum())
    distinct = len({c for _, _, c in runs})
    if distinct < 2:
        return {"fit": round(fit, 4), "conf": 0.0, "beats": int(w.sum()), "distinct": distinct}
    null = []
    for _ in range(R):
        perm = rng.permutation(len(runs))
        null.append(float((w * (M * T[perm]).sum(1)).sum() / w.sum()))
    null = np.array(null)
    return {"fit": round(fit, 4), "conf": round(float((fit > null).mean()), 4), "null_mean": round(float(null.mean()), 4),
            "beats": int(w.sum()), "distinct": distinct}


def weak_labels(C: np.ndarray, beats, duration: float, lesson_spans: list[dict] | None, params: dict | None = None,
                seed: int = 0, phs: list[dict] | None = None) -> dict:
    """The whole lesson -> original step. Returns kept spans [(t0, t1, chord)], every occurrence with its
    confidence, the transposition and coverage."""
    p = {**DEFAULTS, **(params or {})}
    phs = phs if phs is not None else phrases(lesson_spans, p["gap_s"])
    if not phs or len(beats) < 8:
        return {"spans": [], "occurrences": [], "phrases": len(phs), "coverage": 0.0, "shift": None}
    B = beat_chroma(C, beats, duration)
    al = align(B, phs, p)
    occ = occurrences(al["path"], phs, al["states"])
    rng = np.random.default_rng(seed)
    edges = list(beats) + [duration]
    kept, rows = [], []
    for o in occ:
        c = occurrence_confidence(B, o, rng, p["R"])
        ok = c["conf"] >= p["conf"] and c["beats"] >= p["min_beats"] and c["distinct"] >= 2
        rows.append({"phrase": o["phrase"], "beat0": o["runs"][0][0], "beat1": o["runs"][-1][1], **c, "kept": ok})
        if ok:
            for a, b, ch in o["runs"]:
                kept.append((float(edges[a]), float(edges[b]), ch))
    lab_beats = sum(r["beats"] for r in rows if r["kept"])
    return {"spans": kept, "occurrences": rows, "phrases": len(phs), "shift": al["shift"],
            "shift_margin": al["shift_margin"], "shift_scores": al["shift_scores"], "n_beats": len(beats),
            "coverage": round(lab_beats / max(1, len(beats)), 4), "params": p}


def label_check(C: np.ndarray, spans: list, vocab: list, n: int = 20, seed: int = 0) -> dict:
    """Listening-free estimate of label accuracy: for up to n random kept spans, is the aligned chord the best-fitting
    template (span-mean chroma) among the song's chord vocabulary (in the aligned key)? Also the share where it is
    in the top 2."""
    if not spans:
        return {"n": 0}
    ch = cd.chroma(C)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(spans), size=min(n, len(spans)), replace=False)
    V = np.stack([cd.template(c) for c in vocab])
    top1 = top2 = 0
    for i in idx:
        a, b, c = spans[i]
        m = ch[int(a * cd.FPS):max(int(a * cd.FPS) + 1, int(b * cd.FPS))].mean(0)
        sc = V @ (m / (np.linalg.norm(m) + 1e-9))
        order = [vocab[j] for j in np.argsort(-sc)]
        top1 += order[0] == c
        top2 += c in order[:2]
    return {"n": int(len(idx)), "top1": round(top1 / len(idx), 4), "top2": round(top2 / len(idx), 4)}
