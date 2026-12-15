"""Bars from beats with a meter-consistency model (replaces "bar = span between Beat This! peak-picked downbeats").

Beats stay Beat This!'s. Bars come from a hidden Markov model over the beat sequence whose state is
(beats per bar M in METERS, position k in 1..M):
  - within a bar the position advances by one each beat;
  - after the last beat of a bar the next bar starts with the same M, or (probability p_meter) with another M:
    one dominant meter per section, changes only on strong evidence;
  - a phase slip (skip or repeat one position, probability p_slip) absorbs single extra/missing beats.
Evidence per beat i for "a bar starts here" (log-odds):
    alpha * logit(downbeat activation at beat i)  +  gamma * (chord change score at beat i - its median)
where the chord change score is the total-variation distance between the chord model's pooled distributions of beat
i-1 and beat i, so the downbeat phase is chosen jointly with where chords change. Parameters are tuned on dev
(GuitarSet player 04) and recorded in the output.
"""
from __future__ import annotations

import math

import numpy as np

METERS = (2, 3, 4, 6)
DEFAULT = {"alpha": 1.0, "gamma": 2.0, "p_meter": 1e-3, "p_slip": 2e-3, "clip": 0.05,
           "meter_prior": {2: 0.1, 3: 0.2, 4: 0.65, 6: 0.05}}


def downbeat_activation(beats, act: np.ndarray, fps: float = 50.0, win: int = 2) -> np.ndarray:
    out = np.zeros(len(beats))
    for i, b in enumerate(beats):
        j = int(round(b * fps))
        lo, hi = max(0, j - win), min(len(act), j + win + 1)
        out[i] = float(act[lo:hi].max()) if hi > lo else 0.0
    return out


def change_scores(pooled_states: np.ndarray | None, n: int) -> np.ndarray:
    """pooled_states (n, S) probability distributions per beat -> (n,) total-variation distance to the previous beat
    (0 = same chord distribution, 1 = disjoint)."""
    if pooled_states is None:
        return np.zeros(n)
    P = np.asarray(pooled_states, float)
    c = np.zeros(n)
    c[1:] = 0.5 * np.abs(P[1:] - P[:-1]).sum(1)
    c[0] = 1.0 if n > 1 else 0
    return c


def decode(dact: np.ndarray, chg: np.ndarray, params: dict | None = None) -> tuple[list[int], list[int]]:
    """-> (bar-start beat indices, meter per bar)."""
    p = {**DEFAULT, **(params or {})}
    n = len(dact)
    if n == 0:
        return [], []
    d = np.clip(dact, p["clip"], 1 - p["clip"])      # the network's activations are over-confident
    L = p["alpha"] * np.log(d / (1 - d))
    if np.any(chg):
        L = L + p["gamma"] * (chg - np.median(chg))
    states = [(M, k) for M in METERS for k in range(M)]
    S = len(states)
    idx = {s: i for i, s in enumerate(states)}
    obs = np.where(np.array([k == 0 for _, k in states])[None, :], L[:, None] / 2, -L[:, None] / 2)
    mp = p["meter_prior"]
    mp = {int(k): v for k, v in mp.items()}
    lpm, lps = math.log(p["p_meter"]), math.log(p["p_slip"])
    lstay = math.log(max(1e-12, 1 - p["p_meter"] - 2 * p["p_slip"]))
    # predecessor lists: for each state, [(from_state, logp)]
    preds = [[] for _ in range(S)]
    for (M, k), i in idx.items():
        nxt = (M, (k + 1) % M)
        if k == M - 1:
            preds[idx[nxt]].append((i, math.log(1 - p["p_meter"] - 2 * p["p_slip"] + 1e-12)))
            others = [m for m in METERS if m != M]
            for m in others:
                preds[idx[(m, 0)]].append((i, lpm - math.log(len(others)) + math.log(mp.get(m, 0.01))))
        else:
            preds[idx[nxt]].append((i, lstay))
        preds[idx[(M, (k + 2) % M)]].append((i, lps))
        preds[i].append((i, lps))
    delta = np.array([math.log(mp.get(M, 0.01) / M) for M, _ in states]) + obs[0]
    back = np.zeros((n, S), np.int32)
    pf = [np.array([a for a, _ in pr]) for pr in preds]
    pl = [np.array([b for _, b in pr]) for pr in preds]
    for t in range(1, n):
        nd = np.empty(S)
        for j in range(S):
            v = delta[pf[j]] + pl[j]
            a = int(np.argmax(v))
            nd[j] = v[a]
            back[t, j] = pf[j][a]
        delta = nd + obs[t]
    path = np.zeros(n, np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    starts, meters = [], []
    for t in range(n):
        M, k = states[path[t]]
        if k == 0:
            starts.append(t)
            meters.append(M)
    return starts, meters


def bars_from_starts(beats: list[float], starts: list[int], meters: list[int]) -> list[dict]:
    out = []
    if not beats:
        return out
    if not starts or starts[0] != 0:       # pickup beats before the first bar start become a short bar
        starts = [0] + list(starts)
        meters = [None] + list(meters)
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    for j, a in enumerate(starts):
        b = starts[j + 1] if j + 1 < len(starts) else None
        t_end = beats[b] if b is not None else beats[-1] + period
        out.append({"t": round(beats[a], 4), "t_end": round(t_end, 4), "beats": (b if b is not None else len(beats)) - a,
                    "beat_index": a, "meter": meters[j]})
    return out


def sections_meter(bars: list[dict]) -> dict:
    ms = [b["meter"] for b in bars if b.get("meter")]
    if not ms:
        return {}
    vals, cnt = np.unique(ms, return_counts=True)
    return {"dominant": int(vals[np.argmax(cnt)]), "changes": int(sum(1 for a, b in zip(ms, ms[1:]) if a != b))}
