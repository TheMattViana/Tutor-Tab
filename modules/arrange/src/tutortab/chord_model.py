"""Chord recognition: a small CRNN over CQT frames with structured outputs (root, quality, bass), decoded with a
learned transition model, plus the chroma-template + HMM baseline. Shared by training, evaluation and the pipeline.

Network (ChordNet): log-CQT (168 bins, 10 fps, normalized per window) -> 3 conv blocks (freq pooling 2, 2, 3) ->
linear 256 -> 2-layer BiGRU(128) -> three heads: root (12 + N), quality (QUALITIES), bass (12 + "same as root").
P(chord) = P(root) * P(quality) for a chord, P(N) = P(root = N).

Decoding (decode_frames / decode_beats): Viterbi over 12 x len(QUALITIES) + 1 chord states. Frame level: a single
self-transition probability. Beat level (the pipeline): observations are frame log-probs averaged per beat and the
change probability depends on whether the beat starts a bar (p_change_bar vs p_change_beat, learned from GuitarSet
train beat-level labels); targets of a change follow a learned quality prior.
"""
from __future__ import annotations

import math

import numpy as np

from . import chord_vocab as cv
from . import chord_data as cd

NQ = len(cv.QUALITIES)
NSTATE = 12 * NQ + 1          # state 0 = N, then root * NQ + q + 1
WIN = 200


def state_of(ch) -> int:
    if ch is None or ch[0] is None:
        return 0
    return ch[0] * NQ + cv.Q_INDEX[ch[1]] + 1


def chord_of(s: int):
    if s == 0:
        return (None, None, None)
    s -= 1
    return (s // NQ, cv.QUALITIES[s % NQ], None)


TREBLE_BIN = 48          # CQT bin of C3 (bins start at C1, 2 per semitone): below it is the bass register


def prep(C: np.ndarray, version: int = 1) -> np.ndarray:
    """v1: log1p(1000 C), z-scored per window (depends on the recording's level: loud masters saturate it).
    v2: log(C / p99 + 1e-3), z-scored per window: invariant to the recording's level."""
    C = C.astype(np.float32)
    if version == 2:
        x = np.log(C / (np.percentile(C, 99) + 1e-9) + 1e-3)
    else:
        x = np.log1p(1000.0 * C)
    return (x - x.mean()) / (x.std() + 1e-5)


INPUTS = ("mix", "treble", "stem", "mix+stem")


def make_input(C: np.ndarray, version: int = 1, mode: str = "mix", C_stem: np.ndarray | None = None) -> np.ndarray:
    """Network input (channels, T, F). mix: the recording; treble: + a bass-suppressed copy (bins below C3 zeroed,
    so a drone or bass line cannot dominate); stem: the Demucs guitar stem; mix+stem: both."""
    if mode == "mix":
        return prep(C, version)[None]
    if mode == "treble":
        Ct = C.copy()
        Ct[:, :TREBLE_BIN] = 0.0
        return np.stack([prep(C, version), prep(Ct, version)])
    if mode == "stem":
        return prep(C_stem if C_stem is not None else C, version)[None]
    if mode == "mix+stem":
        return np.stack([prep(C, version), prep(C_stem if C_stem is not None else C, version)])
    raise ValueError(mode)


def make_net(in_ch: int = 1):
    import torch
    import torch.nn as nn

    class ChordNet(nn.Module):
        def __init__(self, nb=cd.NBINS, nq=NQ):
            super().__init__()

            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
            self.c1, self.c2, self.c3 = blk(in_ch, 16), blk(16, 32), blk(32, 48)
            self.p1, self.p2, self.p3 = nn.MaxPool2d((1, 2)), nn.MaxPool2d((1, 2)), nn.MaxPool2d((1, 3))
            fb = nb // 2 // 2 // 3
            self.proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(48 * fb, 256), nn.ReLU())
            self.rnn = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.root = nn.Linear(256, 13)
            self.qual = nn.Linear(256, nq)
            self.bass = nn.Linear(256, 13)

        def forward(self, x):            # x (B, T, F) or (B, ch, T, F)
            h = x.unsqueeze(1) if x.dim() == 3 else x
            h = self.p1(self.c1(h))
            h = self.p2(self.c2(h))
            h = self.p3(self.c3(h))      # (B, C, T, F')
            B, Cc, T, F = h.shape
            h = h.permute(0, 2, 1, 3).reshape(B, T, Cc * F)
            h = self.proj(h)
            h, _ = self.rnn(h)
            return self.root(h), self.qual(h), self.bass(h)

    return ChordNet()


def load(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    args = meta.get("args") or {}
    net = make_net(2 if args.get("input", "mix") in ("treble", "mix+stem") else 1)
    net.load_state_dict(ck["state"])
    net.eval()
    net.prep_version = int(args.get("prep", 1))
    net.input_mode = args.get("input", "mix")
    # a model trained without N targets (--n-weight 0) has an untrained N output: posteriors() masks it
    net.no_n = ((meta.get("args") or {}).get("n_weight", 0.3) == 0)
    return net, meta


def posteriors(net, C: np.ndarray, win: int = WIN, C_stem: np.ndarray | None = None) -> dict:
    """Frame log-posteriors {root (T,13), qual (T,NQ), bass (T,13)} from overlapping windows (50 %), triangular weights.
    C_stem: the guitar stem's CQT for models whose input uses it."""
    import torch
    T = len(C)
    out = {k: np.zeros((T, n), np.float64) for k, n in (("root", 13), ("qual", NQ), ("bass", 13))}
    wsum = np.zeros(T)
    starts = list(range(0, max(1, T - win + 1), win // 2))
    if starts[-1] + win < T:
        starts.append(max(0, T - win))
    w = np.bartlett(win + 2)[1:-1] + 1e-3
    with torch.no_grad():
        for s in starts:
            seg = C[s:s + win]
            n = len(seg)
            st = C_stem[s:s + win] if C_stem is not None else None
            if st is not None and len(st) < n:
                st = np.pad(st, ((0, n - len(st)), (0, 0)))
            x = torch.from_numpy(make_input(seg, getattr(net, "prep_version", 1), getattr(net, "input_mode", "mix"), st)[None])
            r, q, b = net(x)
            ww = w[:n] if n == win else np.ones(n)
            for k, v in (("root", r), ("qual", q), ("bass", b)):
                out[k][s:s + n] += torch.softmax(v[0], -1).numpy() * ww[:, None]
            wsum[s:s + n] += ww
    for k in out:
        out[k] = out[k] / wsum[:, None]
    if getattr(net, "no_n", False):
        for k in ("root", "bass"):
            out[k][:, 12] = 0.0
            out[k] /= out[k].sum(1, keepdims=True) + 1e-12
    for k in out:
        out[k] = np.log(out[k] + 1e-8)
    return out


def chord_loglik(post: dict) -> np.ndarray:
    """(T, NSTATE) log P(chord state) per frame."""
    lr, lq = post["root"], post["qual"]
    T = len(lr)
    S = np.empty((T, NSTATE))
    S[:, 0] = lr[:, 12]
    S[:, 1:] = (lr[:, :12, None] + lq[:, None, :]).reshape(T, 12 * NQ)
    return S


def viterbi(obs: np.ndarray, p_change: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """obs (T, S) log-lik; p_change (T,) probability of leaving the state *into* step t (t >= 1); prior (S,) target
    distribution of a change (log space). Returns the state path."""
    T, S = obs.shape
    delta = obs[0] + prior
    back = np.zeros((T, S), np.int32)
    for t in range(1, T):
        pc = min(max(p_change[t], 1e-6), 1 - 1e-6)
        stay = delta + math.log(1 - pc)
        best = int(np.argmax(delta))
        move = delta[best] + math.log(pc) + prior
        take_move = move > stay
        back[t] = np.where(take_move, best, np.arange(S))
        delta = np.where(take_move, move, stay) + obs[t]
    path = np.zeros(T, np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def segments_from_path(path, times, t_end, post_bass=None, bass_thr=0.5):
    """Consecutive equal states -> [(t0, t1, chord)]; a slash bass is added when the bass head (averaged over the
    segment) puts > bass_thr on a chord tone other than the root."""
    segs = []
    i = 0
    n = len(path)
    while i < n:
        j = i
        while j + 1 < n and path[j + 1] == path[i]:
            j += 1
        ch = chord_of(int(path[i]))
        t0 = times[i]
        t1 = times[j + 1] if j + 1 < n else t_end
        if post_bass is not None and ch[0] is not None:
            pb = np.exp(post_bass[i:j + 1]).mean(0)
            b = int(np.argmax(pb[:12]))
            if pb[b] > bass_thr and b != ch[0] and b in cv.pcs(ch):
                ch = (ch[0], ch[1], b)
        segs.append((float(t0), float(t1), ch))
        i = j + 1
    return segs


def decode_frames(post: dict, p_change: float = 0.02, prior=None, bass_thr: float = 0.5):
    S = chord_loglik(post)
    T = len(S)
    prior = np.full(NSTATE, -math.log(NSTATE)) if prior is None else prior
    path = viterbi(S, np.full(T, p_change), prior)
    times = np.arange(T) / cd.FPS
    return segments_from_path(path, times, T / cd.FPS, post["bass"], bass_thr)


def beat_pool(post: dict, beats: list[float], duration: float) -> tuple[dict, list[float]]:
    """Average frame log-posteriors within each beat interval [b_i, b_{i+1}); a segment before the first beat and
    after the last is added. Returns (pooled dict, segment start times)."""
    T = len(post["root"])
    edges = [0.0] + [b for b in beats if 0 < b < duration] + [duration]
    starts, pooled = [], {k: [] for k in post}
    for a, b in zip(edges[:-1], edges[1:]):
        i0, i1 = int(round(a * cd.FPS)), int(round(b * cd.FPS))
        i1 = max(i1, i0 + 1)
        i0, i1 = min(i0, T - 1), min(i1, T)
        if i1 <= i0:
            continue
        starts.append(a)
        for k in post:
            pooled[k].append(post[k][i0:i1].mean(0))
    return {k: np.array(v) for k, v in pooled.items()}, starts


def fuse_loglik(S_model: np.ndarray, S_extra: np.ndarray, w: float) -> np.ndarray:
    """Posterior average: log((1 - w) softmax(S_model) + w softmax(S_extra)) per row. When the model has no N
    (its N log-prob is ~ -18), N is removed from the extra posterior too, so fusion cannot bring silence back."""
    def norm(S):
        S = S - S.max(1, keepdims=True)
        return S - np.log(np.exp(S).sum(1, keepdims=True))
    A = norm(S_model)
    B = S_extra.copy()
    if np.median(A[:, 0]) < -15:
        B[:, 0] = -1e9
    B = norm(B)
    return np.logaddexp(math.log(max(1 - w, 1e-12)) + A, math.log(max(w, 1e-12)) + B)


def decode_beats(post: dict, beats: list[float], downbeats: list[float], duration: float, *, p_change_bar=0.5,
                 p_change_beat=0.08, prior=None, bass_thr=0.5, obs_scale: float = 1.0, extra=None, w_extra: float = 0.0):
    """extra: optional (T, NSTATE) frame log-likelihood of a second decoder (template HMM), fused per beat with
    weight w_extra (fuse_loglik) before the Viterbi."""
    pooled, starts = beat_pool(post, beats, duration)
    S = chord_loglik(pooled)
    if extra is not None and w_extra > 0:
        T = len(post["root"])
        ex = extra[:T] if len(extra) >= T else np.pad(extra, ((0, T - len(extra)), (0, 0)), mode="edge")
        S = fuse_loglik(S, beat_pool({"root": ex}, beats, duration)[0]["root"], w_extra)
    S = S * obs_scale
    dset = set(round(d, 3) for d in downbeats)
    pc = np.array([p_change_bar if round(t, 3) in dset else p_change_beat for t in starts])
    prior = np.full(NSTATE, -math.log(NSTATE)) if prior is None else prior
    path = viterbi(S, pc, prior)
    segs = segments_from_path(path, starts, duration, pooled["bass"], bass_thr)
    return segs, {"starts": starts, "path": path, "pooled": pooled}


# --------------------------------------------------------------------------- baseline: chroma templates + HMM
BASE_QUALITIES = ["maj", "min", "7", "maj7", "min7"]


def template_loglik(C: np.ndarray, qualities=BASE_QUALITIES, beta: float = 20.0) -> np.ndarray:
    """(T, NSTATE) pseudo log-likelihood: beta x cosine(chroma, template); N scored by a fixed threshold 0.45;
    qualities outside `qualities` get -inf."""
    ch = cd.chroma(C)
    T = len(ch)
    S = np.full((T, NSTATE), -1e9)
    S[:, 0] = beta * 0.45
    for r in range(12):
        for q in qualities:
            S[:, state_of((r, q, None))] = beta * (ch @ cd.template((r, q, None)))
    return S


def template_decode(C: np.ndarray, p_change: float = 0.05, beta: float = 20.0):
    S = template_loglik(C, beta=beta)
    T = len(S)
    prior = np.full(NSTATE, -math.log(NSTATE))
    path = viterbi(S, np.full(T, p_change), prior)
    return segments_from_path(path, np.arange(T) / cd.FPS, T / cd.FPS)
