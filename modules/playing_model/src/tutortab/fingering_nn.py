"""Playing model, neural part (torch): a bidirectional GRU over the notes of a passage -> per-note string
distribution over the valid strings, decoded jointly with the hard constraints (tutortab.fingering).

Inputs per note: `fingering.note_features` (pitch, inter-onset intervals, duration, event size/rank, candidate
mask and frets, optional string-CNN probabilities) plus a pitch embedding. Loss: cross-entropy over the valid
strings of labeled notes only (logits of invalid strings are masked out).
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from . import fingering as fg

NEG = -1e4


class PlayingNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 128, layers: int = 2, dropout: float = 0.2, pitch_emb: int = 16):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, hidden=hidden, layers=layers, dropout=dropout, pitch_emb=pitch_emb)
        self.pitch = nn.Embedding(128, pitch_emb)
        self.inp = nn.Sequential(nn.Linear(n_feat + pitch_emb, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 6))

    def forward(self, pitch, feats, mask, lengths=None):
        x = self.inp(torch.cat([feats, self.pitch(pitch)], dim=-1))
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.gru(x)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=feats.shape[1])
        else:
            h, _ = self.gru(x)
        return self.out(h).masked_fill(~mask, NEG)


# --------------------------------------------------------------------------- examples
def renorm_cnn(cnn, mask: np.ndarray) -> np.ndarray:
    """CNN probabilities restricted to the valid strings and renormalised; uniform when missing."""
    out = np.zeros(mask.shape, dtype=float)
    for i in range(len(mask)):
        p = np.asarray(cnn[i], dtype=float) if cnn is not None and cnn[i] is not None else np.ones(6)
        p = np.where(mask[i], p + 1e-4, 0.0)
        out[i] = p / p.sum() if p.sum() > 0 else 0.0
    return out


N_CONT = 12   # optional position-continuity features (round 3): 6 strings x (previous event, next event)


def continuity_features(notes: list[dict], mask: np.ndarray) -> np.ndarray:
    """(N, 12): for each candidate string of a note, the smallest |fret difference| / 12 to any candidate fret of the
    previous and of the next event (capped at 1; 1 where the string is invalid or there is no neighbour event).
    Open strings count as fret 0. Inputs are the notes' pitches only, so the features exist at inference."""
    N = len(notes)
    out = np.ones((N, N_CONT), dtype=np.float32)
    if not N:
        return out
    evs = fg.group_events([n["t"] for n in notes])
    frets = [[(s, int(notes[i]["pitch"]) - fg.OPEN_MIDI[s]) for s in range(1, 7) if mask[i, s - 1]] for i in range(N)]
    ev_frets = [sorted({f for i in ev for _, f in frets[i]}) for ev in evs]
    for e, ev in enumerate(evs):
        for i in ev:
            for s, f in frets[i]:
                for j, nb in ((0, e - 1), (1, e + 1)):
                    if 0 <= nb < len(evs) and ev_frets[nb]:
                        out[i, 2 * (s - 1) + j] = min(1.0, min(abs(f - g) for g in ev_frets[nb]) / 12.0)
    return out


def make_example(notes: list[dict], use_cnn: bool, key: str = "cnn", cont: bool = False):
    """notes sorted by (t, pitch) with optional string/fret labels and per-string audio probabilities under
    `key` -> arrays (pitch, feats, mask, labels). cont: append the position-continuity features (after the CNN)."""
    pitch, feats, mask = fg.note_features(notes)
    if use_cnn:
        cnn = renorm_cnn([n.get(key) for n in notes], mask)
        feats = np.concatenate([feats, np.log(cnn + 1e-3).astype(np.float32)], axis=1)
    if cont:
        feats = np.concatenate([feats, continuity_features(notes, mask)], axis=1)
    y = np.array([(n["string"] - 1) if n.get("string") is not None else -100 for n in notes], dtype=np.int64)
    y[(y >= 0) & ~mask[np.arange(len(y)), np.clip(y, 0, 5)]] = -100
    return pitch, feats, mask, y


def augment(notes: list[dict], rng: random.Random, *, p_transpose=0.5, p_stretch=0.5, noise: fg.NoiseRates | None = None):
    """Valid-for-fingering augmentation of a labeled crop: transpose along the neck (all frets stay in 0..22;
    CNN probabilities keep their strings), time stretch x0.8-1.25, and optionally synthetic detector noise."""
    ns = notes
    if rng.random() < p_transpose:
        ks = fg.valid_shifts(ns)
        if ks:
            ns = fg.transpose(ns, rng.choice(ks))
    if rng.random() < p_stretch:
        ns = fg.stretch_time(ns, rng.uniform(0.8, 1.25))
    if noise is not None:
        ns = fg.add_detector_noise(ns, rng, noise)
        for n in ns:
            if n.get("noise"):
                n["cnn"] = n["cnn_ft"] = None
    return sorted(ns, key=lambda n: (n["t"], n["pitch"]))


def collate(examples, device):
    L = max(len(e[0]) for e in examples)
    B = len(examples)
    F = examples[0][1].shape[1]
    P = np.zeros((B, L), dtype=np.int64)
    X = np.zeros((B, L, F), dtype=np.float32)
    M = np.zeros((B, L, 6), dtype=bool)
    M[:, :, 0] = True   # padding rows: keep one valid logit so softmax is defined
    Y = np.full((B, L), -100, dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    for b, (p, x, m, y) in enumerate(examples):
        n = len(p)
        P[b, :n], X[b, :n], M[b, :n], Y[b, :n], lens[b] = p, x, m, y, n
    t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return t(P), t(X), t(M), t(Y), torch.from_numpy(lens)


@torch.no_grad()
def log_probs(model: PlayingNet, notes: list[dict], use_cnn: bool, device="cpu", key: str = "cnn") -> np.ndarray:
    """(len(notes), 7) log-probabilities over strings (column 0 unused, -inf where invalid) for notes sorted
    by (t, pitch)."""
    model.eval()
    cont = model.cfg["n_feat"] == fg.N_FEAT_BASE + (6 if use_cnn else 0) + N_CONT   # model trained with them
    p, x, m, _ = make_example(notes, use_cnn, key, cont)
    out = np.full((len(notes), 7), -np.inf)
    if not len(p):
        return out
    lg = model(torch.from_numpy(p)[None].to(device), torch.from_numpy(x)[None].to(device),
               torch.from_numpy(m)[None].to(device))[0]
    lp = torch.log_softmax(lg, -1).cpu().numpy()
    out[:, 1:] = np.where(m, lp, -np.inf)
    return out


def save(model: PlayingNet, path, **meta):
    torch.save({"cfg": model.cfg, "state_dict": model.state_dict(), **meta}, path)


def load(path, device="cpu") -> tuple[PlayingNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PlayingNet(**ck["cfg"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
