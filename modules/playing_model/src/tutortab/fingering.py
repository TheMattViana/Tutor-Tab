"""Playing model, pure logic: choose string+fret for a whole passage jointly, so the tab is playable.

numpy only (no torch). Pieces:

- `candidates`: every (string, fret) that sounds a pitch (same rule as tab_predict: frets 0..22 from the nut,
  at or above the capo).
- `group_events`: notes struck together. Onsets chained with gaps <= 50 ms form one event, exactly as the
  harness's same-string-clash check groups them (tab_eval.playability); events larger than 6 notes are split at
  their largest internal gaps.
- `event_assignments`: all ways to put an event's notes on distinct strings. If none exists (e.g. two notes that
  only the low E string can play, which happens with detector noise), the assignments with the fewest clashes.
- `HandCosts` + `decode`: a hand-position HMM. The hidden state is the index-finger fret h (1..20) at each event.
  Each fretted note costs `finger[fret - h]` (cheap inside the 4-fret box, expensive outside), open strings cost
  `open_base + open_slope * h`, plus a string prior and an optional per-note extra cost (audio or neural evidence).
  Moving the hand costs `trans[gap_bucket, dh]`. Viterbi over h, with the best distinct-string assignment of each
  event under each h, gives the joint optimum. `HandCosts.hand_set()` are fixed costs written by hand (the
  "no learning" bar); `fit_hand_costs` learns them from labeled passages by hard EM.
- augmentation valid for fingering: `transpose` (shift every pitch and fret by k, same strings, only when every
  fret stays in 0..22), `stretch_time`.
- `add_detector_noise`: realistic note-detector errors (drops, extra notes, octave errors, timing jitter).
- `passages`: training passages from any tab (GuitarSet whole files; screen labels split into fully labeled runs).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from .tab_eval import OPEN_MIDI, SIMUL_S, TUNINGS

MAX_FRET = 22          # same as tab_predict.GUITAR_MAX_FRET
H_MIN, H_MAX = 1, 20   # index-finger fret of the hand box
H = np.arange(H_MIN, H_MAX + 1)
D_MIN, D_MAX = -8, 16  # finger offset range (fret - h) with its own cost; outside is clipped
GAP_EDGES = (0.1, 0.2, 0.4, 0.8, 1.6)   # seconds between events -> transition bucket
DH_MAX = H_MAX - H_MIN
MAX_EVENT = 6


# --------------------------------------------------------------------------- candidates and events
def candidates(pitch: int, tuning: str = "standard", capo: int = 0, max_fret: int = MAX_FRET) -> list[tuple[int, int]]:
    open_ = TUNINGS.get(tuning, OPEN_MIDI)
    return [(s, pitch - open_[s]) for s in range(1, 7) if capo <= pitch - open_[s] <= max_fret]


def group_events(times, gap: float = SIMUL_S, max_size: int = MAX_EVENT) -> list[list[int]]:
    """Indices of notes (times sorted ascending) grouped into events: consecutive onsets <= gap apart chain together.
    Events with more than `max_size` notes are split recursively at their largest internal gap."""
    out: list[list[int]] = []
    for i, t in enumerate(times):
        if out and t - times[out[-1][-1]] <= gap:
            out[-1].append(i)
        else:
            out.append([i])

    def split(ev):
        if len(ev) <= max_size:
            return [ev]
        gaps = [times[ev[k + 1]] - times[ev[k]] for k in range(len(ev) - 1)]
        k = max(range(len(gaps)), key=lambda j: (gaps[j], -abs(j - len(gaps) / 2)))
        return split(ev[: k + 1]) + split(ev[k + 1:])

    return [p for ev in out for p in split(ev)]


def event_assignments(cands: list[list[tuple[int, int]]], limit: int = 20000) -> tuple[list[tuple[int, ...]], int]:
    """Candidate-index tuples putting the notes on distinct strings; if impossible, those with the fewest
    clashes. Returns (assignments, clashes). Every note must have at least one candidate."""
    k = len(cands)
    res: list[tuple[int, ...]] = []
    order = sorted(range(k), key=lambda i: len(cands[i]))   # most constrained first
    cur = [0] * k

    def dfs(j, used):
        if len(res) >= limit:
            return
        if j == k:
            res.append(tuple(cur))
            return
        i = order[j]
        for ci, (s, _) in enumerate(cands[i]):
            if not used & (1 << s):
                cur[i] = ci
                dfs(j + 1, used | (1 << s))

    dfs(0, 0)
    if res:
        return res, 0
    # fallback: fewest clashes (bounded product)
    best, best_c = [], None
    import itertools
    for combo in itertools.islice(itertools.product(*[range(len(c)) for c in cands]), limit):
        ss = [cands[i][ci][0] for i, ci in enumerate(combo)]
        c = len(ss) - len(set(ss))
        if best_c is None or c < best_c:
            best, best_c = [combo], c
        elif c == best_c:
            best.append(combo)
    return best, int(best_c)


def gap_bucket(gap: float) -> int:
    for b, e in enumerate(GAP_EDGES):
        if gap < e:
            return b
    return len(GAP_EDGES)


# --------------------------------------------------------------------------- cost model
@dataclass
class HandCosts:
    """All costs of the hand-position HMM (lower = more likely). With the hand box at h (index finger fret):
    fretted (string s, fret f): finger[clip(f - h)] + fret_by_h[h] + string[s]
    open string s:              open_by_h[h] + open_string[s]
    moving the hand h_prev -> h after a gap g: w_trans * trans[gap_bucket(g), h - h_prev + DH_MAX]
    first event: prior[h]. Per-note extra costs (audio / neural evidence) are added with weight w_extra.
    Shapes: finger (D_MAX - D_MIN + 1,), fret_by_h / open_by_h / prior (len(H),), string / open_string (7,)
    (index 0 unused), trans (len(GAP_EDGES) + 1, 2 * DH_MAX + 1)."""
    finger: np.ndarray
    fret_by_h: np.ndarray
    open_by_h: np.ndarray
    string: np.ndarray
    open_string: np.ndarray
    trans: np.ndarray
    prior: np.ndarray
    w_trans: float = 1.0
    w_extra: float = 1.0
    name: str = "hand_set"
    meta: dict = field(default_factory=dict)

    @classmethod
    def hand_set(cls) -> "HandCosts":
        """Costs written by hand, not fitted (the two open-string numbers were picked from a 12-point grid
        on the GuitarSet train players, 69.6% there): fretted notes inside the 4-fret box are free, one fret outside
        costs 1, further out 2 + 1.5 per fret; open strings are free in first position and cost 0.03 per fret
        of hand height above it; 0.03 per fret of hand height for the first event; moving the
        hand costs 0.5 + 0.3 per fret, scaled down after longer gaps (x1 under 0.1 s ... x0.15 over 1.6 s)."""
        d = np.arange(D_MIN, D_MAX + 1)
        finger = np.where((d >= 0) & (d <= 3), 0.0,
                          np.where((d == 4) | (d == -1), 1.0, 2.0 + 1.5 * np.maximum(d - 4, -1 - d)))
        nb = len(GAP_EDGES) + 1
        dh = np.abs(np.arange(-DH_MAX, DH_MAX + 1))
        scale = np.array([1.0, 0.8, 0.6, 0.45, 0.3, 0.15])[:nb, None]
        trans = scale * ((dh > 0) * 0.5 + 0.3 * dh)
        hh = (H - H_MIN).astype(float)
        return cls(finger=finger.astype(float), fret_by_h=np.zeros(len(H)), open_by_h=0.03 * hh,
                   string=np.zeros(7), open_string=np.zeros(7), trans=trans.astype(float), prior=0.03 * hh,
                   name="hand_set")

    def note_table(self) -> np.ndarray:
        """NC[h_index, fret, string]: cost of playing (string, fret) with the hand at h."""
        f = np.arange(MAX_FRET + 1)
        d = np.clip(f[None, :] - H[:, None], D_MIN, D_MAX) - D_MIN
        nc = (self.finger[d] + self.fret_by_h[:, None])[:, :, None] + self.string[None, None, :]
        nc[:, 0, :] = self.open_by_h[:, None] + self.open_string[None, :]
        return nc

    def to_json(self) -> dict:
        j = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
        j.update(H=[H_MIN, H_MAX], D=[D_MIN, D_MAX], gap_edges=list(GAP_EDGES))
        return j

    @classmethod
    def from_json(cls, j: dict) -> "HandCosts":
        arr = ("finger", "fret_by_h", "open_by_h", "string", "open_string", "trans", "prior")
        return cls(**{k: np.array(j[k], dtype=float) for k in arr}, w_trans=j.get("w_trans", 1.0),
                   w_extra=j.get("w_extra", 1.0), name=j.get("name", "loaded"), meta=j.get("meta", {}))


# --------------------------------------------------------------------------- decoding
def _prepare(notes, tuning, capo, max_fret=MAX_FRET):
    """Sorted order, candidates, events over notes that have a candidate."""
    order = sorted(range(len(notes)), key=lambda i: (notes[i]["t"], notes[i]["pitch"]))
    cands = {i: candidates(notes[i]["pitch"], tuning, capo, max_fret) for i in order}
    playable = [i for i in order if cands[i]]
    evs = group_events([notes[i]["t"] for i in playable])
    return cands, [[playable[k] for k in ev] for ev in evs]


def decode(notes: list[dict], costs: HandCosts, *, tuning: str = "standard", capo: int = 0,
           extra: np.ndarray | None = None, fixed: list | None = None, return_h: bool = False):
    """Joint string+fret for every note (list aligned with `notes`; None where no string can sound the pitch).

    `extra`: optional (len(notes), 7) per-note cost of each string (column 0 unused), added with weight
    costs.w_extra. `fixed`: optional list of (string, fret) per note; then only h is decoded (used in training).
    Frets are counted from the nut; with a capo, the hand model works relative to the capo (the capo is the nut).
    """
    cands, events = _prepare(notes, tuning, capo)
    out: list = [None] * len(notes)
    if not events:
        return (out, []) if return_h else out
    nc = costs.note_table()
    nH = len(H)
    E = len(events)
    best_c = []      # per event: (assignments array (C,k), argmin over C for each h)
    ecost = np.zeros((E, nH))
    for e, ev in enumerate(events):
        if fixed is not None:
            assigns = [tuple(cands[i].index(tuple(fixed[i])) for i in ev)]
        else:
            assigns, _ = event_assignments([cands[i] for i in ev])
        A = np.array(assigns)                                    # (C, k)
        S = np.array([[cands[i][a][0] for i, a in zip(ev, row)] for row in assigns])
        F = np.array([[cands[i][a][1] - capo for i, a in zip(ev, row)] for row in assigns])
        F = np.clip(F, 0, MAX_FRET)
        c = nc[:, F, S].sum(axis=2)                              # (nH, C)
        if extra is not None:
            ex = extra[np.array(ev)[None, :], S].sum(axis=1)     # (C,)
            c = c + costs.w_extra * ex[None, :]
        am = c.argmin(axis=1)
        ecost[e] = c[np.arange(nH), am]
        best_c.append((A, am))
    # Viterbi over h
    dh_idx = H[None, :] - H[:, None] + DH_MAX                    # [h_prev, h] -> index into trans
    delta = costs.prior + ecost[0]
    back = np.zeros((E, nH), dtype=np.int64)
    for e in range(1, E):
        gap = notes[events[e][0]]["t"] - notes[events[e - 1][-1]]["t"]
        T = costs.w_trans * costs.trans[gap_bucket(gap)][dh_idx]  # (nH_prev, nH)
        tot = delta[:, None] + T
        back[e] = tot.argmin(axis=0)
        delta = tot[back[e], np.arange(nH)] + ecost[e]
    hs = [int(delta.argmin())]
    for e in range(E - 1, 0, -1):
        hs.append(int(back[e][hs[-1]]))
    hs = hs[::-1]
    for e, ev in enumerate(events):
        A, am = best_c[e]
        row = A[am[hs[e]]]
        for i, a in zip(ev, row):
            out[i] = cands[i][int(a)]
    if return_h:
        return out, [(events[e], int(H[hs[e]])) for e in range(E)]
    return out


def decode_events_only(notes: list[dict], scores: np.ndarray, *, tuning: str = "standard", capo: int = 0) -> list:
    """Per event, the distinct-string assignment with the highest total score (scores: (len(notes), 7),
    higher = better, e.g. log-probabilities). No hand model; only the hard constraints."""
    cands, events = _prepare(notes, tuning, capo)
    out: list = [None] * len(notes)
    for ev in events:
        assigns, _ = event_assignments([cands[i] for i in ev])
        S = np.array([[cands[i][a][0] for i, a in zip(ev, row)] for row in assigns])
        tot = scores[np.array(ev)[None, :], S].sum(axis=1)
        row = assigns[int(tot.argmax())]
        for i, a in zip(ev, row):
            out[i] = cands[i][a]
    return out


# --------------------------------------------------------------------------- learning the costs (hard EM)
def _neglog(counts: np.ndarray, alpha: float) -> np.ndarray:
    c = counts + alpha
    return -np.log(c / c.sum(axis=-1, keepdims=True))


def fit_hand_costs(passages: list[list[dict]], iters: int = 6, alpha: float = 1.0, init: HandCosts | None = None,
                   log=None) -> HandCosts:
    """Learn finger / open / string / transition / prior costs from labeled passages (notes with string+fret).

    Hard EM: with the current costs, decode the hand position h of every event with the true positions fixed;
    count finger offsets d = fret - h, open strings per h, strings, and hand moves dh per gap bucket; costs become
    smoothed negative log frequencies (add-`alpha`). Emission per note given h: P(open | h) P(string | open) for
    open strings, P(fretted | h) P(d | fretted) P(string | fretted) otherwise.
    """
    costs = init or HandCosts.hand_set()
    nb = len(GAP_EDGES) + 1
    for it in range(iters):
        fd = np.zeros(D_MAX - D_MIN + 1)
        op = np.zeros((len(H), 2))            # [h, open?]
        st = np.zeros((2, 7))                 # [open?, string]
        tr = np.zeros((nb, 2 * DH_MAX + 1))
        pr = np.zeros(len(H))
        for ns in passages:
            fixed = [(n["string"], n["fret"]) for n in ns]
            _, hs = decode(ns, costs, fixed=fixed, return_h=True)
            prev = None
            for k, (ev, h) in enumerate(hs):
                hi = h - H_MIN
                if k == 0:
                    pr[hi] += 1
                for i in ev:
                    f, s = ns[i]["fret"], ns[i]["string"]
                    if f == 0:
                        op[hi, 1] += 1
                        st[1, s] += 1
                    else:
                        op[hi, 0] += 1
                        st[0, s] += 1
                        fd[int(np.clip(f - h, D_MIN, D_MAX)) - D_MIN] += 1
                if prev is not None:
                    gap = ns[ev[0]]["t"] - ns[prev[0][-1]]["t"]
                    tr[gap_bucket(gap), h - prev[1] + DH_MAX] += 1
                prev = (ev, h)
        p_open = (op[:, 1] + alpha) / (op.sum(axis=1) + 2 * alpha)
        s_cost = _neglog(st[:, 1:], alpha)
        new = HandCosts(finger=_neglog(fd, alpha), fret_by_h=-np.log(1 - p_open), open_by_h=-np.log(p_open),
                        string=np.concatenate([[0.0], s_cost[0]]), open_string=np.concatenate([[0.0], s_cost[1]]),
                        trans=_neglog(tr, alpha), prior=_neglog(pr, alpha),
                        w_trans=costs.w_trans, w_extra=costs.w_extra, name="learned",
                        meta={"iters": it + 1, "alpha": alpha, "notes": int(fd.sum() + op[:, 1].sum())})
        costs = new
        if log:
            log(f"hard EM iter {it + 1}: notes {new.meta['notes']}, P(open) mean {p_open.mean():.3f}")
    return costs


# --------------------------------------------------------------------------- augmentation
def transpose(notes: list[dict], k: int, max_fret: int = MAX_FRET) -> list[dict] | None:
    """Shift every pitch and fret by k semitones on the same strings (a capo-like move along the neck).
    Returns None unless every labeled fret stays within 0..max_fret. Notes without a label are shifted too."""
    out = []
    for n in notes:
        m = dict(n, pitch=n["pitch"] + k)
        if n.get("fret") is not None:
            f = n["fret"] + k
            if not 0 <= f <= max_fret:
                return None
            m["fret"] = f
        out.append(m)
    return out


def valid_shifts(notes: list[dict], lo: int = -7, hi: int = 7, max_fret: int = MAX_FRET) -> list[int]:
    fr = [n["fret"] for n in notes if n.get("fret") is not None]
    if not fr:
        return []
    return [k for k in range(lo, hi + 1) if k != 0 and min(fr) + k >= 0 and max(fr) + k <= max_fret]


def stretch_time(notes: list[dict], factor: float) -> list[dict]:
    t0 = min((n["t"] for n in notes), default=0.0)
    return [dict(n, t=t0 + (n["t"] - t0) * factor, dur=(n["dur"] * factor if n.get("dur") else n.get("dur")))
            for n in notes]


@dataclass
class NoiseRates:
    """Per-note detector error rates. Defaults: Basic Pitch on GuitarSet train players (see the results file)."""
    drop: float = 0.25        # true note missing
    extra: float = 0.25       # spurious notes added, per true note
    octave: float = 0.01      # true note reported an octave off (its label is then unknown)
    jitter_s: float = 0.015   # onset jitter (std, seconds)
    extra_near_pitch: float = 0.6   # share of extras that copy a nearby true note's pitch +-12/+-7/+-1 (else random)


def add_detector_noise(notes: list[dict], rng: random.Random, rates: NoiseRates = NoiseRates(),
                       pitch_range=(40, 86)) -> list[dict]:
    """Corrupt a labeled note list like a note detector would. Surviving true notes keep their labels;
    octave-shifted and extra notes get string = fret = None (no label) and `noise` = their kind."""
    out = []
    for n in notes:
        if rng.random() < rates.drop:
            continue
        m = dict(n, t=max(0.0, n["t"] + rng.gauss(0.0, rates.jitter_s)))
        if rng.random() < rates.octave:
            sh = rng.choice([-12, 12])
            if pitch_range[0] <= m["pitch"] + sh <= pitch_range[1]:
                m.update(pitch=m["pitch"] + sh, string=None, fret=None, noise="octave")
        out.append(m)
    n_extra = sum(rng.random() < rates.extra for _ in notes)
    for _ in range(n_extra):
        if not notes:
            break
        src = rng.choice(notes)
        if rng.random() < rates.extra_near_pitch:
            p = src["pitch"] + rng.choice([-12, 12, 7, -7, 1, -1])
        else:
            p = rng.randint(*pitch_range)
        p = min(max(p, pitch_range[0]), pitch_range[1])
        out.append({"t": max(0.0, src["t"] + rng.uniform(-0.3, 0.3)), "pitch": p, "dur": src.get("dur"),
                    "string": None, "fret": None, "noise": "extra"})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


# --------------------------------------------------------------------------- passages from any tab
def passages(tab: dict, max_gap: float = 2.0) -> list[list[dict]]:
    """Labeled training passages from a harness tab: GuitarSet (one fully labeled span per file) or screen labels
    (`tab_io.from_screen_labels`: fully labeled runs). Inside full spans, notes are split where the gap exceeds
    `max_gap`; only notes with string and fret are kept. Sparse tabs give no passages (context is missing)."""
    if tab.get("sparse") or not tab.get("full_spans"):
        return []
    ns = sorted((n for n in tab["notes"] if n.get("string") is not None and n.get("fret") is not None),
                key=lambda n: (n["t"], n["pitch"]))
    out = []
    for a, b in tab["full_spans"]:
        cur, last = [], None
        for n in ns:
            if not a <= n["t"] <= b:
                continue
            if last is not None and n["t"] - last > max_gap and cur:
                out.append(cur)
                cur = []
            cur.append({k: n.get(k) for k in ("t", "pitch", "dur", "string", "fret")})
            last = n["t"]
        if cur:
            out.append(cur)
    return out


def tuning_shift(tuning: str) -> int:
    """Uniform semitone shift of a tuning against standard (all built-in tunings are uniform)."""
    open_ = TUNINGS.get(tuning, OPEN_MIDI)
    d = {open_[s] - OPEN_MIDI[s] for s in range(1, 7)}
    if len(d) != 1:
        raise ValueError(f"non-uniform tuning {tuning}")
    return d.pop()


# --------------------------------------------------------------------------- neural features (numpy)
N_FEAT_BASE = 1 + 3 + 2 + 6 + 6 + 1


def note_features(notes: list[dict], cnn: np.ndarray | None = None, *, tuning: str = "standard", capo: int = 0):
    """Per-note inputs for the neural model over a passage sorted by (t, pitch).

    Returns (pitch_idx (N,), feats (N, F), mask (N, 6) of valid strings). Features: pitch / 12 relative to E2,
    log1p of the inter-onset interval to the previous and next event and of the duration, event size / 6 and
    rank within the event / 5, for each string: valid flag and candidate fret / 12, and the time since the start
    of the passage gap > 2 s flag. With a capo / non-standard tuning, pitches and frets are made relative to
    the capo on a standard-tuned neck. `cnn` (N, 6) probabilities are appended as log(p + 1e-3)."""
    sh = tuning_shift(tuning) + capo
    N = len(notes)
    pitch_v = np.array([n["pitch"] - sh for n in notes], dtype=np.int64)
    times = [n["t"] for n in notes]
    evs = group_events(times)
    ev_of = np.zeros(N, dtype=np.int64)
    rank = np.zeros(N)
    size = np.zeros(N)
    for e, ev in enumerate(evs):
        for r, i in enumerate(sorted(ev, key=lambda i: notes[i]["pitch"])):
            ev_of[i], rank[i], size[i] = e, r, len(ev)
    ev_t = np.array([times[ev[0]] for ev in evs]) if evs else np.zeros(0)
    prev = np.array([ev_t[e] - ev_t[e - 1] if e > 0 else 5.0 for e in ev_of]) if N else np.zeros(0)
    nxt = np.array([ev_t[e + 1] - ev_t[e] if e + 1 < len(evs) else 5.0 for e in ev_of]) if N else np.zeros(0)
    dur = np.array([n.get("dur") or 0.0 for n in notes])
    mask = np.zeros((N, 6), dtype=bool)
    frets = np.zeros((N, 6))
    for i, p in enumerate(pitch_v):
        for s in range(1, 7):
            f = int(p) - OPEN_MIDI[s]
            if 0 <= f <= MAX_FRET - capo:
                mask[i, s - 1] = True
                frets[i, s - 1] = f / 12.0
    feats = np.concatenate([
        ((pitch_v - 40) / 12.0)[:, None],
        np.log1p(np.minimum(prev, 5.0))[:, None], np.log1p(np.minimum(nxt, 5.0))[:, None], np.log1p(dur)[:, None],
        (size / 6.0)[:, None], (rank / 5.0)[:, None],
        mask.astype(float), frets, (prev > 2.0).astype(float)[:, None]], axis=1)
    if cnn is not None:
        feats = np.concatenate([feats, np.log(np.asarray(cnn, dtype=float) + 1e-3)], axis=1)
    return np.clip(pitch_v, 0, 127), feats.astype(np.float32), mask


# --------------------------------------------------------------------------- on-screen tab labels
def screen_notes(rows: list[dict], *, timing: str | None = "playhead", tuning: str = "standard", capo: int = 0,
                 dedupe_s: float = 0.03) -> list[dict]:
    """`data/screen_labels/<id>.jsonl` rows -> attacked notes {t, pitch, string, fret} sorted by (t, pitch).

    Keeps kind `tab_note` only (`tab_dead` muted notes are not pitched), drops tied notes (technique 'tied':
    not a new attack), keeps only rows whose `timing_source` is `timing` (None = all), and drops repeats of the
    same string and fret within `dedupe_s`. Frets on screen are capo-relative when a capo is given. `timing` may be
    one source or a collection of sources; each note keeps its source as `ts`."""
    open_ = TUNINGS.get(tuning, OPEN_MIDI)
    out, last = [], {}
    for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
        s, f = r.get("string"), r.get("fret")
        if s is None or f is None or int(s) not in open_ or r.get("technique") == "tied":
            continue
        if timing is not None and r.get("timing_source") not in ({timing} if isinstance(timing, str) else set(timing)):
            continue
        k = (int(s), int(f))
        if k in last and r["t"] - last[k] <= dedupe_s:
            continue
        last[k] = r["t"]
        fa = int(f) + capo
        out.append({"t": float(r["t"]), "pitch": open_[int(s)] + fa, "string": int(s), "fret": fa, "dur": None,
                    "ts": r.get("timing_source"), **({"technique": r["technique"]} if r.get("technique") else {})})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


def runs(notes: list[dict], max_gap: float = 2.0, min_len: int = 8) -> list[list[dict]]:
    """Unbroken runs of notes (sorted by t) with gaps <= max_gap, keeping runs of at least min_len notes."""
    out, cur = [], []
    for n in notes:
        if cur and n["t"] - cur[-1]["t"] > max_gap:
            out.append(cur)
            cur = []
        cur.append(n)
    if cur:
        out.append(cur)
    return [r for r in out if len(r) >= min_len]


# --------------------------------------------------------------------------- GuitarZero2Hero screen labels (gta-video reader)
def _sig(notes):
    return tuple((n["string"], n["fret"]) for n in notes)


def gz2h_timed_runs(rows: list[dict], *, min_conf: float = 0.6, sources=("cursor", "red_highlight"),
                    max_gap: float = 2.0, min_len: int = 8, dedupe_s: float = 0.03):
    """Timed passages from gta-video `tab_note` rows (string, fret, t, panel, pass, conf, timing_source).

    Keeps rows with conf >= min_conf and a highlight timing source (align / interp timings are often off), drops
    tied and dead notes. A lesson shows the same tab panel many times (slow demo, repeats, play-through), so per
    panel only ONE pass is kept: the one flagged full_speed if any, else the pass with the most notes (ties: the
    earliest). A panel whose kept note sequence (string, fret in order) equals an already kept panel's is dropped.
    The kept passes are split into runs (gaps <= max_gap) of at least min_len notes.
    Returns (runs, stats)."""
    by = defaultdict_list()
    fs = {}
    n_in = 0
    for r in rows:
        if r.get("kind") != "tab_note" or r.get("fret") is None or r.get("string") is None:
            continue
        if r.get("timing_source") not in sources or (r.get("conf") or 0) < min_conf or r.get("technique") == "tied":
            continue
        n_in += 1
        k = (r.get("panel"), r.get("pass", 0))
        by[k].append(r)
        if r.get("full_speed"):
            fs[k] = True
    panels = defaultdict_list()
    for (p, ps), rs in by.items():
        panels[p].append((ps, rs))
    kept, seen, dup = [], set(), 0
    for p in sorted(panels, key=lambda p: min(r["t"] for _, rs in panels[p] for r in rs)):
        cands = panels[p]
        flagged = [c for c in cands if fs.get((p, c[0]))]
        ps, rs = (flagged or sorted(cands, key=lambda c: (-len(c[1]), c[0])))[0]
        ns, last = [], {}
        for r in sorted(rs, key=lambda r: (r["t"], -int(r["string"]))):
            k = (int(r["string"]), int(r["fret"]))
            if k in last and r["t"] - last[k] <= dedupe_s:
                continue
            last[k] = r["t"]
            ns.append({"t": float(r["t"]), "pitch": OPEN_MIDI[k[0]] + k[1], "string": k[0], "fret": k[1], "dur": None,
                       "panel": p, "pass": ps, "ts": r.get("timing_source")})
        sg = _sig(ns)
        if sg in seen:
            dup += 1
            continue
        seen.add(sg)
        kept.extend(ns)
    kept.sort(key=lambda n: (n["t"], n["pitch"]))
    rr = runs(kept, max_gap, min_len)
    stats = {"notes_eligible": n_in, "panels": len(panels), "passes": len(by), "panels_duplicate_dropped": dup,
             "notes_kept_one_pass_per_panel": len(kept), "notes_in_runs": sum(len(r) for r in rr), "runs": len(rr)}
    return rr, stats


def gz2h_seq_passages(rows: list[dict], *, spacing: float = 0.25, min_len: int = 8):
    """Untimed passages from gta-video `tab_seq` panels: columns in reading order at a nominal `spacing` seconds
    apart (notes of one column struck together); dead notes (fret None) and tied notes dropped; panels whose note
    sequence repeats an earlier panel are dropped. Returns (passages, stats)."""
    out, seen, dup = [], set(), 0
    for r in sorted((r for r in rows if r.get("kind") == "tab_seq"), key=lambda r: r["t"]):
        ns = []
        for k, c in enumerate(r.get("columns") or []):
            for n in c.get("notes") or []:
                if n.get("fret") is None or n.get("string") is None or n.get("technique") == "tied":
                    continue
                s, f = int(n["string"]), int(n["fret"])
                ns.append({"t": round(k * spacing, 4), "pitch": OPEN_MIDI[s] + f, "string": s, "fret": f, "dur": None})
        ns.sort(key=lambda n: (n["t"], n["pitch"]))
        sg = _sig(ns)
        if len(ns) < min_len:
            continue
        if sg in seen:
            dup += 1
            continue
        seen.add(sg)
        out.append(ns)
    return out, {"panels_used": len(out), "panels_duplicate_dropped": dup, "notes": sum(len(p) for p in out)}


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)
