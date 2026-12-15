"""Arrangement: turn the pipeline's detections into something a guitarist plays. Automatic, identical for every song.

Input: fingered notes (detector + playing model), Beat This! beats, bars from tutortab.meter, and the chord model's
beat-level chord distributions. Output (merged into the transcription by tutortab.transcribe):
  sections   repeated bar blocks found by self-similarity (labels A, B, ...), with the evidence they were pooled on
  bars[]     role (rhythm | lead), chord {name (sounding), shape_name, capo, frets, confidence}, section label
  notes      cleaned: rhythm bars -> notes folded onto the bar's shape strings (strays dropped); lead bars -> low-
             confidence notes dropped, duplicates merged, playability enforced, display onset t_q on the beat grid
             (true onset t kept for sync)
Learned parts (scripts/train_arrange.py, from train-split GuitarZero2Hero lessons and GuitarSet players 00-03):
  role model   logistic regression on per-bar note/chord statistics (rhythm vs lead)
  shape model  voicings players use per chord name (lesson shape diagrams), movable patterns, chord-name and capo
               frequencies, and the hand-movement cost between consecutive shapes
Frets are listed low E first (string 6 .. string 1, like "x32010"); null = string not played.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import chord_vocab as cv

VERSION = "arrange_v1"
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
LOW_FIRST = (6, 5, 4, 3, 2, 1)
ROLE_FEATS = ["notes_per_s", "mean_group", "share_groups3", "pitch_std", "mean_pitch", "low_share"]


# --------------------------------------------------------------------------- per-bar statistics
def groups(notes, tol=0.04):
    """Onset clusters (notes starting within tol of the cluster's first note)."""
    out = []
    for n in sorted(notes, key=lambda n: n["t"]):
        if out and n["t"] - out[-1][0]["t"] <= tol:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def role_features(notes, t0, t1) -> list[float]:
    """Note statistics of [t0, t1) (ROLE_FEATS). Chord-model confidence is left out on purpose: on the role model's
    training lessons the chord model saw the labels, so its confidence there would be optimistic."""
    ns = [n for n in notes if t0 <= n["t"] < t1]
    d = max(1e-3, t1 - t0)
    if not ns:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    g = groups(ns)
    sizes = [len(x) for x in g]
    p = np.array([n["pitch"] for n in ns], float)
    return [len(ns) / d, float(np.mean(sizes)), float(np.mean([s >= 3 for s in sizes])), float(p.std()),
            float(p.mean() - 60) / 12, float(np.mean(p < 52))]


class RoleModel:
    def __init__(self, d: dict):
        self.d = d
        self.mean = np.array(d["mean"])
        self.std = np.array(d["std"])
        self.coef = np.array(d["coef"])
        self.b = float(d["intercept"])
        self.thr = float(d.get("threshold", 0.5))

    def p_lead(self, feats) -> np.ndarray:
        X = (np.asarray(feats, float) - self.mean) / self.std
        return 1 / (1 + np.exp(-(X @ self.coef + self.b)))


def smooth_roles(p_lead: np.ndarray, thr: float, switch_cost: float = 1.5) -> list[str]:
    """Two-state Viterbi over bars: cost -log p for each role, switch_cost per change (bars do not flip singly)."""
    n = len(p_lead)
    if n == 0:
        return []
    p = np.clip(p_lead, 1e-4, 1 - 1e-4)
    # bias so that p == thr is the indifference point
    off = math.log(thr / (1 - thr))
    lo = np.log(p / (1 - p)) - off
    cost = np.stack([np.maximum(0, lo), np.maximum(0, -lo)], 1)   # [rhythm, lead]
    D = cost[0].copy()
    back = np.zeros((n, 2), int)
    for t in range(1, n):
        nd = np.empty(2)
        for j in range(2):
            stay, sw = D[j], D[1 - j] + switch_cost
            back[t, j] = j if stay <= sw else 1 - j
            nd[j] = min(stay, sw) + cost[t, j]
        D = nd
    path = [int(np.argmin(D))]
    for t in range(n - 1, 0, -1):
        path.append(back[t, path[-1]])
    path.reverse()
    return ["lead" if s == 1 else "rhythm" for s in path]


# --------------------------------------------------------------------------- shapes
def frets_pitches(frets):
    """frets low-E-first -> MIDI pitches of the played strings (capo-relative frets, no capo)."""
    return [OPEN_MIDI[s] + f for s, f in zip(LOW_FIRST, frets) if f is not None]


def shape_ok(frets, ch) -> bool:
    """A diagram fits its chord name when the root sounds and every string is a chord tone, except at most one added
    ninth (add9 / sus2 colour)."""
    ps = frets_pitches(frets)
    if len(ps) < 2:
        return False
    tones = cv.pcs(ch)
    extra = [p for p in ps if p % 12 not in tones]
    return ch[0] in {p % 12 for p in ps} and len(extra) <= 1 and all((p - ch[0]) % 12 == 2 for p in extra)


def position(frets) -> float:
    fr = [f for f in frets if f]
    return float(np.mean(fr)) if fr else 0.0


def movable_key(ch) -> str:
    r, q, b = ch
    return f"{q}/{'' if b is None else (b - r) % 12}"


def lowest_root(frets, ch):
    """(string index in LOW_FIRST, fret) of the lowest sounding root, for transposing movable shapes."""
    for i, (s, f) in enumerate(zip(LOW_FIRST, frets)):
        if f is not None and (OPEN_MIDI[s] + f) % 12 == ch[0]:
            return i, f
    return None


class ShapeModel:
    """Voicings and costs learned from lesson shape diagrams (scripts/train_arrange.py)."""

    def __init__(self, d: dict):
        self.d = d
        self.voicings = {k: [(tuple(v[0]), v[1]) for v in vs] for k, vs in d["voicings"].items()}
        self.patterns = {k: [(tuple(v[0]), int(v[1]), v[2]) for v in vs] for k, vs in d["patterns"].items()}
        self.name_freq = Counter(d["name_freq"])
        self.capo_freq = {int(k): v for k, v in d["capo_freq"].items()}
        self.lam = float(d["lambda"])
        self.beta = float(d.get("capo_beta", 1.0))

    def log_name(self, ch) -> float:
        tot = sum(self.name_freq.values()) + 0.5 * 12 * len(cv.QUALITIES)
        return math.log((self.name_freq.get(cv.display(ch), 0) + 0.5) / tot)

    def capo_scores(self, chords: list, max_capo: int = 7, name_freq=None) -> dict:
        """score(c) = beta x mean over bars of log P(shape name | lessons) + log P(capo = c | lessons); beta is fitted
        so that the lessons' own capo choices are most likely (scripts/train_arrange.py)."""
        chords = [c for c in chords if c and c[0] is not None]
        if not chords:
            return {0: 0.0}
        nf = self.name_freq if name_freq is None else name_freq
        tot_n = sum(nf.values()) + 0.5 * 12 * len(cv.QUALITIES)
        tot = sum(self.capo_freq.values()) + max_capo + 1
        out = {}
        for c in range(0, max_capo + 1):
            ln = np.mean([math.log((nf.get(cv.display(cv.transpose(ch, -c)), 0) + 0.5) / tot_n) for ch in chords])
            out[c] = self.beta * ln + math.log((self.capo_freq.get(c, 0) + 1) / tot)
        return out

    def choose_capo(self, chords: list, max_capo: int = 7) -> int:
        sc = self.capo_scores(chords, max_capo)
        return max(sc, key=sc.get)

    def choose_capo_ev(self, sounding: list, evidence: list, sp: dict, rhythm_chords: list, w: float,
                       margin: float = 3.0, max_capo: int = 7) -> int:
        """Capo from the shape names (capo_scores) and from how well the voicings at each capo explain the notes heard:
        score(c) = capo_scores(c) - w x mean over shaped spans of min over voicings (-log weight + evidence cost).
        Only capos within `margin` of the best name score are considered."""
        sc = self.capo_scores(rhythm_chords or [c for c in sounding if c and c[0] is not None], max_capo)
        top = max(sc.values())
        best, best_s = None, -math.inf
        for c in sorted(k for k, v in sc.items() if v >= top - margin):
            costs = []
            for ch, ev in zip(sounding, evidence or [None] * len(sounding)):
                if not ch or ch[0] is None:
                    continue
                cands = self.candidates_ev(cv.transpose(ch, -c), sp)
                if cands:
                    costs.append(min(-lw + self.evidence_cost(fr, c, ev, sp) for fr, lw, _, _ in cands))
            s_c = sc[c] - w * (float(np.mean(costs)) if costs else 0.0)
            if s_c > best_s:
                best, best_s = c, s_c
        return best if best is not None else max(sc, key=sc.get)

    def candidates(self, w) -> list[tuple[tuple, float, str]]:
        """Voicings for the written (capo-relative) chord w: [(frets, log weight, source)]."""
        out = {}
        exact = self.voicings.get(cv.display(w), [])
        n_ex = sum(c for _, c in exact)
        for fr, c in exact:
            out[fr] = (math.log((c + 0.5) / (n_ex + 1)), "lesson voicing")
        pats = self.patterns.get(movable_key(w), [])
        n_p = sum(c for _, _, c in pats)
        for rel, ri, c in pats:      # frets relative to the lowest root's fret, root on string LOW_FIRST[ri]
            s = LOW_FIRST[ri]
            for base in range(1, 13):
                if (OPEN_MIDI[s] + base) % 12 != w[0]:
                    continue
                cand = tuple(None if f is None else f + base for f in rel)
                if all(f is None or 1 <= f <= 15 for f in cand):
                    lw = math.log(0.3 * (c + 0.5) / (n_p + 1))
                    if cand not in out or out[cand][0] < lw:
                        out[cand] = (lw, "movable lesson shape")
        if not out:
            for cand in generic_voicings(w):
                out[cand] = (math.log(0.01), "generic barre")
        return [(k, v[0], v[1]) for k, v in out.items()]

    def candidates_ev(self, w, sp: dict) -> list[tuple[tuple, float, str, tuple]]:
        """Candidates for written chord w plus, when sp["alt"] lists qualities, voicings of the same root with those
        qualities (a power chord or a triad for a seventh name ...), each at log penalty -sp["alt_pen"].
        Returns [(frets, log weight, source, shape chord)]."""
        out = [(fr, lw, src, w) for fr, lw, src in self.candidates(w)]
        seen = {fr for fr, *_ in out}
        for q in sp.get("alt") or ():
            if q == w[1] or q not in cv.QUALITIES:
                continue
            w2 = (w[0], q, None)
            for fr, lw, src in self.candidates(w2):
                if fr not in seen and src != "generic barre":
                    seen.add(fr)
                    out.append((fr, lw - float(sp.get("alt_pen", 1.0)), src + f" ({cv.display(w2)})", w2))
        return out

    @staticmethod
    def evidence_cost(fr, capo: int, ev, sp: dict) -> float:
        """How badly a voicing explains the notes heard in its span (ev: [{pitch, fret}], sounding MIDI and the
        playing model's absolute fret): w_un x share of notes whose pitch the voicing does not sound + w_mis x share
        of the voicing's pitches never heard + w_pos x |voicing position - mean fretted position of the notes| / 12."""
        if not ev:
            return 0.0
        P = {OPEN_MIDI[s] + f + capo for s, f in zip(LOW_FIRST, fr) if f is not None}
        if not P:
            return 0.0
        D = [n["pitch"] for n in ev]
        un = sum(p not in P for p in D) / len(D)
        mis = sum(p not in set(D) for p in P) / len(P)
        c = float(sp.get("w_un", 0.0)) * un + float(sp.get("w_mis", 0.0)) * mis
        fz = [n["fret"] for n in ev if n.get("fret")]
        if sp.get("w_pos") and fz:
            c += float(sp["w_pos"]) * abs(position(fr) + (capo if position(fr) > 0 else 0) - float(np.mean(fz))) / 12
        return c

    def choose(self, written: list, evidence=None, sp: dict | None = None, capo: int = 0) -> list[dict]:
        """Viterbi over the chord sequence: -log weight + evidence cost (notes heard in each span, when given) +
        lambda x |position change|. Holding a shape across spans with the same chord costs nothing."""
        sp = sp or {}
        if evidence is not None or sp.get("alt"):
            ev = evidence or [None] * len(written)
            cands = []
            for w, e in zip(written, ev):
                if not w or w[0] is None:
                    cands.append([])
                    continue
                cands.append([(fr, lw - self.evidence_cost(fr, capo, e, sp), src, sc)
                              for fr, lw, src, sc in self.candidates_ev(w, sp)])
        else:
            cands = [[(fr, lw, src, w) for fr, lw, src in self.candidates(w)] if w and w[0] is not None else [] for w in written]
        n = len(written)
        res = [None] * n
        i = 0
        while i < n:
            if not cands[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and cands[j + 1]:
                j += 1
            seg = range(i, j + 1)
            D = [None] * (j + 1)
            B = [None] * (j + 1)
            D[i] = np.array([-lw for _, lw, _, _ in cands[i]])
            for t in list(seg)[1:]:
                prevc, cur = cands[t - 1], cands[t]
                Dt = np.empty(len(cur))
                Bt = np.zeros(len(cur), int)
                for k, (fr, lw, _, _) in enumerate(cur):
                    trans = np.array([0.0 if fr == pf else self.lam * abs(position(fr) - position(pf)) for pf, _, _, _ in prevc])
                    v = D[t - 1] + trans
                    Bt[k] = int(np.argmin(v))
                    Dt[k] = v[Bt[k]] - lw
                D[t], B[t] = Dt, Bt
            k = int(np.argmin(D[j]))
            for t in range(j, i - 1, -1):
                fr, lw, src, sc = cands[t][k]
                res[t] = {"frets": list(fr), "source": src, "log_weight": round(lw, 3), "shape_chord": sc}
                if t > i:
                    k = int(B[t][k])
            i = j + 1
        return res


def generic_voicings(w, max_fret=12):
    """Rule fallback for chords no lesson showed: root on string 6 or 5, each higher string takes the chord tone
    in a 4-fret window above the root fret (lowest such fret); strings below the root are muted."""
    tones = cv.pcs(w)
    out = []
    for ri, s in enumerate(LOW_FIRST[:2]):
        for f in range(0, max_fret + 1):
            if (OPEN_MIDI[s] + f) % 12 != w[0]:
                continue
            fr = [None] * 6
            fr[ri] = f
            for k in range(ri + 1, 6):
                s2 = LOW_FIRST[k]
                opts = [g for g in range(max(0, f - 1), f + 4) if (OPEN_MIDI[s2] + g) % 12 in tones]
                fr[k] = opts[0] if opts else None
            if sum(x is not None for x in fr) >= 3:
                out.append(tuple(fr))
    return out


def fold_notes(notes, frets, capo, mode: str = "strict", chord=None):
    """Rhythm bar. A detected note whose pitch one of the shape's strings sounds is moved onto that string/fret
    (the chord's own position). Other notes: mode "strict" drops them (strays); "tones" keeps those that are chord
    tones of `chord` at the playing model's position; "none" keeps every note as placed."""
    by_pitch = {}
    for s, f in zip(LOW_FIRST, frets):
        if f is not None:
            by_pitch[OPEN_MIDI[s] + f + capo] = (s, f + capo)
    tones = cv.pcs(chord) if chord else set()
    out = []
    for n in notes:
        if n["pitch"] in by_pitch:
            s, f = by_pitch[n["pitch"]]
            out.append({**n, "string": s, "fret": f, "folded": True})
        elif mode == "none" or (mode == "tones" and n["pitch"] % 12 in tones):
            if n.get("string") is not None:
                out.append(dict(n))
    return out


# --------------------------------------------------------------------------- lead cleaning
def quantize(t, beats, subdivisions=(4, 3)):
    """Display onset on the beat grid: nearest 1/4 or 1/3 beat subdivision (whichever is nearer)."""
    if len(beats) < 2:
        return t
    i = int(np.searchsorted(beats, t, side="right")) - 1
    i = min(max(i, 0), len(beats) - 2)
    b0, b1 = beats[i], beats[i + 1]
    if t > b1:
        b0, b1 = b1, b1 + (b1 - beats[i])
    best = t
    err = 1e9
    for sd in subdivisions:
        step = (b1 - b0) / sd
        q = b0 + round((t - b0) / step) * step
        if abs(q - t) < err:
            best, err = q, abs(q - t)
    return round(float(best), 4)


def alternatives(pitch, max_fret=20):
    return [(s, pitch - OPEN_MIDI[s]) for s in OPEN_MIDI if 0 <= pitch - OPEN_MIDI[s] <= max_fret]


def clean_lead(notes, beats, conf_thr=0.0, merge_s=0.06, max_stretch=5):
    """Drop notes below conf_thr, merge same-pitch duplicates within merge_s (keep the more confident), move notes more
    than max_stretch frets from the bar's median fretted position to the nearest playable alternative, and resolve two
    simultaneous notes on one string. Adds t_q (display onset)."""
    ns = sorted([n for n in notes if (n.get("confidence") or 0) >= conf_thr and n.get("string") is not None], key=lambda n: n["t"])
    merged = []
    for n in ns:
        dup = [m for m in merged[-6:] if m["pitch"] == n["pitch"] and abs(m["t"] - n["t"]) <= merge_s]
        if dup:
            if (n.get("confidence") or 0) > (dup[0].get("confidence") or 0):
                merged[merged.index(dup[0])] = n
            continue
        merged.append(n)
    fretted = [n["fret"] for n in merged if n["fret"]]
    med = float(np.median(fretted)) if fretted else 0.0
    out = []
    for n in merged:
        n = dict(n)
        if n["fret"] and abs(n["fret"] - med) > max_stretch:
            alt = min(alternatives(n["pitch"]), key=lambda sf: abs(sf[1] - med) if sf[1] else abs(med), default=None)
            if alt and abs(alt[1] - med) < abs(n["fret"] - med):
                n["string"], n["fret"], n["moved"] = alt[0], alt[1], "stretch"
        out.append(n)
    for g in groups(out, 0.03):
        used = set()
        for n in sorted(g, key=lambda n: -n["pitch"]):
            if n["string"] in used:
                alt = [sf for sf in alternatives(n["pitch"]) if sf[0] not in used]
                if alt:
                    s, f = min(alt, key=lambda sf: abs(sf[1] - med))
                    n["string"], n["fret"], n["moved"] = s, f, "same_string"
            used.add(n["string"])
    for n in out:
        n["t_q"] = quantize(n["t"], beats)
    return out


# --------------------------------------------------------------------------- strum decoding (audio onsets + chord shape)
def onset_features(x, sr: int = 16000, fps: float = 100.0, n_fft: int = 1024, n_bands: int = 24, fmin: float = 80.0,
                   fmax: float = 5000.0, gamma: float = 100.0, breadth_thr: float = 0.3) -> dict:
    """Broadband onset strength of a mono signal (numpy only): log-compressed STFT magnitude pooled into n_bands
    log-spaced bands, half-wave rectified frame-to-frame difference (spectral flux). Returns per-frame `env` (sum of
    band flux) and `breadth` (share of bands whose flux exceeds breadth_thr; a strummed chord excites most bands, a
    single picked note few), at `fps` frames per second (frame i = time i / fps)."""
    x = np.asarray(x, np.float32)
    hop = int(round(sr / fps))
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = np.geomspace(fmin, min(fmax, sr / 2 - 1), n_bands + 1)
    masks = [(freqs >= a) & (freqs < b) for a, b in zip(edges[:-1], edges[1:])]
    B = np.zeros((n, n_bands), np.float32)
    for c0 in range(0, n, 4096):                       # chunked: a 5-minute song is 30k frames
        idx = np.arange(n_fft)[None, :] + hop * np.arange(c0, min(n, c0 + 4096))[:, None]
        L = np.log1p(gamma * np.abs(np.fft.rfft(x[idx] * win, axis=1)))
        for j, m in enumerate(masks):
            if m.any():
                B[c0:c0 + len(idx), j] = L[:, m].mean(1)
    flux = np.maximum(0.0, np.diff(B, axis=0, prepend=B[:1]))
    # frame i covers samples [i*hop, i*hop + n_fft); a sharp onset's flux peaks where the Hann window's slope is
    # steepest, i.e. when the onset sits 3/4 into the window: shift so env[i] belongs to time i / fps
    shift = int(round((0.75 * n_fft) / hop))
    env = np.concatenate([np.zeros(shift), flux.sum(1)])
    breadth = np.concatenate([np.zeros(shift), (flux > breadth_thr).mean(1)])
    return {"env": env, "breadth": breadth, "fps": float(fps)}


def onset_peaks(env, fps: float, rel_thr: float = 0.3, min_gap: float = 0.1, norm_pct: float = 95.0):
    """Peaks of the onset envelope: local maxima >= rel_thr (env normalised by its norm_pct percentile over the
    recording), kept strongest-first with at least min_gap seconds between kept peaks.
    Returns [(t, strength, frame)] sorted by time (strength = normalised env, capped at 1.5)."""
    env = np.asarray(env, float)
    if len(env) < 3:
        return []
    pos = env[env > 0]
    scale = np.percentile(pos, norm_pct) if len(pos) else 1.0
    e = env / (scale + 1e-9)
    cand = np.where((e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:]) & (e[1:-1] >= rel_thr))[0] + 1
    gap = int(round(min_gap * fps))
    taken = []
    occupied = np.zeros(len(e), bool)
    for i in cand[np.argsort(-e[cand], kind="stable")]:
        if occupied[max(0, i - gap + 1): i + gap].any():
            continue
        occupied[i] = True
        taken.append(int(i))
    return [(i / fps, float(min(1.5, e[i])), i) for i in sorted(taken)]


def grid_position(t, beats, subdivisions: int = 4):
    """Nearest beat subdivision: (grid time, index within the beat 0..subdivisions-1)."""
    if len(beats) < 2:
        return t, 0
    i = int(np.searchsorted(beats, t, side="right")) - 1
    i = min(max(i, 0), len(beats) - 2)
    b0, b1 = beats[i], beats[i + 1]
    step = (b1 - b0) / subdivisions
    k = int(round((t - b0) / step))
    return round(float(b0 + k * step), 4), k % subdivisions


def strum_times(peaks, t0, t1, beats, breadth=None, min_breadth: float = 0.0, snap_tol: float = 0.05):
    """Strums inside [t0, t1): onset peaks (onset_peaks) whose band breadth >= min_breadth. Direction from the beat
    grid (16ths): even subdivisions (the beat, the "and") are down strums, odd ones up strums. A peak within snap_tol
    of its grid point gets display onset t_q = grid point, otherwise t_q = t (soft snapping); t stays the heard onset.
    Returns dicts {t, t_q, strength, direction}."""
    out = []
    for t, s, i in peaks:
        if not (t0 <= t < t1):
            continue
        if breadth is not None and min_breadth > 0 and breadth[min(i, len(breadth) - 1)] < min_breadth:
            continue
        q, k = grid_position(t, beats, 4)
        out.append({"t": round(float(t), 4), "t_q": q if abs(q - t) <= snap_tol else round(float(t), 4), "strength": s,
                    "direction": "down" if k % 2 == 0 else "up"})
    return out


def strum_notes(frets, capo: int, t: float, direction: str, dur: float, confidence: float, stagger: float = 0.01,
                up_strings: int = 4, t_q: float | None = None) -> list[dict]:
    """One strum of a voicing (frets low E first, capo-relative, None = string not played): the sounding strings
    low-to-high for a down strum, high-to-low (only the top `up_strings` sounding strings) for an up strum, each
    `stagger` seconds after the previous one. Notes carry source "strum"."""
    played = [(s, f + capo) for s, f in zip(LOW_FIRST, frets) if f is not None]
    if direction == "up":
        played = list(reversed(played))[:up_strings]
    out = []
    for k, (s, f) in enumerate(played):
        n = {"t": round(t + k * stagger, 4), "dur": round(max(0.02, dur - k * stagger), 4), "pitch": OPEN_MIDI[s] + f,
             "string": s, "fret": f, "confidence": round(float(confidence), 3), "source": "strum"}
        if t_q is not None:
            n["t_q"] = t_q
        out.append(n)
    return out


def merge_strums(det_notes, synth, tol: float = 0.05, det_conf: float = 0.0):
    """Detector notes override synthetic strum notes: a synthetic note with a detector note of the same pitch within
    tol seconds is replaced by that detector note (kept in place, source "detector"); other detector notes are kept
    when their confidence >= det_conf (melody / embellishment, chord tones or not). Returns notes sorted by time."""
    used = set()
    out = []
    for sn in synth:
        hit = None
        for j, d in enumerate(det_notes):
            if j not in used and d["pitch"] == sn["pitch"] and abs(d["t"] - sn["t"]) <= tol:
                hit = j
                break
        if hit is None:
            out.append(sn)
        else:
            used.add(hit)
    for j, d in enumerate(det_notes):
        if j in used or (d.get("confidence") or 0.0) >= det_conf:
            out.append({**d, "source": "detector"})
    return sorted(out, key=lambda n: (n["t"], n["pitch"]))


def strum_score(peaks, t0, t1, beats, breadth=None, min_breadth: float = 0.0, tol: float = 0.05) -> float:
    """Share of the 8th-note grid slots in [t0, t1) with an onset peak (band breadth >= min_breadth) within tol
    seconds: regular broadband onsets on the grid = strumming. Uses no detector notes."""
    if len(beats) < 2 or t1 <= t0:
        return 0.0
    slots = [g for b0, b1 in zip(beats[:-1], beats[1:]) for g in (b0, 0.5 * (b0 + b1)) if t0 - 1e-6 <= g < t1]
    if not slots:
        return 0.0
    ts = np.array([t for t, s, i in peaks
                   if breadth is None or min_breadth <= 0 or breadth[min(i, len(breadth) - 1)] >= min_breadth])
    if len(ts) == 0:
        return 0.0
    return float(np.mean([np.min(np.abs(ts - g)) <= tol for g in slots]))


# --------------------------------------------------------------------------- texture gate (strummed vs single-note)
TEXTURE_FEATS = ["ev_rate", "mean_n", "share3", "mass3", "mean_span", "pk_breadth", "pk_rate"]


def kong_events(on, fps: float = 100.0, thr: float = 0.1, tol: float = 0.03, midi_lo: int = 33, norm_pct: float | None = None):
    """Onset events from a note detector's onset probabilities (T x P, frame i = time i / fps, column j = MIDI
    midi_lo + j): every local maximum in time of a pitch's onset probability >= thr is a pitch onset; pitch onsets
    within tol seconds of an event's first onset join that event. Uses the probabilities, not decoded notes, so it
    still sees chords where a conservative note decoder keeps few notes (band-path detector on band recordings).
    norm_pct: divide the probabilities by the recording's norm_pct percentile of the per-frame maximum (capped at 1)
    first, so thr is relative to how confident the detector is on this recording (on band recordings the onset head
    peaks far lower than on the clean / band-mixed GuitarSet it was fit on).
    Returns [(t, [midi pitches])] sorted by time."""
    on = np.asarray(on, np.float32)
    if on.ndim != 2 or len(on) < 3:
        return []
    if norm_pct:
        sc = float(np.percentile(on.max(1), norm_pct))
        on = np.minimum(1.0, on / max(sc, 1e-3))
    c = on[1:-1]
    m = (c >= thr) & (c >= on[:-2]) & (c > on[2:])
    ti, pj = np.nonzero(m)
    order = np.argsort(ti, kind="stable")
    ti, pj = ti[order] + 1, pj[order]
    out = []
    t0, cur = None, []
    for t, p in zip(ti, pj):
        tt = t / fps
        if t0 is not None and tt - t0 <= tol:
            cur.append(int(p) + midi_lo)
            continue
        if cur:
            out.append((round(t0, 4), sorted(set(cur))))
        t0, cur = tt, [int(p) + midi_lo]
    if cur:
        out.append((round(t0, 4), sorted(set(cur))))
    return out


def texture_features(events, t0: float, t1: float, peaks=(), breadth=None) -> list[float]:
    """Per-window texture statistics (TEXTURE_FEATS) of [t0, t1): detector onset events (kong_events) per second, mean
    pitches per event, share of events with >= 3 pitches, share of pitch onsets that are in such events, mean pitch
    span of an event (semitones), and from the broadband onset envelope (onset_features / onset_peaks): mean band
    breadth at the onset peaks and peaks per second. A strum puts several strings into one onset across many bands;
    fingerpicking and single-note lines put one pitch per onset."""
    d = max(1e-3, t1 - t0)
    ev = [p for t, p in events if t0 <= t < t1]
    ns = np.array([len(p) for p in ev], float)
    pk = [i for t, s, i in peaks if t0 <= t < t1]
    if breadth is not None and len(pk):
        bb = np.asarray(breadth)
        pkb = float(np.mean([bb[min(i, len(bb) - 1)] for i in pk]))
    else:
        pkb = 0.0
    if not len(ns):
        return [0.0, 0.0, 0.0, 0.0, 0.0, pkb, len(pk) / d]
    return [len(ns) / d, float(ns.mean()), float(np.mean(ns >= 3)), float(ns[ns >= 3].sum() / ns.sum()),
            float(np.mean([max(p) - min(p) for p in ev])), pkb, len(pk) / d]


class LogitModel:
    """Standardised logistic regression stored as JSON: {feats, mean, std, coef, intercept, threshold, ...}."""

    def __init__(self, d: dict):
        self.d = d
        self.feats = list(d["feats"])
        self.mean = np.array(d["mean"], float)
        self.std = np.array(d["std"], float)
        self.coef = np.array(d["coef"], float)
        self.b = float(d["intercept"])
        self.thr = float(d.get("threshold", 0.5))

    def p(self, X) -> np.ndarray:
        X = (np.atleast_2d(np.asarray(X, float)) - self.mean) / self.std
        return 1 / (1 + np.exp(-(X @ self.coef + self.b)))


def audio_rhythm_p(chord_conf: float, sscore: float, coef) -> float:
    """P(rhythm) of a bar from audio evidence only: logistic on (chord-model confidence of the bar's chord, strum
    score); coef = [intercept, w_chord, w_strum] (params role_audio_coef, fit on dev material, see tuned_on)."""
    z = coef[0] + coef[1] * chord_conf + coef[2] * sscore
    return float(1 / (1 + math.exp(-z)))


# --------------------------------------------------------------------------- repeats
def bar_vectors(bars, notes, bar_dists) -> np.ndarray:
    """Per bar: the chord distribution's pitch-class profile (12) + 0.5 x duration-weighted note pitch classes (12)."""
    from . import chord_data as cd
    from . import chord_model as cm
    T = [cd.template(cm.chord_of(s)) for s in range(cm.NSTATE)]
    T = np.array(T)
    V = []
    for b, P in zip(bars, bar_dists):
        c = P @ T if P is not None else np.zeros(12)
        c = c / (np.linalg.norm(c) + 1e-9)
        h = np.zeros(12)
        for n in notes:
            if b["t"] <= n["t"] < b["t_end"]:
                h[n["pitch"] % 12] += max(0.05, n.get("dur") or 0.1) * (n.get("confidence") or 0.5)
        h = h / (np.linalg.norm(h) + 1e-9)
        V.append(np.concatenate([c, 0.5 * h]))
    V = np.array(V)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def find_sections(V: np.ndarray, lengths=(4, 8), tau: float = 0.85) -> dict:
    """Block segmentation + labels. For block length L and phase p, blocks are bars [p + jL, p + (j+1)L); score = mean
    over blocks of the best diagonal similarity with another block; the best (L, p) wins. Blocks are labelled greedily:
    a block joins the first earlier label whose first block it matches with mean diagonal similarity >= tau."""
    n = len(V)
    if n < 8:
        return {"blocks": [], "labels": [], "bar_label": [None] * n, "bar_pos": [None] * n, "L": None, "phase": None}
    S = V @ V.T

    def dsim(a, b, L):
        k = min(L, n - a, n - b)
        return float(np.mean([S[a + i, b + i] for i in range(k)])) if k > 0 else 0.0
    best = None
    for L in lengths:
        if n < 2 * L:
            continue
        for p in range(L):
            starts = list(range(p, n - L + 1, L))
            if len(starts) < 2:
                continue
            sc = np.mean([max(dsim(a, b, L) for b in starts if b != a) for a in starts])
            if best is None or sc > best[0] + 1e-9:
                best = (sc, L, p, starts)
    if best is None:
        return {"blocks": [], "labels": [], "bar_label": [None] * n, "bar_pos": [None] * n, "L": None, "phase": None}
    _, L, p, starts = best
    blocks = ([(0, p)] if p > 0 else []) + [(a, min(n, a + L)) for a in starts]
    if blocks[-1][1] < n:
        blocks.append((blocks[-1][1], n))
    reps, labels = [], []
    for a, b in blocks:
        lab = None
        if b - a == L:
            for li, (ra, rb) in enumerate(reps):
                if rb - ra == L and dsim(a, ra, L) >= tau:
                    lab = li
                    break
        if lab is None:
            reps.append((a, b))
            lab = len(reps) - 1
        labels.append(lab)
    bar_label, bar_pos = [None] * n, [None] * n
    for (a, b), lab in zip(blocks, labels):
        for i in range(a, b):
            bar_label[i], bar_pos[i] = lab, i - a
    return {"blocks": blocks, "labels": labels, "bar_label": bar_label, "bar_pos": bar_pos, "L": L, "phase": p,
            "score": round(float(best[0]), 4)}


def letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def section_rows(bars, sec, merge: bool = False) -> list[dict]:
    """One row per block; merge=True joins consecutive blocks with the same label into one section (A A B -> A B)."""
    blocks, labels = list(sec["blocks"]), list(sec["labels"])
    if merge and blocks:
        mb, ml = [blocks[0]], [labels[0]]
        for (a, b), lab in zip(blocks[1:], labels[1:]):
            if lab == ml[-1]:
                mb[-1] = (mb[-1][0], b)
            else:
                mb.append((a, b))
                ml.append(lab)
        blocks, labels = mb, ml
    out = []
    counts = Counter()
    for (a, b), lab in zip(blocks, labels):
        counts[lab] += 1
    seen = Counter()
    for (a, b), lab in zip(blocks, labels):
        seen[lab] += 1
        out.append({"t": bars[a]["t"], "t_end": bars[b - 1]["t_end"], "bar_start": a, "bar_end": b, "label": letter(lab),
                    "occurrence": seen[lab], "repeats": counts[lab]})
    return out


def pooled_obs(beat_obs: np.ndarray, beat_bar: list[int], beat_pos: list[int], sec: dict, w: float = 0.5) -> np.ndarray:
    """Beat observation pooled across repeats: (1 - w) x own + w x mean of the same beat (bar position, beat in bar) in
    every block with the same label (only labels that repeat)."""
    out = beat_obs.copy()
    key = {}
    for i, (b, k) in enumerate(zip(beat_bar, beat_pos)):
        if b is None or b < 0 or sec["bar_label"][b] is None:
            continue
        key.setdefault((sec["bar_label"][b], sec["bar_pos"][b], k), []).append(i)
    for idx in key.values():
        if len(idx) < 2:
            continue
        m = beat_obs[idx].mean(0)
        for i in idx:
            out[i] = (1 - w) * beat_obs[i] + w * m
    return out


def load_aux(model_dir) -> dict:
    """Optional audio models next to the role/shape models: the strum-vs-single-note texture gate (gate.json) and the
    band-path role model (role_band.json), both LogitModel (scripts/fit_gate.py). Missing files -> None."""
    d = Path(model_dir)
    return {k: LogitModel(json.loads((d / f"{k}.json").read_text())) if (d / f"{k}.json").exists() else None
            for k in ("gate", "role_band")}


def load_models(model_dir) -> tuple[RoleModel | None, ShapeModel | None, dict]:
    d = Path(model_dir)
    role = RoleModel(json.loads((d / "role.json").read_text())) if (d / "role.json").exists() else None
    shape = ShapeModel(json.loads((d / "shapes.json").read_text())) if (d / "shapes.json").exists() else None
    params = json.loads((d / "params.json").read_text()) if (d / "params.json").exists() else {}
    return role, shape, params


# --------------------------------------------------------------------------- the stage
DEFAULT_PARAMS = {"lead_conf_thr": 0.0, "fold": "strict", "no_shape": "drop", "pool_weight": 0.5, "section_tau": 0.85, "role_switch_cost": 1.5,
                  "section_lengths": [4, 8], "section_merge": False,
                  # shape selection (scripts/tune_shapes.py); these defaults are the round-3 behaviour
                  "shape_parts": False, "shape_lead": False, "shape_alt": [], "shape_alt_pen": 1.0,
                  "shape_w_un": 0.0, "shape_w_mis": 0.0, "shape_w_pos": 0.0, "shape_capo_ev": 0.0, "shape_capo_margin": 3.0,
                  # capo: "names" (ShapeModel.choose_capo, rounds 1-4), "zero", or "evidence" (tutortab.capo)
                  "capo_mode": "names", "capo_params": None,
                  # Audio-evidence role fix and strum decoding. Both need build(onset=...) (onset_features of the detector's
                  # input audio); without onset data they are inert. Kill switches: role_audio / strum_decode = False.
                  # Tuned by scripts/tune_strum.py on DEV material only (GuitarSet player 04 comp/solo + the 5 GZ2H dev
                  # lessons of tune_arrange.py; results/strum-tune.json): strum_rel_thr / strum_min_gap / strum_min_breadth
                  # (strum-onset F1 vs GuitarSet-04 comp annotations), role_audio_coef and role_sparse_nps (balanced
                  # role accuracy, dense + simulated-sparse detector notes). Other strum_* values are fixed a priori.
                  # role_audio: bars with < role_sparse_nps detected notes/s get p_lead = 1 - audio_rhythm_p(chord conf,
                  # strum score) instead of the role model's (note-statistics) p_lead.
                  "role_audio": True, "role_sparse_nps": 3.0, "role_audio_coef": [-2.2563, 11.1985, -0.3704],
                  # strum_decode: rhythm bars with a voicing and strum_score >= strum_bar_min get one voicing strum per
                  # onset peak (notes with source "strum"); detector notes override coinciding synthetic notes.
                  "strum_decode": False, "strum_rel_thr": 0.6, "strum_min_gap": 0.25, "strum_min_breadth": 0.5,
                  "strum_snap_tol": 0.05, "strum_stagger": 0.01, "strum_up_strings": 4, "strum_tol": 0.05,
                  "strum_det_conf": 0.0, "strum_max_dur": 1.0, "strum_bar_min": 0.25,
                  # strum_gate: strum decoding fires only on bars the texture gate (gate.json, scripts/fit_gate.py; needs
                  # the detector's onset probabilities in onset["kong_on"]) calls strummed: p_strum >= the gate's
                  # threshold. Without gate or probabilities, strum decoding does not fire at all.
                  "strum_gate": True,
                  # role_band: on band-routed recordings (build(band=True)), every bar's p_lead comes from the band-path
                  # role model (role_band.json; texture + register of the detector's onset probabilities, fit on GuitarSet
                  # comp/solo mixed over train-side backing) instead of the role model + role_audio.
                  "role_band": False}


def beat_rows(post: dict, beats: list[float], duration: float):
    """Chord log-likelihood (n_beats, NSTATE) and bass log-probs (n_beats, 13) for the segment starting at each beat
    (frame log-posteriors averaged over [beat_i, beat_i+1); the last beat runs to the end of the audio)."""
    from . import chord_data as cd
    from . import chord_model as cm
    T = len(post["root"])
    rows = {k: [] for k in post}
    edges = list(beats) + [max(duration, beats[-1] + 0.1)]
    for a, b in zip(edges[:-1], edges[1:]):
        i0 = min(int(round(a * cd.FPS)), T - 1)
        i1 = min(max(int(round(b * cd.FPS)), i0 + 1), T)
        for k in post:
            rows[k].append(post[k][i0:i1].mean(0))
    pooled = {k: np.array(v) for k, v in rows.items()}
    return cm.chord_loglik(pooled), pooled["bass"]


def softmax_rows(S):
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)


def decode_chords(S, bar_start_beats: set, chord_params: dict, prior):
    from . import chord_model as cm
    n = len(S)
    pc = np.array([chord_params["p_change_bar"] if i in bar_start_beats else chord_params["p_change_beat"] for i in range(n)])
    return cm.viterbi(S * chord_params.get("obs_scale", 1.0), pc, prior)


def build(raw_notes, beats, dact, duration, post, *, role: RoleModel | None, shape: ShapeModel | None, params: dict,
          chord_params: dict, prior, meter_params: dict | None = None, extra=None, onset: dict | None = None,
          gate: LogitModel | None = None, role_band: LogitModel | None = None, band: bool = False) -> dict:
    """The whole arrangement for one recording (see the module docstring). Returns a dict merged into the output.
    onset: onset_features() of the note detector's input audio, optionally with the detector's onset probabilities
    (kong_on: T x P, kong_fps, kong_midi_lo); used by role_audio, strum_decode, the texture gate and role_band only.
    gate / role_band: load_aux() models; band: the recording was routed down the band path."""
    from . import chord_model as cm
    from . import meter
    p = {**DEFAULT_PARAMS, **(params or {})}
    info = {"version": VERSION, "params": p}
    if len(beats) < 4:
        return {"bars": [], "sections": [], "chords": [], "notes": [], "info": {**info, "skipped": "fewer than 4 beats"}}
    S, Lb = beat_rows(post, beats, duration)
    w = float(chord_params.get("w_fuse", 0.0))
    if extra is not None and w > 0:     # decode-time fusion with the template HMM (weight tuned on dev)
        T = len(post["root"])
        ex = extra[:T] if len(extra) >= T else np.pad(extra, ((0, T - len(extra)), (0, 0)), mode="edge")
        edges = list(beats) + [max(duration, beats[-1] + 0.1)]
        from . import chord_data as _cd
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            i0 = min(int(round(a * _cd.FPS)), T - 1)
            i1 = min(max(int(round(b * _cd.FPS)), i0 + 1), T)
            rows.append(ex[i0:i1].mean(0))
        S = cm.fuse_loglik(S, np.array(rows), w)
    P = softmax_rows(S)
    # bars: meter model, downbeat phase chosen jointly with chord-change evidence
    st, ms = meter.decode(np.asarray(dact), meter.change_scores(P, len(beats)), meter_params)
    bars = meter.bars_from_starts(beats, st, ms)
    starts = {b["beat_index"] for b in bars}
    path0 = decode_chords(S, starts, chord_params, prior)
    beat_bar, beat_pos = [], []
    for bi, b in enumerate(bars):
        for k in range(b["beats"]):
            beat_bar.append(bi)
            beat_pos.append(k)
    bar_dists = [P[b["beat_index"]: b["beat_index"] + b["beats"]].mean(0) for b in bars]
    V = bar_vectors(bars, raw_notes, bar_dists)
    sec = find_sections(V, lengths=tuple(p["section_lengths"]), tau=p["section_tau"])
    path = path0
    if sec["L"] and p["pool_weight"] > 0:
        S2 = pooled_obs(S, beat_bar, beat_pos, sec, p["pool_weight"])
        path = decode_chords(S2, starts, chord_params, prior)
        P2 = softmax_rows(S2)
    else:
        P2 = P
    info["pooling_changed_beats"] = int(np.sum(path != path0))
    # chord spans per beat run
    chords = []
    for i, s in enumerate(path):
        t0 = beats[i]
        t1 = beats[i + 1] if i + 1 < len(beats) else bars[-1]["t_end"]
        ch = cm.chord_of(int(s))
        if chords and chords[-1]["_s"] == s:
            chords[-1]["t_end"] = round(t1, 4)
            chords[-1]["_p"].append(P2[i, s])
            chords[-1]["_i"].append(i)
        else:
            chords.append({"t": round(t0, 4), "t_end": round(t1, 4), "_s": int(s), "_p": [P2[i, s]], "_i": [i], "_ch": ch})
    for c in chords:
        ch = c["_ch"]
        if ch[0] is not None:
            pb = np.exp(Lb[c["_i"]]).mean(0)
            bp = int(np.argmax(pb[:12]))
            if pb[bp] > chord_params.get("bass_thr", 0.5) and bp != ch[0] and bp in cv.pcs(ch):
                ch = (ch[0], ch[1], bp)
        c["_ch"] = ch
        c["name"] = cv.display(ch)
        c["confidence"] = round(float(np.mean(c["_p"])), 3)
    beat_chord = [None] * len(beats)
    for c in chords:
        for i in c["_i"]:
            beat_chord[i] = c
    # per-bar chord (the chord covering most beats; a second chord with >= 2 beats is listed too)
    bar_ch = []
    for b in bars:
        cs = [beat_chord[i] for i in range(b["beat_index"], b["beat_index"] + b["beats"])]
        cnt = Counter(id(c) for c in cs)
        main = max(cs, key=lambda c: (cnt[id(c)], -c["t"]))
        uniq = list({id(c): c for c in cs}.values())
        bar_ch.append((main, [c for c in uniq if cnt[id(c)] >= 2]))
    # audio onsets (detector input): strum peaks for the role fix and strum decoding
    use_onset = onset is not None and (p["role_audio"] or p["strum_decode"])
    peaks, brd, sscores = [], None, [0.0] * len(bars)
    if use_onset:
        peaks = onset_peaks(onset["env"], onset["fps"], p["strum_rel_thr"], p["strum_min_gap"])
        brd = onset.get("breadth")
        sscores = [strum_score(peaks, b["t"], b["t_end"], beats, brd, p["strum_min_breadth"]) for b in bars]
    # texture gate (strummed vs single notes) and band-path role, from the detector's onset probabilities
    kon = onset.get("kong_on") if onset is not None else None
    p_strum = None
    rb_p = None

    def tex(model):
        evs = kong_events(kon, float(onset.get("kong_fps", 100.0)), float(model.d.get("ev_thr", 0.1)),
                          float(model.d.get("ev_tol", 0.03)), int(onset.get("kong_midi_lo", 33)), model.d.get("ev_norm_pct"))
        pk = onset_peaks(onset["env"], onset["fps"], float(model.d.get("peak_rel_thr", 0.3)),
                         float(model.d.get("peak_min_gap", 0.05)))
        X = []
        for b in bars:
            f = texture_features(evs, b["t"], b["t_end"], pk, onset.get("breadth"))
            if len(model.feats) > len(TEXTURE_FEATS):
                ps = [q for t, pp in evs if b["t"] <= t < b["t_end"] for q in pp]
                f += [float(np.mean(ps) - 60) / 12, float(np.mean(np.array(ps) < 52))] if ps else [0.0, 0.0]
            X.append(f)
        return model.p(np.array(X)) if X else np.zeros(0)
    if kon is not None and gate is not None and p["strum_decode"] and p["strum_gate"]:
        p_strum = tex(gate)
        info["gate_strummed_bars"] = int(np.sum(p_strum >= gate.thr))
    if kon is not None and role_band is not None and band and p["role_band"]:
        rb_p = tex(role_band)
    # roles
    feats = [role_features(raw_notes, b["t"], b["t_end"]) for b in bars]
    if rb_p is not None:
        pl = np.asarray(rb_p, float)
        roles = smooth_roles(pl, role_band.thr, p["role_switch_cost"])
        info["role_source"] = "role_band"
    elif role is not None:
        pl = role.p_lead(feats)
        if use_onset and p["role_audio"]:
            pl = np.array(pl, float)
            n_audio = 0
            for bi, ((main, _), f) in enumerate(zip(bar_ch, feats)):
                if f[0] < p["role_sparse_nps"]:          # too few detected notes for the role model to call
                    cc = main["confidence"] if main["_ch"][0] is not None else 0.0
                    pl[bi] = 1.0 - audio_rhythm_p(cc, sscores[bi], p["role_audio_coef"])
                    n_audio += 1
            info["role_audio_bars"] = n_audio
        roles = smooth_roles(pl, role.thr, p["role_switch_cost"])
    else:
        pl = np.zeros(len(bars))
        roles = ["rhythm"] * len(bars)
    rhythm_chords = [m["_ch"] for (m, _), r in zip(bar_ch, roles) if r == "rhythm" and m["_ch"][0] is not None]
    # chord spans that get a shape: the bar's main chord, or (shape_parts) every chord of the bar with >= 2 beats;
    # rhythm bars, plus lead bars when shape_lead. With shape evidence, the notes heard in each span weigh the voicing.
    sp = {k[6:]: v for k, v in p.items() if k.startswith("shape_") and k not in ("shape_parts", "shape_lead", "shape_capo_ev", "shape_capo_margin")}
    use_ev = any(sp.get(k) for k in ("w_un", "w_mis", "w_pos"))
    items = []          # (bar index, chord span, t0, t1)
    for bi, (b, (main, both), r) in enumerate(zip(bars, bar_ch, roles)):
        if not (r == "rhythm" or p["shape_lead"]):
            continue
        parts = sorted(both, key=lambda c: c["t"]) if (p["shape_parts"] and len(both) > 1) else [main]
        for c in parts:
            if c["_ch"][0] is None:
                continue
            t0, t1 = (b["t"], b["t_end"]) if len(parts) == 1 else (max(b["t"], c["t"]), min(b["t_end"], c["t_end"]))
            items.append((bi, c, t0, t1))
    evidence = [[n for n in raw_notes if t0 <= n["t"] < t1] for _, _, t0, t1 in items] if use_ev else None
    capo = 0
    if p.get("capo_mode") == "evidence":          # round 5: one decision per recording from the notes (tutortab.capo)
        from . import capo as capo_ev
        capo = capo_ev.choose(capo_ev.capo_features(raw_notes), p.get("capo_params"))
    elif p.get("capo_mode") == "zero":
        capo = 0
    elif shape is not None:
        capo = shape.choose_capo(rhythm_chords)
        if use_ev and p.get("shape_capo_ev", 0) > 0 and items:
            capo = shape.choose_capo_ev([c["_ch"] for _, c, _, _ in items], evidence, sp, rhythm_chords,
                                        float(p["shape_capo_ev"]), float(p.get("shape_capo_margin", 3.0)))
    info["capo"] = capo
    written = [cv.transpose(c["_ch"], -capo) for _, c, _, _ in items]
    chosen = shape.choose(written, evidence, sp, capo) if (shape is not None and items) else [None] * len(items)
    part_shape = {(bi, id(c)): sh for (bi, c, _, _), sh in zip(items, chosen)}
    shapes = [part_shape.get((bi, id(m))) for bi, (m, _) in enumerate(bar_ch)]
    # notes
    clean = []
    if bars:
        pre = [n for n in raw_notes if n["t"] < bars[0]["t"]]
        if pre:
            for n in clean_lead(pre, beats, p["lead_conf_thr"]):
                n = {k: n[k] for k in ("t", "dur", "pitch", "string", "fret", "confidence") if k in n}
                n["t_q"] = quantize(n["t"], beats)
                n["role"] = "lead"
                if use_onset and p["strum_decode"]:
                    n["source"] = "detector"
                clean.append(n)
    out_bars = []
    for bi, (b, (main, both), r, sh) in enumerate(zip(bars, bar_ch, roles, shapes)):
        ns = [n for n in raw_notes if b["t"] <= n["t"] < b["t_end"]]
        strums = []
        n_strum = 0
        if r == "rhythm" and sh is not None:
            kept = fold_notes(ns, sh["frets"], capo, p["fold"], main["_ch"])
            st = strum_times(peaks, b["t"], b["t_end"], beats, brd, p["strum_min_breadth"], p["strum_snap_tol"]) \
                if (use_onset and p["strum_decode"] and sscores[bi] >= p["strum_bar_min"]
                    and (not p["strum_gate"] or (p_strum is not None and p_strum[bi] >= gate.thr))) else []
            if st:
                cc = float(main["confidence"])
                synth = []
                for k, s_ in enumerate(st):
                    nxt = st[k + 1]["t"] if k + 1 < len(st) else b["t_end"]
                    synth += strum_notes(sh["frets"], capo, s_["t"], s_["direction"], min(p["strum_max_dur"], nxt - s_["t"]),
                                         min(1.0, s_["strength"]) * cc, p["strum_stagger"], p["strum_up_strings"], s_["t_q"])
                kept = merge_strums(kept, synth, p["strum_tol"], p["strum_det_conf"])
                n_strum = sum(n.get("source") == "strum" for n in kept)
                strums += [s_["t_q"] for s_ in st]
            else:
                for g in groups(kept):
                    if len(g) >= 2:
                        strums.append(quantize(g[0]["t"], beats))
        elif r == "lead" or p["no_shape"] == "keep":   # lead bars; rhythm bars without a chord shape (N) if "keep"
            kept = clean_lead(ns, beats, p["lead_conf_thr"])
        else:
            kept = []
        for n in kept:
            src = n.get("source")
            tq = n.get("t_q") if src == "strum" else None
            n = {k: n[k] for k in ("t", "dur", "pitch", "string", "fret", "confidence") if k in n}
            n["t_q"] = tq if tq is not None else quantize(n["t"], beats)
            n["role"] = r
            if use_onset and p["strum_decode"]:
                n["source"] = src or "detector"
            clean.append(n)
        ch = main["_ch"]
        chord = None

        def shape_fields(c, s_):
            nm = cv.display(s_["shape_chord"]) if s_ and s_.get("shape_chord") else cv.display(cv.transpose(c["_ch"], -capo))
            return {"shape_name": nm, "capo": capo, "frets": s_["frets"] if s_ else None,
                    "shape_source": s_["source"] if s_ else None}
        if ch[0] is not None:
            chord = {"name": main["name"], **shape_fields(main, sh), "confidence": main["confidence"]}
        row = {"t": b["t"], "t_end": b["t_end"], "beats": b["beats"], "meter": b["meter"], "role": r,
               "p_lead": round(float(pl[bi]), 3), "section": letter(sec["bar_label"][bi]) if sec["bar_label"][bi] is not None else None,
               "chord": chord}
        if len(both) > 1:
            row["chords"] = []
            for c in both:
                x = {"t": c["t"], "name": c["name"]}
                ps = part_shape.get((bi, id(c)))
                if ps is not None and c is not main:
                    x.update(shape_fields(c, ps))
                row["chords"].append(x)
        if strums:
            row["strums"] = sorted(set(strums))
        if use_onset:
            row["strum_score"] = round(sscores[bi], 3)
            if p_strum is not None:
                row["p_strum"] = round(float(p_strum[bi]), 3)
            if n_strum:
                row["strum_notes"] = n_strum
        out_bars.append(row)
    clean.sort(key=lambda n: (n["t"], n["pitch"]))
    info["sections"] = {"L": sec["L"], "phase": sec["phase"], "score": sec.get("score"), "labels": len(set(sec["labels"]))}
    info["roles"] = dict(Counter(roles))
    return {"bars": out_bars, "sections": section_rows(bars, sec, p["section_merge"]) if sec["L"] else [],
            "chords": [{"t": c["t"], "t_end": c["t_end"], "name": c["name"], "confidence": c["confidence"], "source": "chord_model"}
                       for c in chords],
            "notes": clean, "info": info, "_path0": path0, "_path": path}
