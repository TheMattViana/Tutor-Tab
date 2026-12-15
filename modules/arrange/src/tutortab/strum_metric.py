"""Label-free strum metric: does a note detector hear the chords the chord model hears?

No ground truth exists for commercial band recordings, so this measures agreement between two independent models:
the trained chord model (per-bar chord + confidence) and a note detector's frame probabilities (T x P, 100 fps).

Per frame inside a chord-bearing bar (a bar whose chord-model chord is not N, optionally above a confidence floor):
  coverage      fraction of the chord's pitch classes with frame probability > thr on at least one MIDI pitch of
                that class                                            (recall-flavoured: are the chord tones there?)
  non-chord     the same fraction over the 12 - k pitch classes NOT in the chord      (precision-flavoured control:
                a detector that fires everywhere scores high on both, so the metric cannot be gamed by firing
                everything; we report coverage - non_chord and coverage / non_chord)
  polyphony     number of MIDI pitches above thr (mean frame polyphony)
Averages are frame-weighted over all chord-bearing frames of a recording. Decoded-note statistics over the same bars:
notes per second, the share of 40 ms onset groups with >= 3 notes (strummed chords show up as large groups), and the
note-level coverage / non-chord control (note_coverage; at the detector's own operating point, comparable across
checkpoints whose frame probabilities are calibrated very differently: some saturate above 0.5 almost everywhere).

Why chord-bearing bars and not role == rhythm bars as the denominator: the role tagger (tutortab.arrange.RoleModel)
uses detected-note statistics as features, so on recordings where the detector is sparse it tags every bar "lead";
using its output as the denominator would make the metric depend on the very failure it is meant to measure.
"""
from __future__ import annotations

import numpy as np

from . import chord_vocab as cv
from .arrange import groups

FPS = 100.0
MIDI_LO = 33


def pc_masks(n_pitch: int, midi_lo: int = MIDI_LO) -> np.ndarray:
    """(12, P) boolean: column j belongs to pitch class k."""
    pcs = (np.arange(n_pitch) + midi_lo) % 12
    return np.stack([pcs == k for k in range(12)])


def frame_stats(fr: np.ndarray, chord_pcs, thr: float, midi_lo: int = MIDI_LO) -> dict:
    """Per-frame coverage, non-chord coverage and polyphony for frames fr (F x P) under one chord."""
    fr = np.asarray(fr)
    act = fr > thr                                           # F x P
    M = pc_masks(fr.shape[1], midi_lo)                       # 12 x P
    pc_act = (act[:, None, :] & M[None]).any(-1)             # F x 12
    ch = np.zeros(12, bool)
    ch[list(chord_pcs)] = True
    cov = pc_act[:, ch].mean(1) if ch.any() else np.zeros(len(fr))
    non = pc_act[:, ~ch].mean(1) if (~ch).any() else np.zeros(len(fr))
    return {"coverage": cov, "non_chord": non, "polyphony": act.sum(1).astype(float)}


def chord_bars(bars: list[dict], conf_floor: float = 0.0) -> list[tuple[float, float, set]]:
    """(t0, t1, chord pitch classes) for bars with a non-N chord whose confidence >= conf_floor."""
    out = []
    for b in bars:
        c = b.get("chord")
        if not c or c.get("name") is None:
            continue
        if (c.get("confidence") or 0.0) < conf_floor:
            continue
        ch = cv.parse_name(c["name"])
        if ch is None or ch[0] is None:
            continue
        out.append((float(b["t"]), float(b["t_end"]), cv.pcs(ch)))
    return out


def note_stats(notes: list[dict], spans) -> dict:
    """Decoded notes inside the spans: notes per second and share of 40 ms onset groups with >= 3 notes."""
    dur = sum(t1 - t0 for t0, t1, _ in spans)
    ns = [n for n in notes if any(t0 <= n["t"] < t1 for t0, t1, _ in spans)]
    g = groups(ns, 0.04)
    return {"notes": len(ns), "notes_per_s": len(ns) / dur if dur > 0 else 0.0,
            "groups": len(g), "share_groups3": float(np.mean([len(x) >= 3 for x in g])) if g else 0.0,
            "mean_group": float(np.mean([len(x) for x in g])) if g else 0.0}


def note_coverage(notes: list[dict], spans) -> dict:
    """Decoded-note version of coverage (at the detector's own operating point, so comparable across checkpoints whose
    frame probabilities are calibrated differently): per chord-bearing bar, the share of the chord's pitch classes
    among the bar's decoded notes (note_cov) and the share of the other pitch classes (note_non); duration-weighted
    over bars. chord_tone_share = share of the bars' notes that are chord tones (chance ~ k/12)."""
    covs, nons, ws, tones, total = [], [], [], 0, 0
    for t0, t1, pcs in spans:
        got = {n["pitch"] % 12 for n in notes if t0 <= n["t"] < t1}
        nb = sum(1 for n in notes if t0 <= n["t"] < t1)
        tones += sum(1 for n in notes if t0 <= n["t"] < t1 and n["pitch"] % 12 in pcs)
        total += nb
        covs.append(len(got & pcs) / len(pcs) if pcs else 0.0)
        nons.append(len(got - pcs) / (12 - len(pcs)) if len(pcs) < 12 else 0.0)
        ws.append(t1 - t0)
    w = np.asarray(ws, float)
    if not len(w) or w.sum() <= 0:
        return {"note_cov": 0.0, "note_non": 0.0, "note_diff": 0.0, "chord_tone_share": 0.0}
    c, nn = float(np.average(covs, weights=w)), float(np.average(nons, weights=w))
    return {"note_cov": c, "note_non": nn, "note_diff": c - nn, "chord_tone_share": tones / total if total else 0.0}


def recording_metric(fr: np.ndarray, notes: list[dict], bars: list[dict], thrs=(0.2, 0.5), conf_floor: float = 0.0,
                     fps: float = FPS, midi_lo: int = MIDI_LO) -> dict:
    """The metric for one recording (see module docstring). Frame-weighted over chord-bearing bars."""
    spans = chord_bars(bars, conf_floor)
    res = {"bars": len(spans), "seconds": round(sum(t1 - t0 for t0, t1, _ in spans), 2)}
    T = len(fr)
    for thr in thrs:
        acc = {"coverage": [], "non_chord": [], "polyphony": []}
        for t0, t1, pcs in spans:
            i0, i1 = int(round(t0 * fps)), min(T, int(round(t1 * fps)))
            if i1 <= i0:
                continue
            s = frame_stats(fr[i0:i1], pcs, thr, midi_lo)
            for k in acc:
                acc[k].append(s[k])
        v = {k: float(np.concatenate(x).mean()) if x else 0.0 for k, x in acc.items()}
        v["diff"] = v["coverage"] - v["non_chord"]
        v["ratio"] = v["coverage"] / v["non_chord"] if v["non_chord"] > 0 else None
        res[f"thr{thr:g}"] = {k: (round(x, 4) if x is not None else None) for k, x in v.items()}
    res.update({k: round(v, 4) if isinstance(v, float) else v for k, v in note_stats(notes, spans).items()})
    res.update({k: round(v, 4) for k, v in note_coverage(notes, spans).items()})
    return res


def bootstrap_mean(values, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval over songs."""
    x = np.asarray(values, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
