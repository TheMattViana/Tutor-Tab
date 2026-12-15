"""Note-level cleaning of on-screen tab labels against the audio (round 3 of the listening model).

Channel-agnostic and detector-free: it uses only the audio (pitch-specific STFT onset novelty and harmonic
salience from listen_data.onset_novelty's front end), never Basic Pitch or any listening model, so cleaned references
favour no detector.

Per run of labeled notes (already shifted by the per-video offset):
  1. run offset d0: the shift in +-RUN_MAX_S that maximises the summed (clipped) onset z-score of the labeled pitches;
  2. local time warp: each note's nearest clear onset of its pitch within +-LOCAL_S of t + d0 gives a raw offset;
     the note's offset is the median raw offset of its +-WARP_K neighbours (d0 if fewer than 3), and the warped
     times are made monotonic (cumulative max) so the label order is kept;
  3. snap: the label moves to the clear onset of its pitch within +-SNAP_S of its warped time with the best
     z - SNAP_COST * distance, if any;
  4. keep/drop: evidence = harmonic salience of the pitch (long-window STFT, relative to the frame) in the 190 ms
     after the aligned time (onset novelty separated true from wrong pitches poorly on GuitarSet, AUC 0.56 vs 0.83). The same steps
     run on every label moved by a tritone (null: labels that are certainly wrong, same times, same audio); a label
     is kept when its evidence exceeds the null's KEEP_Q quantile in that video (per-video calibration).
KEEP_Q was fixed on GuitarSet non-test players with synthetic corruption (scripts/listen_clean.py calibrate), before
any lesson test video was cleaned.
"""
from __future__ import annotations

import numpy as np

from . import listen_data as ld

RUN_MAX_S = 1.5
LOCAL_S = 0.15
SNAP_S = 0.15
SNAP_COST = 20.0     # z units per second of distance from the warped time when choosing the snap peak
WARP_K = 6
RUN_COST = 3.0     # z units per note per second of run offset: prior towards small run offsets (repeated strums are periodic; chosen on GuitarSet players 00-03: in-50ms .39 -> .66)
Z_CLEAR = 2.0
Z_CLIP = 6.0
SAL_NFFT = 4096       # 256 ms: resolves semitones down to about MIDI 40 with harmonics
SAL_WIN_S = 0.19      # evidence: mean salience over the 190 ms after the aligned onset
KEEP_Q = 0.90          # chosen by scripts/listen_clean.py calibrate (Youden J on GuitarSet players 00-03)


def features(x: np.ndarray, spans=None) -> dict:
    """Onset novelty z (T, P; z-scored per pitch with median/MAD over frames inside `spans`, whole file if None) and
    harmonic salience (T, P; see salience) on the model's frame grid."""
    from scipy.signal import stft
    _, _, Z = stft(x, fs=ld.SR, window="hann", nperseg=ld.NOV_NFFT, noverlap=ld.NOV_NFFT - ld.HOP, boundary="even",
                   padded=True)
    L = np.log(np.abs(Z).T + 1e-6)
    d = np.maximum(0.0, np.diff(L, axis=0, prepend=L[:1]))
    T, B = d.shape
    hz = ld.SR / ld.NOV_NFFT
    nov = np.zeros((T, ld.N_PITCH), np.float32)
    for i in range(ld.N_PITCH):
        f0 = 440.0 * 2 ** ((ld.MIDI_LO + i - 69) / 12)
        bins = sorted({k for h in range(1, 5) for c in [int(round(h * f0 / hz))] for k in (c - 1, c, c + 1) if 0 < k < B})
        nov[:, i] = d[:, bins].sum(1)
    sal = salience(x)
    n = len(x) // ld.HOP + 1
    nov, sal = nov[:n], sal[:n]
    inside = np.zeros(len(nov), bool)
    for a, b in (spans or [[0.0, len(x) / ld.SR]]):
        inside[max(0, ld.frame_of(a)): min(len(nov), ld.frame_of(b) + 1)] = True
    if not inside.any():
        inside[:] = True

    def z(M):
        med = np.median(M[inside], axis=0)
        mad = 1.4826 * np.median(np.abs(M[inside] - med), axis=0) + 1e-6
        return ((M - med) / mad).astype(np.float32)
    return {"nov": z(nov), "sal": sal}


def salience(x: np.ndarray, nfft: int = SAL_NFFT, n_harm: int = 6) -> np.ndarray:
    """Harmonic salience (T, P): log of the weighted (0.8^(h-1)) sum over harmonics 1..n_harm of the STFT peak
    magnitude (+-1 bin) at h * f0, from a long window (SAL_NFFT samples, so low semitones are resolved), minus the
    frame's median over pitches."""
    from scipy.signal import stft
    _, _, Z = stft(x, fs=ld.SR, window="hann", nperseg=nfft, noverlap=nfft - ld.HOP, boundary="even", padded=True)
    A = np.abs(Z).T
    hz = ld.SR / nfft
    T, B = A.shape
    out = np.zeros((T, ld.N_PITCH), np.float32)
    for i in range(ld.N_PITCH):
        f0 = 440.0 * 2 ** ((ld.MIDI_LO + i - 69) / 12)
        acc = np.zeros(T, np.float32)
        for h in range(1, n_harm + 1):
            k = int(round(h * f0 / hz))
            if k + 1 < B:
                acc += A[:, max(0, k - 1): k + 2].max(1) * (0.8 ** (h - 1))
        out[:, i] = np.log(acc + 1e-6)
    return out - np.median(out, axis=1, keepdims=True)


def _peaks(col: np.ndarray, lo: int, hi: int):
    """Local maxima (frame, z) of a novelty column within [lo, hi) above Z_CLEAR."""
    seg = col[lo:hi]
    if len(seg) < 3:
        return []
    k = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:]) & (seg[1:-1] > Z_CLEAR))[0] + 1
    return [(lo + int(j), float(seg[j])) for j in k]


def _align(notes, F, run_ids):
    nov = F["nov"]
    T = len(nov)
    fps = ld.FPS
    out = [None] * len(notes)
    by = {}
    for i, r in enumerate(run_ids):
        by.setdefault(r, []).append(i)
    for r, idx in by.items():
        ps = [notes[i]["pitch"] - ld.MIDI_LO for i in idx]
        fr = [ld.frame_of(notes[i]["t"]) for i in idx]
        ok = [k for k, p in enumerate(ps) if 0 <= p < ld.N_PITCH]
        # 1. run offset
        best, d0 = -1e9, 0
        m = int(RUN_MAX_S * fps)
        for d in range(-m, m + 1):
            s = 0.0
            for k in ok:
                c = fr[k] + d
                if 0 <= c < T:
                    s += min(Z_CLIP, float(nov[max(0, c - 1): c + 2, ps[k]].max()))
            s -= RUN_COST * len(ok) * abs(d) / fps
            if s > best + 1e-9 or (abs(s - best) <= 1e-9 and abs(d) < abs(d0)):
                best, d0 = s, d
        # 2. raw local offsets
        w = int(LOCAL_S * fps)
        raw = [None] * len(idx)
        for k in ok:
            c = fr[k] + d0
            pk = _peaks(nov[:, ps[k]], max(0, c - w - 1), min(T, c + w + 2))
            if pk:
                j = min(pk, key=lambda q: (abs(q[0] - c), -q[1]))[0]
                raw[k] = j - fr[k]
        loc = []
        for k in range(len(idx)):
            nb = [raw[j] for j in range(max(0, k - WARP_K), min(len(idx), k + WARP_K + 1)) if raw[j] is not None]
            loc.append(float(np.median(nb)) if len(nb) >= 3 else float(d0))
        base = np.maximum.accumulate(np.array([fr[k] + loc[k] for k in range(len(idx))]))
        # 3. snap
        sw = int(round(SNAP_S * fps))
        for k, i in enumerate(idx):
            b = int(round(base[k]))
            t_al, snapped = b, False
            if k in ok:
                pk = _peaks(nov[:, ps[k]], max(0, b - sw - 1), min(T, b + sw + 2))
                if pk:
                    t_al, snapped = max(pk, key=lambda q: min(Z_CLIP, q[1]) - SNAP_COST * abs(q[0] - b) / fps)[0], True
            out[i] = {"frame": t_al, "run_offset_s": round(d0 / fps, 4), "local_offset_s": round(loc[k] / fps, 4),
                      "snapped": snapped}
    return out


def _evidence(notes, al, F):
    nov, sal = F["nov"], F["sal"]
    T = len(nov)
    e = np.full(len(notes), -1e9, np.float32)
    w = max(1, int(SAL_WIN_S * ld.FPS))
    for i, (n, a) in enumerate(zip(notes, al)):
        p = n["pitch"] - ld.MIDI_LO
        c = a["frame"]
        if 0 <= p < ld.N_PITCH and 0 <= c < T:
            e[i] = float(sal[c: c + w, p].mean())
    return e


def _null(notes):
    return [dict(n, pitch=n["pitch"] + (6 if n["pitch"] + 6 <= ld.MIDI_HI else -6)) for n in notes]


def clean(notes: list[dict], run_ids: list, x: np.ndarray | None = None, spans=None, F: dict | None = None,
          keep_q: float | None = None) -> tuple[list[dict], dict]:
    """notes: {t, pitch, ...} in audio time and audio pitch; run_ids: run index per note. Returns (notes with
    t_aligned, moved_s, evidence, keep), per-video stats. Features of the whole file (see clean_windowed for long
    lessons)."""
    F = F if F is not None else features(x, spans)
    al = _align(notes, F, run_ids)
    ev = _evidence(notes, al, F)
    null = _null(notes)
    ev0 = _evidence(null, _align(null, F, run_ids), F)
    return _finish(notes, al, ev, ev0, keep_q)


WIN_PAD_S = RUN_MAX_S + LOCAL_S + SNAP_S + SAL_WIN_S + 0.3


MAX_CORE_S = 90.0     # longest stretch of labels cleaned in one window (round 4b peaked at 12.9 GB without a cap)


def clean_windowed(notes: list[dict], run_ids: list, x: np.ndarray, spans, keep_q: float | None = None):
    """clean(), with features computed one merged label window at a time (spans +- WIN_PAD_S, so every shift the
    alignment can try stays inside the window), freed after each window. Memory is bounded by the longest window,
    not the lesson. The keep threshold is still per video (null evidence pooled over all windows)."""
    dur = len(x) / ld.SR
    cores = []                       # merged label spans, each cut to <= MAX_CORE_S (bounds the peak memory)
    for a0, b0 in sorted(spans):
        if cores and a0 - WIN_PAD_S <= cores[-1][1] + WIN_PAD_S and b0 - cores[-1][0] <= MAX_CORE_S:
            cores[-1][1] = max(cores[-1][1], b0)
        else:
            cores.append([a0, b0])
    cut = []
    for a0, b0 in cores:
        while b0 - a0 > MAX_CORE_S:
            cut.append([a0, a0 + MAX_CORE_S])
            a0 += MAX_CORE_S
        cut.append([a0, b0])
    starts = sorted({c[0] for c in cut})                    # core k = [start_k, start_k+1): each note in one core
    cut = [[-1e9 if k == 0 else a0, starts[k + 1] if k + 1 < len(starts) else 1e9] for k, a0 in enumerate(starts)]
    al = [None] * len(notes)
    ev = np.full(len(notes), -1e9, np.float32)
    ev0 = np.full(len(notes), -1e9, np.float32)
    null = _null(notes)
    for c0, c1 in cut:
        idx = [i for i, n in enumerate(notes) if c0 <= n["t"] < c1]
        if not idx:
            continue
        a1 = max(0.0, min(notes[i]["t"] for i in idx) - WIN_PAD_S)
        b1 = min(dur, max(notes[i]["t"] for i in idx) + WIN_PAD_S)
        f0 = ld.frame_of(a1)
        t0 = f0 / ld.FPS
        xw = x[f0 * ld.HOP: int(b1 * ld.SR)]
        sw = [[max(0.0, p - t0), q - t0] for p, q in spans if p < b1 and q > a1]
        F = features(np.asarray(xw, np.float32), sw)
        sub = [dict(notes[i], t=notes[i]["t"] - t0) for i in idx]
        rid = [run_ids[i] for i in idx]
        a_sub = _align(sub, F, rid)
        e_sub = _evidence(sub, a_sub, F)
        nsub = [dict(null[i], t=null[i]["t"] - t0) for i in idx]
        e0_sub = _evidence(nsub, _align(nsub, F, rid), F)
        for k, i in enumerate(idx):
            al[i] = dict(a_sub[k], frame=a_sub[k]["frame"] + f0)
            ev[i], ev0[i] = e_sub[k], e0_sub[k]
        del F, xw
    for i, a in enumerate(al):
        if a is None:
            al[i] = {"frame": ld.frame_of(notes[i]["t"]), "run_offset_s": 0.0, "local_offset_s": 0.0, "snapped": False}
    return _finish(notes, al, ev, ev0, keep_q)


def _finish(notes, al, ev, ev0, keep_q):
    keep_q = KEEP_Q if keep_q is None else keep_q
    thr = float(np.quantile(ev0[ev0 > -1e8], keep_q)) if (ev0 > -1e8).any() else 0.0
    out = []
    for n, a, s in zip(notes, al, ev):
        t2 = round(ld.time_of(a["frame"]), 4)
        out.append(dict(n, t_raw=n["t"], t=t2, moved_s=round(t2 - n["t"], 4), evidence=round(float(s), 3),
                        keep=bool(s > thr), snapped=a["snapped"], run_offset_s=a["run_offset_s"]))
    mv = np.array([o["moved_s"] for o in out]) if out else np.zeros(0)
    kept = [o for o in out if o["keep"]]
    stats = {"n": len(out), "kept": len(kept), "dropped": len(out) - len(kept),
             "drop_share": round(1 - len(kept) / max(1, len(out)), 4), "threshold": round(thr, 3),
             "null_keep_share": round(float((ev0 > thr).mean()), 4) if len(ev0) else None,
             "moved_abs_median_ms": round(1000 * float(np.median(np.abs(mv))), 1) if len(mv) else None,
             "moved_abs_p90_ms": round(1000 * float(np.percentile(np.abs(mv), 90)), 1) if len(mv) else None,
             "share_moved_gt_50ms": round(float((np.abs(mv) > 0.05).mean()), 4) if len(mv) else None,
             "snapped_share": round(float(np.mean([o["snapped"] for o in out])), 4) if out else None,
             "run_offsets_s": sorted({o["run_offset_s"] for o in out})}
    return out, stats
