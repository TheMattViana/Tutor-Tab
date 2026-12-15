"""Post-hoc decoding sweep and note diagnostics for a fine-tuned Kong model (no training, no repo access).

Used by scripts/kong_e2e_sweep.py:
  * cached posteriors: per dev item, a list of windows (start s, onset, frame, offset probabilities (T, P));
  * decode_item: score.decode on every window plus a minimum note length and a constant onset shift;
  * note statistics against reference notes: duration, onset signed error, notes per second, polyphony, and the
    share of unmatched predictions that are octave / harmonic errors of a reference note sounding at that time;
  * paired bootstrap over videos for the standing score (lesson_mean_A, e2e).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import score as S

HARMONIC_INTERVALS = {12: "octave", -12: "octave", 24: "octave", -24: "octave", 19: "fifth+oct", -19: "fifth+oct",
                      7: "fifth", -7: "fifth", 28: "third+2oct", 31: "fifth+2oct"}


# --------------------------------------------------------------------------- posterior cache
def save_probs(path: Path, windows: list[tuple]) -> None:
    """windows: [(w0, P_on, P_fr, P_off), ...] -> one compressed npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {"w0": np.array([w[0] for w in windows], np.float64)}
    for i, w in enumerate(windows):
        arrs[f"on{i}"], arrs[f"fr{i}"], arrs[f"off{i}"] = (np.asarray(a, np.float32) for a in w[1:4])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(path)


def load_probs(path: Path) -> list[tuple]:
    z = np.load(path)
    return [(float(w0), z[f"on{i}"], z[f"fr{i}"], z[f"off{i}"]) for i, w0 in enumerate(z["w0"])]


# --------------------------------------------------------------------------- decoding
def decode_item(windows, onset_thr: float, frame_thr: float, fps: float, midi_lo: int, keep_spans,
                min_len_s: float = 0.0, shift_s: float = 0.0, min_gap_frames: int = 5) -> list[dict]:
    """Notes of one item: score.decode per window (times shifted to the window start), notes shorter than min_len_s
    dropped, every onset moved by shift_s, then only notes inside keep_spans (as train.notes_of)."""
    notes = []
    for w in windows:
        w0, on, fr = w[0], w[1], w[2]
        for n in S.decode(on, fr, onset_thr, frame_thr, fps, midi_lo, min_gap_frames=min_gap_frames):
            if n["dur"] + 1e-9 < min_len_s:
                continue
            notes.append(dict(n, t=round(n["t"] + w0 + shift_s, 4)))
    notes = [n for n in notes if S.in_spans(n["t"], keep_spans)]
    notes.sort(key=lambda n: (n["t"], n["pitch"]))
    return notes


def quantile_map(values, target) -> np.ndarray:
    """Map each value to the target distribution's value at the same quantile (rank-preserving)."""
    v = np.asarray(values, float)
    t = np.sort(np.asarray(target, float))
    if len(v) == 0 or len(t) == 0:
        return v.copy()
    q = (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / len(v)
    return np.quantile(t, q)


# --------------------------------------------------------------------------- note statistics
def onset_errors(ref, pred, tol: float = 0.05) -> np.ndarray:
    """Signed onset errors pred - ref (s) of the one-to-one matched pairs (score.match_notes at tol)."""
    return np.array([pred[j]["t"] - ref[i]["t"] for i, j in S.match_notes(ref, pred, tol)], float)


def polyphony(notes, step: float = 0.01) -> float:
    """Mean number of simultaneously sounding notes over the frames where at least one sounds."""
    if not notes:
        return 0.0
    t0 = min(n["t"] for n in notes)
    t1 = max(n["t"] + max(n.get("dur") or 0.0, step) for n in notes)
    k = int(np.ceil((t1 - t0) / step)) + 1
    d = np.zeros(k + 1)
    for n in notes:
        a = int((n["t"] - t0) / step)
        b = max(a + 1, int((n["t"] + max(n.get("dur") or 0.0, step) - t0) / step))
        d[a] += 1
        d[min(b, k)] -= 1
    c = np.cumsum(d)[:k]
    return float(c[c > 0].mean()) if (c > 0).any() else 0.0


def classify_extras(ref, pred, tol: float = 0.05, sustain: float = 0.05) -> dict:
    """Unmatched predictions split by their relation to the reference notes sounding at that moment: 'octave' / other
    harmonic interval (HARMONIC_INTERVALS) / 'semitone' (+-1) / 'same_pitch' (a re-trigger or a timing miss) /
    'other' (a reference note sounds but no simple relation) / 'silence' (no reference note within tol)."""
    matched = {j for _, j in S.match_notes(ref, pred, tol)}
    rt = np.array([n["t"] for n in ref]) if ref else np.zeros(0)
    re = np.array([n["t"] + max(n.get("dur") or 0.0, sustain) for n in ref]) if ref else np.zeros(0)
    rp = np.array([n["pitch"] for n in ref]) if ref else np.zeros(0, int)
    out = {k: 0 for k in ("octave", "fifth", "fifth+oct", "third+2oct", "fifth+2oct", "semitone", "same_pitch",
                          "other", "silence")}
    for j, n in enumerate(pred):
        if j in matched:
            continue
        on = (rt - tol <= n["t"]) & (n["t"] <= re + tol)
        if not on.any():
            out["silence"] += 1
            continue
        iv = set(int(n["pitch"]) - rp[on].astype(int))
        if 0 in iv:
            out["same_pitch"] += 1
        elif iv & set(HARMONIC_INTERVALS):
            # prefer the octave label when several intervals apply
            labs = [HARMONIC_INTERVALS[i] for i in iv if i in HARMONIC_INTERVALS]
            out["octave" if "octave" in labs else labs[0]] += 1
        elif iv & {1, -1}:
            out["semitone"] += 1
        else:
            out["other"] += 1
    out["n_extra"] = sum(out.values())
    return out


def note_stats(ref, pred, dur_s: float, tol: float = 0.05) -> dict:
    """Per-file raw statistics, to be pooled by the caller."""
    e = onset_errors(ref, pred, tol)
    d = np.array([n.get("dur") or 0.0 for n in pred], float)
    return {"n_pred": len(pred), "n_ref": len(ref), "seconds": dur_s, "onset_err": e.tolist(),
            "dur": d.tolist(), "poly": polyphony(pred), "poly_ref": polyphony(ref), "extras": classify_extras(ref, pred, tol)}


# --------------------------------------------------------------------------- standing score + bootstrap
def lesson_mean(rows: list[dict], key_r: str = "e2e_recall", key_p: str = "e2e_precision") -> float | None:
    """lesson_mean_A F1 from per-file rows {file, channel, grade, <key_r>: {k, n}, <key_p>: {k, n}} (same groups as
    score.groups; recall/precision pooled per group, F1 per group, mean of printed_A and gz2h_A)."""
    rr = [{"file": r["file"], "channel": r["channel"], "grade": r.get("grade"),
           "recall": ((r[key_r] or {}).get("k", 0), (r[key_r] or {}).get("n", 0)),
           "precision": ((r[key_p] or {}).get("k", 0), (r[key_p] or {}).get("n", 0))} for r in rows]
    g = S.groups(rr)
    m = g.get("lesson_mean_A")
    return m["f1"] if m else None


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict], n: int = 2000, seed: int = 0, **kw) -> dict:
    """Paired bootstrap over grade-A lesson videos (resampled within printed and GZ2H separately, as the two groups
    are averaged): CI of lesson_mean(a) - lesson_mean(b) and of each. rows_*: same files, per-file rows."""
    rng = np.random.default_rng(seed)
    A = {r["file"]: r for r in rows_a}
    B = {r["file"]: r for r in rows_b}
    files = [f for f in A if f in B]
    keep = [f for f in files if A[f]["channel"] not in S.DROP_CHANNELS and f not in S.EXCL
            and A[f]["channel"] != "guitarset" and A[f].get("grade") == "A"]
    pr = [f for f in keep if A[f]["channel"] != S.GZ_CHANNEL]
    gz = [f for f in keep if A[f]["channel"] == S.GZ_CHANNEL]
    da, db, dd = [], [], []
    for _ in range(n):
        smp = list(rng.choice(pr, len(pr))) + list(rng.choice(gz, len(gz)))
        # duplicate files need unique ids for the group pooling to count them twice
        ra = [dict(A[f], file=f"{f}#{i}") for i, f in enumerate(smp)]
        rb = [dict(B[f], file=f"{f}#{i}") for i, f in enumerate(smp)]
        a, b = lesson_mean(ra, **kw), lesson_mean(rb, **kw)
        if a is None or b is None:
            continue
        da.append(a)
        db.append(b)
        dd.append(a - b)
    q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]  # noqa: E731
    return {"a": lesson_mean([A[f] for f in keep], **kw), "b": lesson_mean([B[f] for f in keep], **kw),
            "ci_a": q(da), "ci_b": q(db), "diff_ci": q(dd), "p_diff_le_0": round(float(np.mean(np.array(dd) <= 0)), 4),
            "videos": {"printed_A": len(pr), "gz2h_A": len(gz)}, "n": len(dd)}
