"""Dev scoring for the Colab run: exactly the laptop detection metric, with no repo access.

Copies (same logic, same numbers) of:
  tutortab.tab_eval.match_notes / note_detection   one-to-one pitch + onset matching, +-50 ms; recall over the
                                                   reference notes inside its labelled spans, precision over the
                                                   predicted notes inside those spans
  scripts/train_listen.py detect_scores / f1_of    per-file counts, fixed offset 0 (LISTEN_SCORE_OFFSET=fixed)
  scripts/listen_audit_table.py groups             printed_A / gz2h_A / lesson_mean_A (Lex Guitar Tabs and
                                                   -PWu3Ristmc left out), GuitarSet
  tutortab.listen_model.decode                     onset peak picking with a parabola refinement (frame rate given)
The laptop's *standing score* is the end-to-end version of lesson_mean_A (notes -> playing model -> pitch); the playing
model is not in the pack, so the Colab number is the detection version (det_50). scripts/cloud_import.py rescores the
exported notes end to end on the laptop.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

DROP_CHANNELS = {"Lex Guitar Tabs"}
EXCL = {"-PWu3Ristmc"}
GZ_CHANNEL = "GuitarZero2Hero"


# --------------------------------------------------------------------------- decoding
def decode(P_on: np.ndarray, P_fr: np.ndarray, onset_thr: float, frame_thr: float, fps: float, midi_lo: int,
           min_gap_frames: int = 5, min_frames: int = 1) -> list[dict]:
    """Note events from onset/frame probabilities (T, P), pitch index 0 = midi_lo. Same rule as listen_model.decode."""
    from scipy.ndimage import maximum_filter1d
    T, P = P_on.shape
    out = []
    # window maxima over +-min_gap_frames (vectorised; same candidates as the laptop's per-frame loop)
    wmax = maximum_filter1d(P_on, size=2 * min_gap_frames + 1, axis=0, mode="constant", cval=-np.inf)
    for i in range(P):
        p = P_on[:, i]
        cand = np.where((p >= onset_thr) & (p >= wmax[:, i]))[0]
        peaks = []
        for t in cand:
            if not (peaks and t - peaks[-1] <= min_gap_frames):
                peaks.append(int(t))
        for k, t in enumerate(peaks):
            d = 0.0
            if 0 < t < T - 1:
                a, b, c = p[t - 1], p[t], p[t + 1]
                den = a - 2 * b + c
                if den < 0:
                    d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
            nxt = peaks[k + 1] if k + 1 < len(peaks) else T
            e = t + 1
            while e < nxt and P_fr[e, i] >= frame_thr:
                e += 1
            e = max(e, t + min_frames)
            out.append({"t": round((t + d) / fps, 4), "pitch": midi_lo + i, "dur": round((e - t - d) / fps, 4),
                        "velocity": int(round(127 * float(p[t])))})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


def write_notes_csv(notes: list[dict], path) -> None:
    """Basic Pitch note-events columns (start_time_s,end_time_s,pitch_midi,velocity,pitch_bend), as the laptop."""
    import csv
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_time_s", "end_time_s", "pitch_midi", "velocity", "pitch_bend"])
        for n in notes:
            w.writerow([n["t"], round(n["t"] + (n.get("dur") or 0.0), 4), n["pitch"], n.get("velocity", 64)])


# --------------------------------------------------------------------------- matching
def match_notes(ref, pred, tol, offset=0.0):
    by_r, by_p = defaultdict(list), defaultdict(list)
    for i, n in enumerate(ref):
        by_r[n["pitch"]].append((n["t"] + offset, i))
    for j, n in enumerate(pred):
        by_p[n["pitch"]].append((n["t"], j))
    pairs = []
    for k, rs in by_r.items():
        ps = sorted(by_p.get(k, []))
        if not ps:
            continue
        rs.sort()
        pt = [p[0] for p in ps]
        used = [False] * len(ps)
        start = 0
        for t, i in rs:
            while start < len(ps) and (used[start] or pt[start] < t - tol):
                start += 1
            j = start
            while j < len(ps) and pt[j] <= t + tol:
                if not used[j] and pt[j] >= t - tol:
                    used[j] = True
                    pairs.append((i, ps[j][1]))
                    break
                j += 1
    return sorted(pairs)


def in_spans(t, spans):
    return any(a <= t <= b for a, b in spans)


def merged_windows(spans, pad, dur=None):
    ws = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - pad), b + pad
        if dur is not None:
            b = min(dur, b)
        if ws and a <= ws[-1][1]:
            ws[-1][1] = max(ws[-1][1], b)
        else:
            ws.append([a, b])
    return ws


def file_counts(ref_notes, spans, pred_notes, tol=0.05, offset=0.0) -> dict:
    """{recall: (k, n), precision: (k, n)} for one file, as note_detection + detect_scores (fixed offset)."""
    ref_in = [n for n in ref_notes if in_spans(n["t"], spans)]
    pred_in = [n for n in pred_notes if in_spans(n["t"] - offset, spans)]
    k = len(match_notes(ref_in, pred_in, tol, offset))
    return {"recall": (k, len(ref_in)), "precision": (k, len(pred_in))}


def prf(rows) -> dict:
    kr = sum(r["recall"][0] for r in rows)
    nr = sum(r["recall"][1] for r in rows)
    kp = sum(r["precision"][0] for r in rows)
    np_ = sum(r["precision"][1] for r in rows)
    R, P = kr / max(1, nr), kp / max(1, np_)
    return {"recall": round(R, 4), "precision": round(P, 4), "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0,
            "videos": len(rows)}


def groups(rows: list[dict]) -> dict:
    """rows: {file, channel (registry name or 'guitarset'), grade (A/B/C/None), recall, precision}."""
    les = [r for r in rows if r["channel"] != "guitarset" and r["channel"] not in DROP_CHANNELS
           and r["file"] not in EXCL]
    g = {"guitarset": [r for r in rows if r["channel"] == "guitarset"], "lessons_pooled": les}
    pr = [r for r in les if r["channel"] != GZ_CHANNEL]
    gz = [r for r in les if r["channel"] == GZ_CHANNEL]
    for name, ok in (("A", ("A",)), ("AB", ("A", "B"))):
        g[f"printed_{name}"] = [r for r in pr if r.get("grade") in ok]
        g[f"gz2h_{name}"] = [r for r in gz if r.get("grade") in ok]
        g[f"pooled_{name}"] = [r for r in les if r.get("grade") in ok]
    g["printed_all"], g["gz2h_all"] = pr, gz
    out = {k: prf(v) for k, v in g.items() if v}
    for name in ("A", "AB", "all"):
        a, b = out.get(f"printed_{name}"), out.get(f"gz2h_{name}")
        if a and b:
            out[f"lesson_mean_{name}"] = {"f1": round((a["f1"] + b["f1"]) / 2, 4),
                                          "recall": round((a["recall"] + b["recall"]) / 2, 4),
                                          "precision": round((a["precision"] + b["precision"]) / 2, 4)}
    return out


def headline(gr: dict) -> float:
    """The Colab selection score: detection version of the laptop standing score (lesson_mean_A F1, +-50 ms)."""
    m = gr.get("lesson_mean_A") or gr.get("lesson_mean_all") or gr.get("lessons_pooled") or gr.get("guitarset")
    return float(m["f1"]) if m else 0.0


def f1_rule(gr: dict) -> float:
    """The laptop's '@f1' operating-point rule: mean detection F1 over GuitarSet dev, printed-tab dev, GZ2H dev."""
    xs = [gr[k]["f1"] for k in ("guitarset", "printed_all", "gz2h_all") if k in gr]
    return float(np.mean(xs)) if xs else 0.0
