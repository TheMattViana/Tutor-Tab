"""Why is Three Kings (TK) recall stuck near 20%? Per-video diagnosis of the on-screen tab references.

    python scripts/listen_tk_diag.py [--stems DIR] [--out outputs/cache/listening/tk_diag.json]

For every usable on-screen video (TK, with Erik Eklund (EE) as the control channel) it measures:
  (a) tuning: for shifts k = -3..+1 semitones, the mean audio chroma (CQT chroma, per-frame max-normalised) at the
      label's pitch class + k in the 150 ms after the label; plus the global tuning deviation in cents
      (librosa.estimate_tuning on the labeled windows). Independent of any note detector.
  (b) time: one offset per run (same-pitch onset histogram vs Basic Pitch, +-3 s) instead of one per video: spread,
      drift (slope of run offset vs time), and the recall a per-run offset would allow (an upper bound: the offset is
      fitted to the detector).
  (c) reader errors: for references no detector note explains, the pitch difference to the nearest detector note
      within +-50 ms (fret misreads: +-1/2; string misreads: +-4/5; octave: +-12), and the share whose pitch class
      is absent from the audio chroma.
  (d) masking: with --stems, every number again on a separated guitar stem (see scripts/listen_separate.py).
  (5) techniques: recall per technique (none / bend / slide / hammer / pull) and, for bends, against the bent target
      pitch (fret + bend amount in semitones) or either pitch.
Detectors: Basic Pitch (always) and the round-1 listening model's notes where they exist (test videos).
Diagnosis only: nothing here is tuned on test, and the per-run offsets are not used for any reported test score.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import fingering as fg  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

ITEMS = ld.CACHE / "items_r2"
MODEL_NOTES = ld.CACHE / "notes" / "gs_aug_screen-s0"
SHIFTS = (-3, -2, -1, 0, 1)
TECH = ("none", "bend", "slide", "hammer", "pull")


def load_csv_notes(p: Path):
    return notes_from_basic_pitch_csv(p) if p.exists() else None


def ref_notes(it: dict) -> list[dict]:
    """Reference notes (playhead time + per-video offset, audio pitch) with technique and bend from the raw rows."""
    rows = [json.loads(l) for l in (ld.SL_DIR / f"{it['id']}.jsonl").read_text().splitlines() if l.strip()]
    rr = ld.screen_runs(rows)
    bend_at = {(round(r["t"], 3), int(r["string"]), int(r["fret"])): r.get("bend")
               for r in rows if r.get("kind") == "tab_note" and r.get("string") is not None and r.get("fret") is not None}
    out = []
    for ri, run in enumerate(rr):
        for n in run:
            out.append({"t": n["t"] + it["offset_s"], "pitch": n["pitch"] + it["tuning_shift"], "run": ri,
                        "string": n["string"], "fret": n["fret"], "tech": n.get("technique") or "none",
                        "bend": bend_at.get((round(n["t"], 3), n["string"], n["fret"]))})
    return out


def chroma_of(x: np.ndarray):
    import librosa
    hop = 512
    C = librosa.feature.chroma_cqt(y=x, sr=ld.SR, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=6,
                                   bins_per_octave=36)
    C = C / (C.max(axis=0, keepdims=True) + 1e-9)
    return C, hop


def tuning_check(ref, x, spans):
    import librosa
    C, hop = chroma_of(x)
    fps = ld.SR / hop
    sc = {}
    for k in SHIFTS:
        v = []
        for n in ref:
            a = int(n["t"] * fps)
            b = a + max(1, int(0.15 * fps))
            if 0 <= a < C.shape[1]:
                v.append(float(C[(n["pitch"] + k) % 12, a:b].max()))
        sc[str(k)] = round(float(np.mean(v)), 4) if v else None
    seg = np.concatenate([x[int(a * ld.SR): int(b * ld.SR)] for a, b in spans]) if spans else x
    cents = float(librosa.estimate_tuning(y=seg[: ld.SR * 600], sr=ld.SR, bins_per_octave=12)) * 100   # fraction of a semitone
    best = max(sc, key=lambda k: sc[k] or -1)
    # pitch-class presence for (c): chroma at the label's own pitch class
    pres = []
    for n in ref:
        a = int(n["t"] * fps)
        if 0 <= a < C.shape[1]:
            pres.append(float(C[n["pitch"] % 12, a: a + max(1, int(0.15 * fps))].max()))
    return {"chroma_at_label_by_shift": sc, "best_shift": int(best), "cents_off_A440": round(cents, 1)}, pres


def match_set(ref, det, tol=0.05, offset=0.0, key=lambda n: n["pitch"]):
    return {i for i, _ in te.match_notes(ref, det, tol, offset, key=key)}


def per_run_offsets(ref, det):
    by = defaultdict(list)
    for i, n in enumerate(ref):
        by[n["run"]].append(i)
    rows, matched = [], set()
    for r, idx in sorted(by.items()):
        sub = [ref[i] for i in idx]
        e = te.estimate_offset(sub, det, max_offset=3.0, tol=0.05)
        m = te.match_notes(sub, det, 0.05, e["offset_s"])
        matched.update(idx[i] for i, _ in m)
        rows.append({"run": r, "t0": round(sub[0]["t"], 2), "n": len(sub), "offset_s": e["offset_s"],
                     "matched": len(m), "matched_at_0": len(te.match_notes(sub, det, 0.05, 0.0))})
    offs = np.array([r["offset_s"] for r in rows if r["matched"] >= 3])
    ts = np.array([r["t0"] for r in rows if r["matched"] >= 3])
    slope = float(np.polyfit(ts, offs, 1)[0]) * 60 if len(offs) >= 3 else None
    return rows, matched, {"runs": len(rows), "runs_with_3plus_matches": int(len(offs)),
                           "offset_median_s": round(float(np.median(offs)), 3) if len(offs) else None,
                           "offset_iqr_s": round(float(np.subtract(*np.percentile(offs, [75, 25]))), 3) if len(offs) else None,
                           "offset_range_s": [round(float(offs.min()), 3), round(float(offs.max()), 3)] if len(offs) else None,
                           "share_runs_offset_gt_100ms": round(float((np.abs(offs) > 0.1).mean()), 3) if len(offs) else None,
                           "drift_s_per_min": round(slope, 4) if slope is not None else None}


def pitch_diffs(ref, det, unmatched, tol=0.05):
    ts = sorted((n["t"], n["pitch"]) for n in det)
    import bisect
    tt = [t for t, _ in ts]
    c = Counter()
    for i in unmatched:
        n = ref[i]
        lo, hi = bisect.bisect_left(tt, n["t"] - tol), bisect.bisect_right(tt, n["t"] + tol)
        if lo >= hi:
            c["no_note"] += 1
            continue
        d = min((ts[j][1] - n["pitch"] for j in range(lo, hi)), key=abs)
        ad = abs(d)
        c["+-1/2 (fret misread or bend)" if ad <= 2 else "+-3..5 (string misread)" if ad <= 5 else
          "+-12 (octave)" if ad == 12 else "other"] += 1
    n = max(1, len(unmatched))
    return {k: {"k": v, "share": round(v / n, 4)} for k, v in c.most_common()}


def tech_recall(ref, det, offset=0.0):
    m = match_set(ref, det, 0.05, offset)
    out = {}
    for t in TECH:
        idx = [i for i, n in enumerate(ref) if n["tech"] == t]
        out[t] = te.prop(sum(i in m for i in idx), len(idx))
    bends = [i for i, n in enumerate(ref) if n["tech"] == "bend"]
    if bends:
        tgt = [dict(ref[i], pitch=ref[i]["pitch"] + int(round(ref[i].get("bend") or 2))) for i in bends]
        mt = {i for i, _ in te.match_notes(tgt, det, 0.05, offset)}
        mf = {i for i, _ in te.match_notes([ref[i] for i in bends], det, 0.05, offset)}
        out["bend_vs_target_pitch"] = te.prop(len(mt), len(bends))
        out["bend_vs_either_pitch"] = te.prop(len(mt | mf), len(bends))
    return out


def video(it, stems_dir=None):
    vid = it["id"]
    ref = ref_notes(it)
    if stems_dir:
        stem = Path(stems_dir).name
        x = ld.cached_audio(f"stem_{stem}_{vid}", Path(stems_dir) / f"{vid}.wav")
        bpf = ld.CACHE / "stems" / "bp" / stem / f"{vid}.csv"     # Basic Pitch on the stem (scripts/listen_stems.py bp)
        dets = {"basic_pitch": notes_from_basic_pitch_csv(bpf)} if bpf.exists() else {}
    else:
        x = ld.cached_audio("yt_" + vid, Path(it["audio_src"]))
        dets = {"basic_pitch": notes_from_basic_pitch_csv(it["bp_csv"])}
        mn = load_csv_notes(MODEL_NOTES / f"{vid}.csv")
        if mn is not None:
            dets["listen_r1"] = mn
    tun, pres = tuning_check(ref, x, it["spans"])
    rec = {"id": vid, "channel": it["channel"], "side": it["side"], "n_ref": len(ref), "tuning": tun,
           "pitch_class_absent_share": round(float(np.mean(np.array(pres) < 0.5)), 4) if pres else None,
           "techniques": dict(Counter(n["tech"] for n in ref)), "by_detector": {}}
    for name, det in dets.items():
        m0 = match_set(ref, det)
        rows, mr, offs = per_run_offsets(ref, det)
        unmatched = [i for i in range(len(ref)) if i not in mr]
        pc = match_set(ref, det, 0.2, 0.0, key=lambda n: n["pitch"] % 12)
        rec["by_detector"][name] = {
            "recall_50_video_offset": te.prop(len(m0), len(ref)),
            "recall_50_per_run_offset": te.prop(len(mr), len(ref)),
            "recall_pitch_class_200": te.prop(len(pc), len(ref)),
            "recall_by_shift_50": {str(k): round(len(match_set([dict(n, pitch=n["pitch"] + k) for n in ref], det)) /
                                                 max(1, len(ref)), 4) for k in SHIFTS},
            "run_offsets": offs, "runs": rows,
            "unmatched_after_per_run_offset": pitch_diffs(ref, det, unmatched),
            "techniques": tech_recall(ref, det)}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=None, help="directory of <id>.wav guitar stems (16 kHz or any rate)")
    ap.add_argument("--ids", default="")
    ap.add_argument("--channels", default="three_kings,erik_eklund")
    ap.add_argument("--out", default=str(ld.CACHE / "tk_diag.json"))
    a = ap.parse_args()
    chans = set(a.channels.split(","))
    want = set(a.ids.split(",")) if a.ids else None
    out = []
    for f in sorted(ITEMS.glob("screen_*.json")):
        it = json.loads(f.read_text())
        if not it.get("usable") or it["channel"] not in chans or (want and it["id"] not in want):
            continue
        if a.stems and not (Path(a.stems) / f"{it['id']}.wav").exists():
            continue
        r = video(it, a.stems)
        bp = r["by_detector"]["basic_pitch"]
        print(it["id"], it["channel"], it["side"], r["n_ref"], r["tuning"], "absent", r["pitch_class_absent_share"],
              "R50", bp["recall_50_video_offset"]["p"], "per-run", bp["recall_50_per_run_offset"]["p"],
              "pc200", bp["recall_pitch_class_200"]["p"], "offs", bp["run_offsets"], flush=True)
        out.append(r)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
