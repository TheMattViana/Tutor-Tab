"""Round 6 selection rule, re-applied to every tuned run from its stored dev curves (no model re-run).

    python scripts/listen_select_f1.py [--out outputs/cache/listening/select_f1.json]

Rule (fixed by the coordinator, round 6): end-to-end F1 at +-50 ms inside labelled regions (tab_eval end_to_end:
precision over predicted notes inside the reference's labelled spans), mean over the printed-tab dev ('three_kings'
group in thresholds.json: the 18 printed dev videos) and the GZ2H dev (5 lessons, -PWu3Ristmc excluded); constraint:
GuitarSet dev end-to-end F1 (12 player-04 files) not more than 0.02 below r4b-s0's GuitarSet F1 at r4b-s0's own
F1 operating point. The onset threshold per run is re-tuned for this F1 on the stored 13-point dev curve.
Basic Pitch (no threshold) is scored from the dev report's per-file cache over the same files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models/listening"
C = ROOT / "outputs/cache/listening"
RUNS = ["r4-s0", "r4_f25-s0", "r4_f50-s0", "r4b-s0", "r4b-s1", "r4b-s2", "r4b_tol-s0", "r4b_align-s0", "r4b_weak-s0",
        "r5-s0", "r5-s1", "r5-s2", "r6-s0", "r6-s1", "r6-s2", "r6_long-s0", "r6_long-s1", "r6_long-s2", "r6_chw-s0", "r6_chw-s1", "r6_chw-s2",
        "r6_cleanAB-s0", "r6_cleanAB-s1", "r6_cleanAB-s2", "r6_cleanA-s0", "r6_cleanA-s1", "r6_cleanA-s2",
        "r6_cleanA2-s0", "r6_cleanA2-s1", "r6_cleanA2-s2", "r6_cleanAB2-s0", "r6_cleanAB2-s1", "r6_cleanAB2-s2"] + \
       [f"{c}_syn30-s{k}" for c in ("r6", "r6_cleanA", "r6_cleanAB", "r6_cleanA2", "r6_cleanAB2") for k in range(3)] + \
       [f"r6_cleanAB_{m}{p}-s{k}" for m in ("mix", "mus", "big") for p in (25, 50) for k in range(3)] + \
       [f"r6_cleanAB_syn30v3_big{p}-s{k}" for p in (10, 25) for k in range(3)] + \
       [f"r6_cleanAB_syn30v3-s{k}" for k in range(3)]   # claude/band-mix
RUNS += [r.replace("-s", "_lab3-s") for r in RUNS if r.startswith("r6_cleanAB")]   # label round v3 (env9.sh)
LESSON = ("three_kings", "gz2h")
GS_MARGIN = 0.02


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def curve_points(run):
    j = json.loads((M / run / "thresholds.json").read_text())
    c = j["e2e_curve_dev"]
    pts = {}
    for thr in c["three_kings"]:
        row = {g: {"recall": c[g][thr]["recall"], "precision": c[g][thr]["precision"],
                   "f1": round(f1(c[g][thr]["precision"], c[g][thr]["recall"]), 4)} for g in ("guitarset",) + LESSON}
        row["mean_f1"] = round(sum(row[g]["f1"] for g in LESSON) / len(LESSON), 4)
        row["mean_recall"] = round(sum(row[g]["recall"] for g in LESSON) / len(LESSON), 4)
        pts[float(thr)] = row
    return pts, j


def pick(pts, gs_floor=None):
    ok = {t: r for t, r in pts.items() if gs_floor is None or r["guitarset"]["f1"] >= gs_floor}
    if not ok:
        return None
    return max(ok, key=lambda t: (ok[t]["mean_f1"], t))


def bp_row():
    files = [json.loads(l) for l in (C / "eval_v2/dev_r4b.files.jsonl").read_text().splitlines()]
    j = json.loads((M / "r4b-s0/thresholds.json").read_text())
    ids = j["e2e_dev_ids"]
    seen, out = set(), {}
    rows = [r for r in files if r["det"] == "basic_pitch" and r["ref"] == "raw" and r["stem"] == "mix"]
    for g in ("guitarset",) + LESSON:
        kr = nr = kp = np_ = 0
        for r in rows:
            if r["file"] in ids[g] and (g, r["file"]) not in seen:
                seen.add((g, r["file"]))
                kr += r["e2e_recall"]["k"]
                nr += r["e2e_recall"]["n"]
                kp += r["e2e_precision"]["k"]
                np_ += r["e2e_precision"]["n"]
        R, P = kr / max(1, nr), kp / max(1, np_)
        out[g] = {"recall": round(R, 4), "precision": round(P, 4), "f1": round(f1(P, R), 4)}
    out["mean_f1"] = round(sum(out[g]["f1"] for g in LESSON) / 2, 4)
    out["mean_recall"] = round(sum(out[g]["recall"] for g in LESSON) / 2, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C / "select_f1.json"))
    a = ap.parse_args()
    ref_pts, _ = curve_points("r4b-s0")
    ref_t = pick(ref_pts)
    gs_floor = round(ref_pts[ref_t]["guitarset"]["f1"] - GS_MARGIN, 4)
    res = {"rule": __doc__.split("Rule")[1].split("Basic Pitch")[0].strip(), "gs_floor": gs_floor,
           "r4b_s0_reference_thr": ref_t, "runs": {}}
    for run in RUNS:
        if not (M / run / "thresholds.json").exists():
            continue
        pts, j = curve_points(run)
        t = pick(pts, gs_floor)
        res["runs"][run] = {"onset_thr_f1rule": t, "at_f1rule": pts[t] if t is not None else None,
                            "onset_thr_recall_rule": j["onset_thr"], "at_recall_rule": pts.get(float(j["onset_thr"]))}
    res["runs"]["basic_pitch"] = {"onset_thr_f1rule": None, "at_f1rule": bp_row()}
    rank = sorted(res["runs"], key=lambda r: -(res["runs"][r]["at_f1rule"] or {}).get("mean_f1", -1))
    res["ranking_f1rule"] = rank
    res["ranking_recall_rule"] = sorted((r for r in res["runs"] if r != "basic_pitch"),
                                        key=lambda r: -res["runs"][r]["at_recall_rule"]["mean_recall"])
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"GuitarSet floor {gs_floor} (r4b-s0 at {ref_t})")
    for r in rank:
        x = res["runs"][r]
        p = x["at_f1rule"]
        old = x.get("at_recall_rule")
        print(f"{r:13s} thr {str(x['onset_thr_f1rule']):5s} meanF1 {p['mean_f1']:.4f} (printed P {p['three_kings']['precision']:.3f} "
              f"R {p['three_kings']['recall']:.3f} | gz P {p['gz2h']['precision']:.3f} R {p['gz2h']['recall']:.3f} | GS F1 "
              f"{p['guitarset']['f1']:.3f})" + (f"  recall-rule thr {x['onset_thr_recall_rule']} meanF1 {old['mean_f1']:.4f}"
                                                 if old else ""))


if __name__ == "__main__":
    main()
