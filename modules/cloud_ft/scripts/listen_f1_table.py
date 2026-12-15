"""Round 6 table: end-to-end and detection recall / precision / F1 at +-50 and +-100 ms per selection group, from a
listen_eval_v2 per-file cache (precision inside labelled spans, as tab_eval computes it).

    python scripts/listen_f1_table.py outputs/cache/listening/eval_v2/dev_f1.files.jsonl [--out X.json]

Groups: printed (the 18 printed-tab dev videos), gz2h (GZ2H dev without -PWu3Ristmc), lesson_mean (the mean of the two,
the round-6 selection score), guitarset (player-04 files present), lessons_pooled (all 24 lesson videos pooled).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCL = {"-PWu3Ristmc"}


def prf(rows, rk, pk):
    kr = sum(r[rk]["k"] for r in rows)
    nr = sum(r[rk]["n"] for r in rows)
    kp = sum((r[pk] or {}).get("k", 0) for r in rows)
    np_ = sum((r[pk] or {}).get("n", 0) for r in rows)
    R, P = kr / max(1, nr), kp / max(1, np_)
    return {"recall": round(R, 4), "precision": round(P, 4), "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0}


def table(files, gs_files=None):
    by = defaultdict(dict)
    for l in Path(files).read_text().splitlines():
        r = json.loads(l)
        if r["ref"] == "raw" and r["stem"] == "mix":
            by[r["det"]][r["file"]] = r
    out = {}
    for det, fs in by.items():
        rows = list(fs.values())
        g = {"printed": [r for r in rows if r["channel"] not in ("guitarset", "GuitarZero2Hero")],
             "gz2h": [r for r in rows if r["channel"] == "GuitarZero2Hero" and r["file"] not in EXCL],
             "guitarset": [r for r in rows if r["channel"] == "guitarset" and (gs_files is None or r["file"] in gs_files)],
             "lessons_pooled": [r for r in rows if r["channel"] != "guitarset"]}
        o = {}
        for name, rs in g.items():
            if not rs:
                continue
            o[name] = {"videos": len(rs),
                       "e2e_50": prf(rs, "e2e_recall", "e2e_precision"), "e2e_100": prf(rs, "e2e_recall_100", "e2e_precision_100"),
                       "det_50": prf(rs, "recall_50ms", "precision_50ms"), "det_100": prf(rs, "recall_100ms", "precision_100ms")}
        if "printed" in o and "gz2h" in o:
            o["lesson_mean"] = {k: {m: round((o["printed"][k][m] + o["gz2h"][k][m]) / 2, 4) for m in ("recall", "precision", "f1")}
                                for k in ("e2e_50", "e2e_100", "det_50", "det_100")}
        out[det] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files")
    ap.add_argument("--out")
    ap.add_argument("--gs12", action="store_true", help="GuitarSet: only the 12 files the tune used")
    a = ap.parse_args()
    gs = None
    if a.gs12:
        gs = set(json.loads((ROOT / "models/listening/r4b-s0/thresholds.json").read_text())["e2e_dev_ids"]["guitarset"])
    t = table(a.files, gs)
    if a.out:
        Path(a.out).write_text(json.dumps(t, indent=1))
    rank = sorted(t, key=lambda d: -t[d].get("lesson_mean", {}).get("e2e_50", {}).get("f1", 0))
    print(f"{'det':18s} | lesson mean e2e@50 R P F1 | e2e@100 R P F1 | printed F1 | gz2h F1 | GS e2e F1@50")
    for d in rank:
        o = t[d]
        m, m1 = o["lesson_mean"]["e2e_50"], o["lesson_mean"]["e2e_100"]
        print(f"{d:18s} | {m['recall']:.3f} {m['precision']:.3f} {m['f1']:.3f} | {m1['recall']:.3f} {m1['precision']:.3f} "
              f"{m1['f1']:.3f} | {o['printed']['e2e_50']['f1']:.3f} | {o['gz2h']['e2e_50']['f1']:.3f} | "
              f"{o['guitarset']['e2e_50']['f1']:.3f} (n={o['guitarset']['videos']})")


if __name__ == "__main__":
    main()
