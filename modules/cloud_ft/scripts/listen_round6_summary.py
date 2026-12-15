"""Round 6 label-audit summary: dev before / after the time fix per run family (seed means) and the selection table,
from the listen_audit_table outputs (dev_audit_raw / dev_audit7_fix / dev_audit7_fix0 *_table.json).

    python scripts/listen_round6_summary.py   # -> outputs/cache/listening/round6_dev_summary.json, prints markdown

Settings: raw = item references (reader time + the item's Basic Pitch offset), harness auto offset;
fix = registry offsets (latency re-centred, time_fix_r7.json), auto offset; fix0 = registry offsets, scored at
offset 0 (no per-file fitting against the predictions); v1 = 39a16a6 grades and re-centred offsets; v2 = 516262d
grades and offsets (v2fix0: the headline, grade-A dev with registry offsets).
Selection rule (fixed in round 6, applied on fix0): score = mean of the printed-tab and GZ2H end-to-end F1 at
+-50 ms on grade-A dev videos; constraint: GuitarSet dev F1 >= r4b-s0's - 0.02 (same setting); family = seed mean.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "outputs/cache/listening"
SET = {"raw": "dev_audit_raw_table.json", "fix": "dev_audit7_fix_table.json", "fix0": "dev_audit7_fix0_table.json",
       "v2fix": "dev_audit8_fix_table.json", "v2fix0": "dev_audit8_fix0_table.json"}
METRICS = (("lesson_mean_A", "e2e_50"), ("pooled_A", "e2e_50"), ("lesson_mean", "e2e_50"), ("lesson_mean_AB", "e2e_50"),
           ("reliable", "e2e_50"), ("pooled_A", "e2e_100"), ("guitarset", "e2e_50"))


def fam(det):
    d = det.split("@")[0]
    return re.sub(r"-s\d+$", "", d)


def main():
    tabs = {k: json.loads((C / f).read_text()) for k, f in SET.items() if (C / f).exists()}
    out = {"per_det": {}, "families": {}}
    for s, t in tabs.items():
        for det, o in t.items():
            row = out["per_det"].setdefault(det, {})
            for g, m in METRICS:
                if g in o:
                    row[f"{s}:{g}:{m}"] = o[g][m]
    fams = defaultdict(list)
    for det in out["per_det"]:
        fams[fam(det)].append(det)
    for f, dets in fams.items():
        keys = set.intersection(*(set(out["per_det"][d]) for d in dets))
        out["families"][f] = {"seeds": sorted(dets), **{k: {x: round(sum(out["per_det"][d][k][x] for d in dets) / len(dets), 4)
                                                          for x in ("recall", "precision", "f1")} for k in sorted(keys)}}
    floor = out["per_det"].get("r4b-s0@f1", {}).get("v2fix0:guitarset:e2e_50", {}).get("f1", 0) - 0.02
    out["gs_floor_v2fix0"] = round(floor, 4)
    sel = lambda f: out["families"][f].get("v2fix0:lesson_mean_A:e2e_50", {}).get("f1", 0)  # noqa: E731
    rank = sorted(out["families"], key=lambda f: -sel(f))
    out["ranking_v2fix0"] = rank
    out["passes_gs_floor"] = {f: out["families"][f].get("v2fix0:guitarset:e2e_50", {}).get("f1", 0) >= floor for f in rank}
    (C / "round6_dev_summary.json").write_text(json.dumps(out, indent=1))
    g = lambda f, k: out["families"][f].get(k, {}).get("f1", float("nan"))  # noqa: E731
    print(f"GS floor (v2fix0) {floor:.4f}")
    print("| family | seeds | sel. score v2 (mean A, fixed) | v2 pooled A R / P / F1 | v2 pooled A F1 @100 | v1 mean A fixed | "
          "v1 mean A auto | mean A raw refs auto | all-dev mean raw | GS F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for f in rank:
        x = out["families"][f]
        pa = x.get("v2fix0:pooled_A:e2e_50", {})
        print(f"| {f} | {len(x['seeds'])} | {g(f, 'v2fix0:lesson_mean_A:e2e_50'):.4f} | {pa.get('recall', 0):.3f} / "
              f"{pa.get('precision', 0):.3f} / {pa.get('f1', 0):.4f} | {g(f, 'v2fix0:pooled_A:e2e_100'):.4f} | "
              f"{g(f, 'fix0:lesson_mean_A:e2e_50'):.4f} | {g(f, 'fix:lesson_mean_A:e2e_50'):.4f} | "
              f"{g(f, 'raw:lesson_mean_A:e2e_50'):.4f} | {g(f, 'raw:lesson_mean:e2e_50'):.4f} | "
              f"{g(f, 'v2fix0:guitarset:e2e_50'):.4f} |")


if __name__ == "__main__":
    main()
