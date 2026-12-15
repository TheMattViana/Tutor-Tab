"""Round 6 final test tables (the second look at test) on the audited references: end-to-end and detection R / P / F1
at +-50 and +-100 ms with 95% bootstrap intervals over videos, from listen_eval_v2 per-file caches.

    python scripts/listen_test_audit.py --files <eval>.files.jsonl [--files ...] --out results/...json

Groups: usable (every usable test lesson, Lex Guitar Tabs excluded), grade_A (registry label_grade A, Lex excluded),
with_lex (usable incl. Lex), lex_only, held-out channels together and one by one, seen-channel test, each style,
GuitarSet player 05. Grades / channels / styles from the registry snapshot (default time_fix_r8.json / snap_516262d videos.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_listen as RL  # noqa: E402

SNAP = ROOT / "outputs/cache/listening/snap_516262d"   # v2 registry (label_audit_v2); --snap / --fix to override
FIX = ROOT / "outputs/cache/listening/time_fix_r8.json"
LEX = "Lex Guitar Tabs"


def e2e_f1_boot(rs, rk, pk):
    rows = [{"recall_x": r[rk], "precision_x": r[pk]} for r in rs]
    return RL.f1_boot(rows, "x")


def block(rs):
    return {"videos": len(rs),
            "e2e_50": {"recall": RL.bootstrap(rs, "e2e_recall"), "precision": RL.bootstrap(rs, "e2e_precision"),
                       "f1": e2e_f1_boot(rs, "e2e_recall", "e2e_precision")},
            "e2e_100": {"recall": RL.bootstrap(rs, "e2e_recall_100"), "precision": RL.bootstrap(rs, "e2e_precision_100"),
                        "f1": e2e_f1_boot(rs, "e2e_recall_100", "e2e_precision_100")},
            "det_50": {"recall": RL.bootstrap(rs, "recall_50ms"), "precision": RL.bootstrap(rs, "precision_50ms"),
                       "f1": RL.f1_boot(rs, "50ms")},
            "det_100": {"recall": RL.bootstrap(rs, "recall_100ms"), "precision": RL.bootstrap(rs, "precision_100ms"),
                        "f1": RL.f1_boot(rs, "100ms")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", default=str(SNAP))
    ap.add_argument("--fix", default=str(FIX))
    a = ap.parse_args()
    snap, fixp = Path(a.snap), Path(a.fix)
    grade = {v: x["grade"] for v, x in json.loads(fixp.read_text())["videos"].items()}
    with open(snap / "videos.csv") as f:
        reg = {r["video_id"]: r for r in csv.DictReader(f)}
    held = set(json.loads((snap / "split_v2.json").read_text())["unseen_channels_test"])
    out = {}
    for fpath in a.files:
        by = defaultdict(dict)
        for line in Path(fpath).read_text().splitlines():
            r = json.loads(line)
            if r["ref"] == "raw" and r["stem"] == "mix":
                by[r["det"]][r["file"]] = r
        res = {}
        for det, fs in by.items():
            rows = list(fs.values())
            les = [r for r in rows if r["channel"] != "guitarset"]
            nolex = [r for r in les if r["channel"] != LEX]
            g = {"usable": nolex, "grade_A": [r for r in nolex if grade.get(r["file"]) == "A"],
                 "grade_AB": [r for r in nolex if grade.get(r["file"]) in ("A", "B")],
                 "with_lex": les, "lex_only": [r for r in les if r["channel"] == LEX],
                 "heldout_all": [r for r in nolex if r["channel"] in held],
                 "seen_channel_test": [r for r in nolex if r["channel"] not in held],
                 "guitarset": [r for r in rows if r["channel"] == "guitarset"]}
            for c in sorted({r["channel"] for r in les}):
                g[f"channel:{c}" + (" (held out)" if c in held else "")] = [r for r in les if r["channel"] == c]
            for st in sorted({reg.get(r["file"], {}).get("style") or "unknown" for r in nolex}):
                g[f"style:{st}"] = [r for r in nolex if (reg.get(r["file"], {}).get("style") or "unknown") == st]
            for name, rs in g.items():
                if rs:
                    res.setdefault(name, {})[det] = block(rs)
        out[Path(fpath).name.replace(".files.jsonl", "")] = res
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, res in out.items():
        print("==", k)
        for name in ("usable", "grade_A", "with_lex", "heldout_all", "guitarset"):
            for det, b in res.get(name, {}).items():
                e = b["e2e_50"]
                print(f"{name:12s} {det:16s} n={b['videos']:3d} e2e@50 R {e['recall']['p']} P {e['precision']['p']} "
                      f"F1 {e['f1']['f1']} {e['f1']['ci95_files']} | @100 F1 {b['e2e_100']['f1']['f1']} | det F1 {b['det_50']['f1']['f1']}")


if __name__ == "__main__":
    main()
