"""Round 6 label audit: dev (or test) tables on the offset-corrected, evidence-graded references.

    python scripts/listen_audit_table.py <eval>.files.jsonl [--fix outputs/cache/listening/time_fix_r6.json] [--out X.json]

Groups (Lex Guitar Tabs always left out; GZ2H -PWu3Ristmc left out as in listen_f1_table.py):
  printed / gz2h / lesson_mean   the round-6 selection groups (all dev videos)
  printed_ev / gz2h_ev / lesson_mean_ev   only videos whose own ceil50 (after the evidence offset, reader shift) >= .35:
                                 the evidence-filtered dev the selection rule is applied on
  reliable                       yunus guitarist, Simply Guitar with Greg, GuitarZero2Hero, and any video with ceil50 >= .6
                                 (pooled): the headline
  guitarset                      the GuitarSet constraint
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from listen_f1_table import EXCL, prf  # noqa: E402

RELIABLE = {"yunus guitarist", "Simply Guitar with Greg", "GuitarZero2Hero"}
DROP = {"Lex Guitar Tabs"}
EV_MIN, REL_MIN = 0.35, 0.6


def groups(rows, grade, letters=None):
    les = [r for r in rows if r["channel"] != "guitarset" and r["channel"] not in DROP and r["file"] not in EXCL]
    g = {"printed": [r for r in les if r["channel"] != "GuitarZero2Hero"],
         "gz2h": [r for r in les if r["channel"] == "GuitarZero2Hero"],
         "guitarset": [r for r in rows if r["channel"] == "guitarset"],
         "lessons_pooled": les,
         "reliable": [r for r in les if r["channel"] in RELIABLE or grade.get(r["file"], 0) >= REL_MIN]}
    g["printed_ev"] = [r for r in g["printed"] if grade.get(r["file"], 0) >= EV_MIN]
    g["gz2h_ev"] = [r for r in g["gz2h"] if grade.get(r["file"], 0) >= EV_MIN]
    if letters:              # registry label_grade (time_fix_r7.json): A only, and A + B
        for name, ok in (("A", ("A",)), ("AB", ("A", "B"))):
            g[f"printed_{name}"] = [r for r in g["printed"] if letters.get(r["file"]) in ok]
            g[f"gz2h_{name}"] = [r for r in g["gz2h"] if letters.get(r["file"]) in ok]
            g[f"pooled_{name}"] = [r for r in les if letters.get(r["file"]) in ok]
    return g


def table(files, grade, ref="raw", letters=None):
    by = defaultdict(dict)
    for line in Path(files).read_text().splitlines():
        r = json.loads(line)
        if r["ref"] == ref and r["stem"] == "mix":
            by[r["det"]][r["file"]] = r
    out = {}
    for det, fs in by.items():
        o = {}
        for name, rs in groups(list(fs.values()), grade, letters).items():
            if rs:
                o[name] = {"videos": len(rs), "files": sorted(r["file"] for r in rs),
                           "e2e_50": prf(rs, "e2e_recall", "e2e_precision"),
                           "e2e_100": prf(rs, "e2e_recall_100", "e2e_precision_100"),
                           "det_50": prf(rs, "recall_50ms", "precision_50ms"),
                           "det_100": prf(rs, "recall_100ms", "precision_100ms")}
        for a, b, m in (("printed", "gz2h", "lesson_mean"), ("printed_ev", "gz2h_ev", "lesson_mean_ev"),
                        ("printed_A", "gz2h_A", "lesson_mean_A"), ("printed_AB", "gz2h_AB", "lesson_mean_AB")):
            if a in o and b in o:
                o[m] = {k: {x: round((o[a][k][x] + o[b][k][x]) / 2, 4) for x in ("recall", "precision", "f1")}
                        for k in ("e2e_50", "e2e_100", "det_50", "det_100")}
        out[det] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files")
    ap.add_argument("--fix", default=str(ROOT / "outputs/cache/listening/time_fix_r6.json"))
    ap.add_argument("--registry-fix", default=str(ROOT / "outputs/cache/listening/time_fix_r7.json"),
                    help="registry grades (A / AB groups); '' to skip")
    ap.add_argument("--out")
    a = ap.parse_args()
    grade = {v: r["ceil50"] for v, r in json.loads(Path(a.fix).read_text())["videos"].items()}
    letters = ({v: r["grade"] for v, r in json.loads(Path(a.registry_fix).read_text())["videos"].items()}
               if a.registry_fix and Path(a.registry_fix).exists() else None)
    t = table(a.files, grade, letters=letters)
    if a.out:
        Path(a.out).write_text(json.dumps(t, indent=1))
    f = lambda o, g, k="e2e_50": o.get(g, {}).get(k, {}).get("f1", float("nan"))  # noqa: E731
    rank = sorted(t, key=lambda d: -f(t[d], "lesson_mean_A" if letters else "lesson_mean_ev"))
    print(f"{'det':18s} | mean_A F1 | pooled_A R P F1 (n) | mean_AB F1 | mean_ev F1 | mean F1 | reliable F1 (n) | GS F1")
    for d in rank:
        o = t[d]
        r = o.get("pooled_A", {}).get("e2e_50", {})
        print(f"{d:18s} | {f(o, 'lesson_mean_A'):.4f} | {r.get('recall', 0):.3f} {r.get('precision', 0):.3f} "
              f"{r.get('f1', 0):.4f} ({o.get('pooled_A', {}).get('videos', 0)}) | {f(o, 'lesson_mean_AB'):.4f} | "
              f"{f(o, 'lesson_mean_ev'):.4f} | {f(o, 'lesson_mean'):.4f} | {f(o, 'reliable'):.4f} "
              f"({o.get('reliable', {}).get('videos', 0)}) | {f(o, 'guitarset'):.4f}")


if __name__ == "__main__":
    main()
