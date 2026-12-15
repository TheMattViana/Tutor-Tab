#!/usr/bin/env python3
"""Score video-pilot predictions (data/video_pilot/predictions/*.jsonl) against the key."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "video_pilot"


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def pct(a, b):
    return round(a / b, 4) if b else None


def fmt(x):
    return "  n/a" if x is None else f"{100*x:5.1f}%"


def agg(rows):
    n = len(rows)
    ans = [r for r in rows if r["choice"] in "ABCD" and r["choice"]]
    c = sum(r["correct"] for r in ans)
    return {"n": n, "answered": len(ans), "coverage": pct(len(ans), n),
            "acc_answered": pct(c, len(ans)), "acc_overall": pct(c, n)}


def main(pred_dir=None, out=None):
    pred_dir = Path(pred_dir) if pred_dir else P / "predictions"
    out = Path(out) if out else ROOT / "results" / "video-pilot.json"
    key = {k["task_id"]: k for k in load(P / "key.jsonl")}
    result = {"chance": 0.25, "files": {}}
    for f in sorted(pred_dir.glob("*.jsonl")):
        rows = []
        for p in load(f):
            k = key.get(p["task_id"])
            if not k:
                continue
            ch = str(p.get("choice", "X")).strip().upper()
            if ch not in ("A", "B", "C", "D"):
                ch = "X"
            rows.append({"task_id": p["task_id"], "choice": ch, "video_id": k["video_id"],
                         "fretted": k["fret"] >= 1, "correct": ch == k["answer"],
                         "wrong_type": k["option_types"][ch] if ch in "ABCD" and ch != k["answer"] else None})
        res = {"overall": agg(rows), "tasks_in_key": len(key)}
        res["by_fretted"] = {"fretted": agg([r for r in rows if r["fretted"]]),
                             "open": agg([r for r in rows if not r["fretted"]])}
        bv = defaultdict(list)
        for r in rows:
            bv[r["video_id"]].append(r)
        res["by_video"] = {v: agg(rs) for v, rs in sorted(bv.items())}
        res["wrong_choice_types"] = dict(Counter(r["wrong_type"] for r in rows if r["wrong_type"]))
        result["files"][f.name] = res
        o = res["overall"]
        print(f"\n== {f.name}  (chance 25%)")
        print(f"coverage {fmt(o['coverage'])} ({o['answered']}/{o['n']})  acc|answered {fmt(o['acc_answered'])}  acc overall {fmt(o['acc_overall'])}")
        print(f"{'group':<18}{'n':>5}{'answ':>6}{'acc|ans':>9}{'acc|all':>9}")
        for name, a in [*res["by_fretted"].items(), *res["by_video"].items()]:
            print(f"{name:<18}{a['n']:>5}{a['answered']:>6}{fmt(a['acc_answered']):>9}{fmt(a['acc_overall']):>9}")
        print("wrong-choice types:", res["wrong_choice_types"] or "none")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
