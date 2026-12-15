"""Round-3 chord model comparison and selection -> results/chord-round3.json (numbers only).

    PYTHONPATH=src .venv/bin/python scripts/chord_round3.py --runs c4-notab r3-a0 r3-a1 c7 c7-s1 c7-s2 ... \
        [--fused c7@0.25 c7@0.5] [--final c7]

Reads outputs/cache/chords/eval-<run>-<split>.json (scripts/eval_chords.py; a fused entry run@w reads
eval-<run>-fuse<w>-<split>.json). Selection rule (fixed before any round-3 number was seen):
  score  mean majmin over the full-band dev sets only: orig_weak dev, plus tab_fullband dev when it has >= 10 files;
  guard  GuitarSet comp dev and GZ2H dev (gz2h_all) majmin may each drop at most 0.02 vs c4-notab;
  dev only; test numbers are reported for the final candidates but never used to choose.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402

BASE = "c4-notab"
GUARD = ("gs_comp", "gz2h_all")
GUARD_DROP = 0.02
TAB_MIN_FILES = 10


def eval_path(name, split):
    if "@" in name:
        run, w = name.split("@")
        return cd.CACHE / f"eval-{run}-fuse{w}-{split}.json"
    return cd.CACHE / f"eval-{name}-{split}.json"


def load(name, split):
    p = eval_path(name, split)
    return json.loads(p.read_text()) if p.exists() else None


def slim(res):
    return {m: {s: {k: {"acc": v["acc"], "ci95": v["ci95"], "seconds": v["seconds"], "files": v["files"]}
                    for k, v in r.items()} for s, r in sets.items()} for m, sets in res.items()}


def acc(cn, s, k="majmin"):
    return cn.get(s, {}).get(k, {}).get("acc")


def selection_score(cn):
    """(score, sets used) by the round-3 rule."""
    sets = ["orig_weak"]
    if cn.get("tab_fullband", {}).get("majmin", {}).get("files", 0) >= TAB_MIN_FILES:
        sets.append("tab_fullband")
    vals = [acc(cn, s) for s in sets if acc(cn, s) is not None]
    return (round(float(np.mean(vals)), 4) if len(vals) == len(sets) else None), sets


def guard_ok(cn, base_cn):
    out = {}
    for s in GUARD:
        a, b = acc(cn, s), acc(base_cn, s)
        out[s] = {"acc": a, "base": b, "ok": a is not None and b is not None and a >= b - GUARD_DROP}
    return all(v["ok"] for v in out.values()), out


def select(rows):
    """rows: {name: {"score": x, "guard_ok": bool}} -> best eligible name (ties: first listed)."""
    best = None
    for n, r in rows.items():
        if r.get("score") is None or not r.get("guard_ok"):
            continue
        if best is None or r["score"] > rows[best]["score"]:
            best = n
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--fused", nargs="*", default=[])
    ap.add_argument("--final", help="the selected model (after the test run); reported only")
    ap.add_argument("--notes", nargs="*", default=[])
    ap.add_argument("--out", default="results/chord-round3.json")
    a = ap.parse_args(argv)
    base = load(BASE, "dev")
    base_cn = base["results"]["chordnet"] if base else {}
    out = {"what": __doc__.strip().split("\n\n")[1], "notes": a.notes, "final": a.final, "runs": {}}
    for name in a.runs + a.fused:
        d, t = load(name, "dev"), load(name, "test")
        run = name.split("@")[0]
        lp = ROOT / "models/chords" / run / "log.json"
        row = {}
        if lp.exists():
            lg = json.loads(lp.read_text())
            row["args"] = lg["meta"]["args"]
            row["full_sources"] = lg["meta"].get("full_sources")
            row["full_minutes"] = lg["meta"].get("full_minutes")
        if d:
            cn = d["results"].get("chordnet", {})
            row["score"], row["score_sets"] = selection_score(cn)
            row["guard_ok"], row["guard"] = guard_ok(cn, base_cn)
            row["dev"] = slim(d["results"])
            row["decode_params"] = d["params"]
        if t:
            row["test"] = slim(t["results"])
            if "pairs" in t:
                row["test_pairs"] = t["pairs"]
        out["runs"][name] = row
    out["selected_on_dev"] = select({n: r for n, r in out["runs"].items()})
    base = {}
    for name, split, f, m in (("madmom", "dev", "eval-baselines-dev", "madmom"), ("template_hmm", "dev", "eval-baselines-dev", "template_hmm"),
                              ("madmom", "test", "eval-madmom-test", "madmom"), ("template_hmm", "test", "eval-c7-fuse0.75-test", "template_hmm")):
        p = cd.CACHE / f"{f}.json"
        if p.exists():
            res = json.loads(p.read_text())["results"]
            if m in res:
                base.setdefault(name, {})[split] = slim({m: res[m]})[m]
                if split == "dev":
                    base[name]["score"] = selection_score(res[m])[0]
    out["baselines"] = base
    seeds = {}
    for n, r in out["runs"].items():
        stem = n.split("@")[0].rsplit("-s", 1)[0] if "-s" in n and n.rsplit("-s", 1)[1].isdigit() else n.split("@")[0]
        if "@" not in n and r.get("score") is not None:
            seeds.setdefault(stem, []).append(r["score"])
    out["seed_spread"] = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4),
                              "min": min(v), "max": max(v)} for k, v in seeds.items() if len(v) > 1}
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    for n, r in out["runs"].items():
        print(f"{n:16s} score {r.get('score')} guard {r.get('guard_ok')} "
              + " ".join(f"{s} {v['acc']}" for s, v in (r.get('guard') or {}).items()))
    print("selected on dev:", out["selected_on_dev"], "seed spread:", out["seed_spread"])


if __name__ == "__main__":
    main()
