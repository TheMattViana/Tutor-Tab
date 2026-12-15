"""Round 6: full-band dev set v2 (round-3 frozen list + the new dev chord_audio_pair originals that pass the
alignment check), re-scoring of the existing models on it, file-bootstrap intervals -> results (ids, counts, scores).

    PYTHONPATH=src .venv/bin/python scripts/chord_round6.py freeze     # -> results/chord-round6-devset.json
    PYTHONPATH=src .venv/bin/python scripts/chord_round6.py report --runs ... --fused ... [--out results/chord-round6.json]

freeze is run once, after scripts/weak_labels.py (model route) on the new dev pairs and before any model is scored
on the new list. report reads outputs/cache/chords/eval-<run>[-fuse<w>]-dev6.json (scripts/eval_chords.py
--devset results/chord-round6-devset.json --per-file) and eval-baselines-dev6.json.
Selection rule and guard are the round-3 ones (scripts/chord_round3.py): score = mean of orig_weak and tab_fullband
dev majmin (tab_fullband = held labels since round 5); guard: gs_comp and gz2h_all majmin >= c4-notab - 0.02.
Intervals: 95 % file bootstrap (files resampled within each set, 2000 draws); a paired difference resamples the
same files for both systems.
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_data as cd  # noqa: E402

GH = ROOT.parent
R3 = ROOT / "results/chord-round3-devset.json"
OUT = ROOT / "results/chord-round6-devset.json"
NEW_IDS = ROOT / "outputs/cache/runlogs/r6_dev_ids.txt"
SCORE_SETS = ("orig_weak", "tab_fullband")
GUARD = ("gs_comp", "gz2h_all")
GUARD_DROP = 0.02
BASE = "c4-notab"
NB = 2000


def fail_reason(s):
    """Why a new dev pair did not pass (weak_labels.py's alignment check)."""
    if s is None:
        return "no lesson spans: c4-notab kept no confident, speech-free span of the lesson"
    if s["labelled_s"] <= 0:
        return "aligner placed no lesson phrase on the recording"
    chk = s.get("label_check") or {}
    if chk.get("n", 0) < 5:
        return "fewer than 5 aligned spans"
    if chk.get("top1", 0) < 0.5:
        return "chroma check: aligned label is the best-fitting template on < 50 % of spans"
    return "unclear transposition (shift margin < 0.02)"


def cmd_freeze(a):
    if OUT.exists() and not a.force:
        sys.exit(f"{OUT} exists (frozen); --force to rebuild")
    r3 = json.loads(R3.read_text())
    songs = json.loads((ROOT / "results/weak-labels-model.json").read_text())["songs"]
    chan = {}
    for r in csv.DictReader(open(GH / "gta-data/data/registry/song_pairs.csv")):
        chan.setdefault(r["original_id"], r["lesson_channel"])
    new_ids = [x.strip() for x in open(NEW_IDS) if x.strip()]
    passed, failed = {}, {}
    for oid in new_ids:
        s = songs.get(oid)
        p = cd.CACHE / "weak_model" / f"orig_{oid}.json"
        j = json.loads(p.read_text()) if p.exists() else None
        if s and s.get("verified") and j and j.get("verified") and j.get("split") == "dev" and j.get("spans"):
            passed[f"rec_{oid}"] = {"route": "model", "source": j.get("source"), "lesson": j["lesson"], "channel": chan.get(oid),
                                    "pair_confidence": j.get("pair_confidence"),
                                    "seconds": round(sum(b - x for x, b, _ in j["spans"]), 1), "spans": len(j["spans"]),
                                    "label_check": s.get("label_check")}
        else:
            failed[oid] = {"channel": chan.get(oid), "reason": fail_reason(s), "pair_confidence": (s or {}).get("pair_confidence"),
                           "label_check": (s or {}).get("label_check"), "labelled_s": (s or {}).get("labelled_s")}
    old = dict(r3["orig_weak_dev"])
    for k in old:
        oid = k[4:]
        for d in ("weak", "weak_model"):
            p = cd.CACHE / d / f"orig_{oid}.json"
            if p.exists() and json.loads(p.read_text()).get("verified"):
                j = json.loads(p.read_text())
                old[k] = {**(old[k] or {}), "channel": chan.get(oid), "seconds": round(sum(b - x for x, b, _ in j["spans"]), 1),
                          "spans": len(j["spans"])}
                break

    def pooled(rows):
        rows = [r["label_check"] for r in rows if r.get("label_check") and r["label_check"].get("n")]
        n = sum(r["n"] for r in rows)
        return {"originals": len(rows), "spans_checked": n,
                "top1": round(sum(r["top1"] * r["n"] for r in rows) / n, 4) if n else None,
                "top2": round(sum(r["top2"] * r["n"] for r in rows) / n, 4) if n else None}
    rev = subprocess.run(["git", "-C", str(GH / "gta-data"), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    out = {"what": "full-band dev set v2: the round-3 frozen list plus the new dev chord_audio_pair originals (model route, "
                   "c4-notab reading the lesson audio) that pass the alignment check; ids and counts only",
           "frozen_at_gta_data": rev, "split_version": json.loads((GH / "gta-data/data/eval/split_v2.json").read_text()).get("version"),
           "base": "results/chord-round3-devset.json",
           "orig_weak_dev": {**{k: {**(v or {}), "new": False} for k, v in old.items()}, **{k: {**v, "new": True} for k, v in passed.items()}},
           "tab_fullband_dev": r3["tab_fullband_dev"], "tab_solo_dev": r3.get("tab_solo_dev", []),
           "counts": {"new_pairs_run": len(new_ids), "passed": len(passed), "failed": len(failed),
                      "failed_by_reason": dict(Counter(v["reason"] for v in failed.values())),
                      "orig_weak_old": len(old), "orig_weak_new": len(passed), "orig_weak_total": len(old) + len(passed),
                      "minutes_old": round(sum((v or {}).get("seconds", 0) for v in old.values()) / 60, 2),
                      "minutes_new": round(sum(v["seconds"] for v in passed.values()) / 60, 2),
                      "new_by_channel": dict(Counter(v["channel"] for v in passed.values())),
                      "new_minutes_by_channel": {c: round(sum(v["seconds"] for v in passed.values() if v["channel"] == c) / 60, 2)
                                                 for c in sorted({v["channel"] for v in passed.values()}, key=str)},
                      "failed_by_channel": dict(Counter(v["channel"] for v in failed.values())),
                      "chroma_check_new_kept": pooled(list(passed.values())),
                      "chroma_check_note": "label_check is also part of the pass rule (top1 >= .5), so the kept spans' fit is "
                                           "biased upward by the selection"},
           "failed": failed}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["counts"], indent=1))


# ---------------------------------------------------------------- report

def eval_path(name):
    if "@" in name:
        run, w = name.split("@")
        return cd.CACHE / f"eval-{run}-fuse{w}-dev6.json"
    return cd.CACHE / f"eval-{name}-dev6.json"


def set_arrays(pf, st, ids=None):
    f = pf.get(st, {})
    ids = sorted(f) if ids is None else ids
    s = np.array([f[i]["majmin"]["s"] if i in f else 0.0 for i in ids])
    h = np.array([f[i]["majmin"]["hit"] if i in f else 0.0 for i in ids])
    return ids, s, h


def score_from(pf, sets=SCORE_SETS, subset=None):
    vals = []
    for st in sets:
        ids, s, h = set_arrays(pf, st)
        if subset is not None and st in subset:
            m = np.array([i in subset[st] for i in ids])
            s, h = s[m], h[m]
        if s.sum() <= 0:
            return None
        vals.append(h.sum() / s.sum())
    return float(np.mean(vals))


def boot(pfs, sets=SCORE_SETS, nb=NB, seed=0, subset=None):
    """pfs: list of per-file dicts (same files). Returns per-draw scores (nb, len(pfs)) by resampling files within sets."""
    rng = np.random.default_rng(seed)
    ids = {}
    for st in sets:
        ks = sorted(pfs[0].get(st, {}))
        if subset is not None and st in subset:
            ks = [k for k in ks if k in subset[st]]
        ids[st] = ks
    arr = {st: [set_arrays(pf, st, ids[st])[1:] for pf in pfs] for st in sets}
    out = np.zeros((nb, len(pfs)))
    for b in range(nb):
        vals = np.zeros((len(sets), len(pfs)))
        for si, st in enumerate(sets):
            j = rng.integers(0, len(ids[st]), len(ids[st]))
            for k in range(len(pfs)):
                s, h = arr[st][k]
                vals[si, k] = h[j].sum() / max(1e-9, s[j].sum())
        out[b] = vals.mean(0)
    return out


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def cmd_report(a):
    dv = json.loads(OUT.read_text())
    new_keys = {k for k, v in dv["orig_weak_dev"].items() if v.get("new")}
    old_keys = {k for k, v in dv["orig_weak_dev"].items() if not v.get("new")}
    rows, pfs = {}, {}
    base = json.loads(eval_path(BASE).read_text())["results"]["chordnet"]
    names = a.runs + a.fused
    for n in names:
        p = eval_path(n)
        if not p.exists():
            print("missing", p)
            continue
        e = json.loads(p.read_text())
        cn, pf = e["results"]["chordnet"], e["per_file"]["chordnet"]
        pfs[n] = pf
        g = {s: {"acc": cn.get(s, {}).get("majmin", {}).get("acc"), "base": base.get(s, {}).get("majmin", {}).get("acc")} for s in GUARD}
        for s in g.values():
            s["ok"] = s["acc"] is not None and s["acc"] >= s["base"] - GUARD_DROP
        rows[n] = {"score": score_from(pf), "guard_ok": all(v["ok"] for v in g.values()), "guard": g,
                   "sets": {s: cn.get(s, {}).get("majmin") for s in ("orig_weak", "tab_fullband", "tab_fullband_all", "gs_comp", "gz2h_all")},
                   "orig_weak_old": score_from(pf, ("orig_weak",), {"orig_weak": old_keys}),
                   "orig_weak_new": score_from(pf, ("orig_weak",), {"orig_weak": new_keys}),
                   "score_round3_files_only": score_from(pf, SCORE_SETS, {"orig_weak": old_keys})}
        bs = boot([pf])[:, 0]
        rows[n]["score_ci95"] = ci(bs)
        rows[n]["score"] = round(rows[n]["score"], 4)
        for k in ("orig_weak_old", "orig_weak_new", "score_round3_files_only"):
            rows[n][k] = None if rows[n][k] is None else round(rows[n][k], 4)
    bl = {}
    bp = cd.CACHE / "eval-baselines-dev6.json"
    if bp.exists():
        e = json.loads(bp.read_text())
        for m in ("madmom", "template_hmm"):
            if m in e.get("per_file", {}):
                pf = e["per_file"][m]
                bl[m] = {"score": round(score_from(pf), 4), "score_ci95": ci(boot([pf])[:, 0]),
                         "orig_weak": e["results"][m].get("orig_weak", {}).get("majmin"),
                         "tab_fullband": e["results"][m].get("tab_fullband", {}).get("majmin"),
                         "orig_weak_old": round(score_from(pf, ("orig_weak",), {"orig_weak": old_keys}), 4),
                         "orig_weak_new": round(score_from(pf, ("orig_weak",), {"orig_weak": new_keys}), 4)}
                pfs["baseline:" + m] = pf

    def eligible(cands):
        c = [n for n in cands if n in rows and rows[n]["guard_ok"] and rows[n]["score"] is not None]
        return max(c, key=lambda n: rows[n]["score"]) if c else None

    def pair(x, y, subset=None):
        if x not in pfs or y not in pfs:
            return None
        b = boot([pfs[x], pfs[y]], subset=subset)
        d = b[:, 0] - b[:, 1]
        sx, sy = score_from(pfs[x], subset=subset), score_from(pfs[y], subset=subset)
        return {"a": x, "b": y, "diff": round(sx - sy, 4), "ci95": ci(d), "p_a_better": round(float((d > 0).mean()), 4)}
    r3_set = [n for n in a.round3 if n in rows]
    r4_set = [n for n in a.round4 if n in rows]
    out = {"what": __doc__.strip().split("\n\n")[0], "devset": dv["counts"], "rule": "round-3 rule and guard; tab_fullband = held labels",
           "runs": rows, "baselines": bl,
           "choice": {"round3_candidates": r3_set, "round3_pick_on_v2": eligible(r3_set), "round3_pick_was": "c7@0.75",
                      "round4_candidates": r4_set, "round4_pick_on_v2": eligible(r4_set), "round4_pick_was": "c8-s1@0.75",
                      "all_pick_on_v2": eligible(list(rows))},
           "pairs": [p for p in (pair(x, y) for x, y in (q.split(":") for q in a.pairs)) if p],
           "pairs_new_files_only": [p for p in (pair(x, y, {"orig_weak": new_keys}) for x, y in (q.split(":") for q in a.pairs)) if p]}
    seeds = {}
    for n, r in rows.items():
        st = n.split("@")
        fam = st[0].rsplit("-s", 1)[0] if "-s" in st[0] and st[0].rsplit("-s", 1)[1].isdigit() else st[0]
        seeds.setdefault(fam + ("@" + st[1] if len(st) > 1 else ""), []).append(r["score"])
    out["seed_means"] = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for k, v in seeds.items() if len(v) > 1}
    Path(ROOT / a.out).write_text(json.dumps(out, indent=1))
    for n, r in rows.items():
        print(f"{n:14s} {r['score']} {r['score_ci95']} guard {r['guard_ok']} old {r['orig_weak_old']} new {r['orig_weak_new']} tab {r['sets']['tab_fullband']['acc'] if r['sets']['tab_fullband'] else None}")
    for m, r in bl.items():
        print(m, r["score"], r["score_ci95"], "old", r["orig_weak_old"], "new", r["orig_weak_new"])
    print(json.dumps(out["choice"]))
    for p in out["pairs"]:
        print(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--fused", nargs="*", default=[])
    r.add_argument("--round3", nargs="*", default=[])
    r.add_argument("--round4", nargs="*", default=[])
    r.add_argument("--pairs", nargs="*", default=[], help="a:b paired score differences")
    r.add_argument("--out", default="results/chord-round6.json")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
