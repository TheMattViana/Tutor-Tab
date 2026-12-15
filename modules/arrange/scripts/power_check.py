"""Round 5: power chord vs triad on the frozen power dev set (results/power-devset.json).

    PYTHONPATH=src .venv/bin/python scripts/power_check.py train          # fit the third check (train side only)
    PYTHONPATH=src .venv/bin/python scripts/power_check.py eval --runs c8-s1 c9-s1 [--check]

Design B, the third check (tutortab.power_check): for a decoded maj/min span, is a third sounding? Gradient-boosted
trees on the span-mean chroma rotated to the span's root (treble, guitar register C3-B4, bass register) and the
detected notes' pitch classes (stored Basic Pitch notes here; the pipeline passes its own notes), fitted
on train-side spans only: held tab-rule labels of train tab videos (minus the power dev extension) and GZ2H train
lesson chords (>= 1 s, sounding names), classes 5 vs maj/min. The threshold is the best out-of-fold F1 on train.
Design A is a chord model trained with the power-chord-bearing held tab labels (its quality head already has "5").
Metrics on the dev set's reference spans (maj, min, 5), system chord at the span midpoint:
  pt_f1   power-vs-triad F1 (positive: 5), over spans where the system names a chord
  pq_acc  root + quality over maj / min / 5 (system qualities reduced: 7, maj7, maj6 -> maj; min7, min6 -> min)
  plus root accuracy and majmin on the triad spans (a renamed triad counts wrong). The usual majmin guard comes from scripts/eval_chords.py (--power-check).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import power_check as pc  # noqa: E402

DEVSET = cd.CACHE / "power_devset_spans.json"     # written by scripts/power_devset.py (labels stay in the cache)
EXCL = ROOT / "outputs/cache/runlogs/power_dev_exclude.txt"
MODEL = ROOT / "models/chords/power_check.json"
RED = {"maj": "maj", "7": "maj", "maj7": "maj", "maj6": "maj", "min": "min", "min7": "min", "min6": "min", "5": "5"}


def audio_of(key):
    kind, vid = key.split("_", 1)
    if kind == "gs":
        return cd.gs_audio(vid)
    return cd.audio_for(vid)


def train_spans():
    excl = {x.strip() for x in open(EXCL) if x.strip()}
    out = []
    for p in sorted((cd.CACHE / "tablabels").glob("tab_*.json")):
        j = json.loads(p.read_text())
        if j.get("split") != "train" or p.stem in excl or not j["spans"]:
            continue
        sp = [(a, b, c) for a, b, c in cd.held_spans(j) if c[0] is not None and c[1] in ("maj", "min", "5")]
        if sp:
            out.append((p.stem, sp))
    sides = cd.splits()
    for vid in cd.used_ids():
        lf = cd.CACHE / "labels" / f"lesson_{vid}.json"
        if sides.get(vid) != "train" or not lf.exists():
            continue
        sp = [(r["t"], r["t_end"], tuple(r["chord"])) for r in json.loads(lf.read_text())["spans"]
              if r["chord"][0] is not None and r["chord"][1] in ("maj", "min", "5") and r["t_end"] - r["t"] >= 1.0]
        if sp:
            out.append((f"lesson_{vid}", sp))
    return out


def bp_notes(key):
    """Stored Basic Pitch notes of a video (gta-data/data/notes/<id>.csv) as (n, 3), or None."""
    import csv
    p = ROOT.parent / "gta-data/data/notes" / f"{key.split('_', 1)[1]}.csv"
    if not p.exists():
        return None
    rows = [r for r in csv.reader(open(p)) if r and not r[0].startswith("start")]
    return np.array([(float(r[0]), float(r[1]), int(r[2])) for r in rows], float).reshape(-1, 3)


def featurize(files):
    X, y, g = [], [], []
    for key, sp in files:
        a = audio_of(key)
        if a is None:
            continue
        C = cd.features(key, Path(a))
        nt = bp_notes(key)
        for t0, t1, c in sp:
            f = pc.span_features(C, t0, t1, c[0], nt)
            if f is not None:
                X.append(f)
                y.append(int(c[1] == "5"))
                g.append(key)
    return np.array(X), np.array(y), np.array(g)


def cmd_train(a):
    import pickle
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    files = train_spans()
    X, y, g = featurize(files)
    # out-of-fold probabilities, folds by file, for the threshold
    keys = sorted(set(g))
    fold = {k: i % 5 for i, k in enumerate(keys)}
    oof = np.zeros(len(y))
    for f in range(5):
        tr = np.array([fold[k] != f for k in g])
        m = HGB(max_iter=200, random_state=0).fit(X[tr], y[tr])
        oof[~tr] = m.predict_proba(X[~tr])[:, 1]
    best, best_acc = (0.5, -1), (0.5, -1)
    for thr in np.arange(0.05, 0.991, 0.01):
        p = oof >= thr
        tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        acc = float((p == (y == 1)).mean())
        if f1 > best[1]:
            best = (float(round(thr, 2)), float(f1))
        if acc > best_acc[1]:
            best_acc = (float(round(thr, 2)), acc)
    m = HGB(max_iter=200, random_state=0).fit(X, y)
    MODEL.with_suffix(".pkl").write_bytes(pickle.dumps(m))
    MODEL.write_text(json.dumps({"classifier": "HistGradientBoostingClassifier(max_iter=200)", "notes": "Basic Pitch (stored)", "thr": best_acc[0] if a.thr == "acc" else best[0],
                                 "thr_f1": best[0], "thr_acc": best_acc[0], "oof_acc": round(best_acc[1], 4), "thr_rule": a.thr,
                                 "features": pc.FEATURES, "train_spans": int(len(y)), "train_power": int(y.sum()),
                                 "train_files": len(keys), "oof_f1": round(best[1], 4)}, indent=1))
    print("train spans", len(y), "power", int(y.sum()), "files", len(keys), "oof F1", round(best[1], 4), "thr_f1", best[0],
          "oof acc", round(best_acc[1], 4), "thr_acc", best_acc[0])


def system_segments(run, key, audio, check):
    import eval_chords as ec
    from tutortab import chord_model as cm
    dec = json.loads((ROOT / "models/chords" / run / "decode.json").read_text())
    if W_FUSE is not None:
        dec["params"] = {**dec["params"], "w_fuse": W_FUSE}
    net = system_segments.nets.get(run)
    if net is None:
        net, _ = cm.load(ROOT / "models/chords" / run / "best.pt")
        system_segments.nets[run] = net
    it = {"key": key, "audio": str(audio), "beats": ec.BEATS / f"{key}.npz"}
    C = cd.features(key, Path(audio))
    segs = ec.run_chordnet(ec.post_cache(net, run, key, audio), it, len(C) / cd.FPS, dec["params"],
                           ec.state_prior(dec["transitions"]), True, run)
    if segs and check is not None:
        segs = pc.apply(segs, C, check, notes=bp_notes(key))
    return segs or []


system_segments.nets = {}
W_FUSE = None        # --w-fuse: override the run's fusion weight


def score(dev, segfn):
    by = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "pq": 0, "root": 0, "n": 0, "mm": 0, "n_mm": 0})
    for key, f in dev.items():
        segs = segfn(key)
        for t0, t1, c in f["spans"]:
            mid = 0.5 * (t0 + t1)
            e = next((s for s in segs if s[0] <= mid < s[1]), None)
            ec_ = tuple(e[2]) if e else (None, None, None)
            for grp in ("all", f["source"]):
                r = by[grp]
                r["n"] += 1
                r["n_mm"] += c[1] in ("maj", "min")
                if ec_[0] is None:
                    r["fn"] += c[1] == "5"
                    continue
                pq = RED.get(ec_[1])
                r["root"] += ec_[0] == c[0]
                r["pq"] += ec_[0] == c[0] and pq == c[1]
                r["mm"] += c[1] in ("maj", "min") and ec_[0] == c[0] and pq == c[1]
                if c[1] == "5":
                    r["tp" if pq == "5" else "fn"] += 1
                elif pq == "5":
                    r["fp"] += 1
    out = {}
    for grp, r in by.items():
        out[grp] = {"spans": r["n"], "pt_f1": round(2 * r["tp"] / max(1, 2 * r["tp"] + r["fp"] + r["fn"]), 4),
                    "pt_precision": round(r["tp"] / max(1, r["tp"] + r["fp"]), 4), "pt_recall": round(r["tp"] / max(1, r["tp"] + r["fn"]), 4),
                    "pq_acc": round(r["pq"] / max(1, r["n"]), 4),
                    "majmin_on_triad_spans": round(r["mm"] / max(1, r["n_mm"]), 4), "root_acc": round(r["root"] / max(1, r["n"]), 4)}
    return out


def cmd_eval(a):
    global W_FUSE
    W_FUSE = a.w_fuse
    dev = json.loads(DEVSET.read_text())
    check = pc.load(MODEL) if MODEL.exists() else None
    res = {}
    for run in a.runs:
        for use in ([False, True] if (a.check and check) else [False]):
            name = run + (f"@{a.w_fuse}" if a.w_fuse is not None else "") + ("+check" if use else "")
            res[name] = score(dev, lambda k: system_segments(run, k, audio_of(k), check if use else None))
            print(name, json.dumps(res[name]["all"]), flush=True)
    p = ROOT / "results/power-round5.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.setdefault("dev", {}).update(res)
    old["what"] = __doc__.strip().split("\n\n")[0]
    old["check_model"] = json.loads(MODEL.read_text()) if MODEL.exists() else None
    p.write_text(json.dumps(old, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--thr", default="acc", choices=["acc", "f1"], help="threshold rule on the out-of-fold train scores")
    e = sub.add_parser("eval")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--check", action="store_true")
    e.add_argument("--w-fuse", type=float)
    a = ap.parse_args(argv)
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
