"""Learn the arrangement stage's models from train-split lessons (+ GuitarSet players 00-03) -> models/arrange/.

    PYTHONPATH=src .venv/bin/python scripts/train_arrange.py

shapes.json  voicings per on-screen chord name (shape diagrams of train lessons, capo-relative, checked against the
             chord's tones), movable patterns (no open strings) per quality/bass, chord-name and capo frequencies,
             lambda = 1 / mean |position change| between consecutive taught shapes.
role.json    logistic regression rhythm (0) vs lead (1) on 2 s windows of listening-model notes:
             lessons: rhythm = inside an on-screen chord span; lead = >= 1 tab note/s with no chord span or strum;
             GuitarSet: comp = rhythm, solo = lead. Threshold: best balanced accuracy on dev (dev lessons, player 04).
             Test accuracy (test lessons, player 05) is written to results/arrangement.json by eval_arrange.py.
models/arrange/ is gitignored (derived from screen labels).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

OUT = ROOT / "models/arrange"
LAB = cd.CACHE / "labels"


def seg_capo(lab, t):
    for s in lab["segments"]:
        if s["t"] <= t < s["t_end"]:
            return max(0, int(s["shift"])) if s.get("kept") else None
    return 0


def shapes(train_ids):
    voic = defaultdict(Counter)
    pats = defaultdict(Counter)
    names = Counter()
    capos = Counter()
    moves = []
    stats = Counter()
    for vid in train_ids:
        lab = json.loads((LAB / f"lesson_{vid}.json").read_text())
        rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
        chords = [r for r in rows if r["kind"] == "chord"]
        for c in chords:
            p = cv.parse_name(c["name"])
            if p and p[0] is not None:
                names[cv.display(p)] += 1
        for s in lab["segments"]:
            if s.get("kept"):
                capos[max(0, int(s["shift"]))] += 1
        prev = None
        for r in sorted((r for r in rows if r["kind"] == "shape"), key=lambda r: r["t"]):
            stats["rows"] += 1
            mid = 0.5 * (r["t"] + r["t_end"])
            nm = [c["name"] for c in chords if c["t"] <= mid < c["t_end"]]
            if not nm:
                stats["no_chord_name"] += 1
                continue
            w = cv.parse_name(nm[0])
            capo = seg_capo(lab, mid)
            if not w or w[0] is None or capo is None:
                stats["unparsed_or_dropped_segment"] += 1
                continue
            rel = []
            bad = False
            for st in ar.LOW_FIRST:
                v = r["strings"].get(str(st)) or {}
                if v.get("mark") == "o":
                    rel.append(0)
                elif v.get("fret") is None or v.get("mark") == "x":
                    rel.append(None)
                else:
                    f = int(v["fret"]) - capo
                    if f < 0:
                        bad = True
                    rel.append(f)
            rel = tuple(rel)
            if bad or not ar.shape_ok(rel, w):
                stats["fails_tone_check"] += 1
                continue
            stats["kept"] += 1
            voic[cv.display(w)][rel] += 1
            if all(f is None or f >= 1 for f in rel):
                lr = ar.lowest_root(rel, w)
                if lr:
                    i, f0 = lr
                    pats[ar.movable_key(w)][(tuple(None if f is None else f - f0 for f in rel), i)] += 1
            if prev is not None and prev[1] != rel and r["t"] - prev[0] < 10:
                moves.append(abs(ar.position(rel) - ar.position(prev[1])))
            prev = (r["t_end"], rel)
    lam = 1.0 / max(0.5, float(np.mean(moves))) if moves else 0.5
    # capo scale beta: maximize the likelihood of each train lesson's own capo given its sounding chords
    # (leave-one-lesson-out chord-name counts)
    per_lesson = []
    for vid in train_ids:
        lab = json.loads((LAB / f"lesson_{vid}.json").read_text())
        own = Counter()
        snd = []
        for s in lab["spans"]:
            own[cv.display(cv.transpose(tuple(s["chord"]), -max(0, s["shift"])))] += 1
            snd.append(tuple(s["chord"]))
        caps = Counter(max(0, s["shift"]) for s in lab["spans"])
        if snd and caps:
            per_lesson.append((snd, caps.most_common(1)[0][0], own))
    beta_ll = {}
    for beta in (0.25, 0.5, 1, 2, 4, 8, 16, 32):
        sm = ar.ShapeModel({"voicings": {}, "patterns": {}, "name_freq": dict(names), "capo_freq": {str(k): v for k, v in capos.items()},
                            "lambda": lam, "capo_beta": beta})
        ll = 0.0
        for snd, true_c, own in per_lesson:
            nf = names - own
            cap = sm.capo_freq.copy()
            cap[true_c] = cap.get(true_c, 1) - 1      # leave this lesson's capo out of the prior too
            sm.capo_freq = cap
            sc = sm.capo_scores(snd, name_freq=nf)
            sm.capo_freq = {int(k): v for k, v in capos.items()}
            z = np.logaddexp.reduce(list(sc.values()))
            ll += sc.get(true_c, -1e9) - z
        beta_ll[beta] = round(float(ll), 3)
    beta = max(beta_ll, key=beta_ll.get)
    return {"voicings": {k: [[list(fr), c] for fr, c in v.most_common()] for k, v in voic.items()},
            "patterns": {k: [[list(fr), i, c] for (fr, i), c in v.most_common()] for k, v in pats.items()},
            "name_freq": dict(names), "capo_freq": {str(k): v for k, v in capos.items()}, "lambda": round(lam, 4), "capo_beta": beta, "capo_beta_loglik": beta_ll,
            "mean_position_move": round(float(np.mean(moves)), 3) if moves else None, "n_moves": len(moves),
            "stats": dict(stats), "lessons": train_ids}


def lesson_windows(vid, lm, win=2.0):
    lab = json.loads((LAB / f"lesson_{vid}.json").read_text())
    rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
    notes = lm.detect(cd.audio_for(vid), f"chordeval-lesson_{vid}")
    spans = [(s["t"], s["t_end"]) for s in lab["spans"]]
    chord_any = [(r["t"], r["t_end"]) for r in rows if r["kind"] == "chord"]
    strums = np.array(sorted(r["t"] for r in rows if r["kind"] == "strum"))
    tabs = np.array(sorted(r["t"] for r in rows if r["kind"] == "tab_note"))
    X, y = [], []
    dur = lab["duration"]
    for t0 in np.arange(0, dur - win, win):
        t1 = t0 + win
        cov = sum(max(0, min(b, t1) - max(a, t0)) for a, b in spans) / win
        anych = any(min(b, t1) > max(a, t0) for a, b in chord_any)
        ntab = np.sum((tabs >= t0) & (tabs < t1))
        nst = np.sum((strums >= t0) & (strums < t1))
        if cov >= 0.5:
            lab_ = 0
        elif not anych and nst == 0 and ntab >= win:
            lab_ = 1
        else:
            continue
        X.append(ar.role_features(notes, t0, t1))
        y.append(lab_)
    return X, y


def gs_windows(stem, lm, win=2.0):
    notes = lm.detect(cd.gs_audio(stem), f"chordeval-gs_{stem}")
    lab = json.loads((LAB / f"gs_{stem}.json").read_text())
    y = 1 if lab["mode"] == "solo" else 0
    X = [ar.role_features(notes, t0, t0 + win) for t0 in np.arange(0, lab["duration"] - win, win)]
    return X, [y] * len(X)


def role_data(split, lm):
    sides = cd.splits()
    Xl, yl, Xg, yg = [], [], [], []
    for vid in cd.used_ids():
        if sides.get(vid) == split:
            X, y = lesson_windows(vid, lm)
            Xl += X
            yl += y
    for p in cd.gs_files():
        if cd.gs_split(p.name) == split:
            X, y = gs_windows(p.stem, lm)
            Xg += X
            yg += y
    return np.array(Xl), np.array(yl), np.array(Xg), np.array(yg)


def bal_acc(y, p, thr):
    yh = (p >= thr).astype(int)
    accs = [np.mean(yh[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(accs)) if accs else 0.0


def main():
    from sklearn.linear_model import LogisticRegression
    OUT.mkdir(parents=True, exist_ok=True)
    sides = cd.splits()
    train_ids = [v for v in cd.used_ids() if sides.get(v) == "train" and (LAB / f"lesson_{v}.json").exists()]
    sh = shapes(train_ids)
    (OUT / "shapes.json").write_text(json.dumps(sh))
    print("shapes", sh["stats"], "names", len(sh["voicings"]), "patterns", len(sh["patterns"]), "lambda", sh["lambda"], flush=True)
    lm = tx.ListeningModel(tx.load_config())
    Xl, yl, Xg, yg = role_data("train", lm)
    X = np.concatenate([Xl, Xg])
    y = np.concatenate([yl, yg])
    w = np.concatenate([np.full(len(yl), 0.5 / max(1, len(yl))), np.full(len(yg), 0.5 / max(1, len(yg)))]) * len(y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit((X - mu) / sd, y, sample_weight=w)
    model = {"features": ar.ROLE_FEATS, "mean": mu.tolist(), "std": sd.tolist(), "coef": clf.coef_[0].tolist(),
             "intercept": float(clf.intercept_[0]), "train": {"lesson_windows": int(len(yl)), "lesson_lead": int(yl.sum()),
                                                                "gs_windows": int(len(yg)), "gs_lead": int(yg.sum())}}
    rm = ar.RoleModel(model)
    dl, dyl, dg, dyg = role_data("dev", lm)
    pdl, pdg = rm.p_lead(dl), rm.p_lead(dg)
    thrs = np.round(np.arange(0.2, 0.81, 0.05), 2)
    sc = {float(t): round(0.5 * (bal_acc(dyl, pdl, t) + bal_acc(dyg, pdg, t)), 4) for t in thrs}
    model["threshold"] = max(sc, key=sc.get)
    model["dev"] = {"balanced_acc_by_thr": sc, "lesson_windows": int(len(dyl)), "gs_windows": int(len(dyg)),
                    "lesson_bal_acc": round(bal_acc(dyl, pdl, model["threshold"]), 4), "gs_bal_acc": round(bal_acc(dyg, pdg, model["threshold"]), 4)}
    (OUT / "role.json").write_text(json.dumps(model, indent=1))
    print("role", model["train"], model["dev"], "thr", model["threshold"], flush=True)


if __name__ == "__main__":
    main()
