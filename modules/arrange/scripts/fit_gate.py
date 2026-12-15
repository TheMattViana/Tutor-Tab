"""Fit the strum-vs-single-note texture gate and the band-path role model on GuitarSet (players 00-03), score on
player 04 -> models/arrange/{gate,role_band}.json, results/strum-gate.json.

    PYTHONPATH=src python scripts/fit_gate.py

Inputs: outputs/cache/gate_data/ from scripts/gate_data.py (Kong onset probabilities + broadband onset envelope for each
take, clean ("solo" path, sep_v2_s0) and mixed over train-side backing then Demucs guitar+other ("band" path, mix_s1)).
Player 05 (GuitarSet test side in tutortab.chord_data.gs_split) is never read.

Bars: the annotated GuitarSet downbeats. Labels come from the GuitarSet annotations, by a fixed rule (no hand labels):
  gate (texture)  annotated note onsets are grouped (onsets within 50 ms of a group's first onset); a group is chordal
                  when it has >= 3 notes on >= 3 strings. chordal share of the bar >= 0.5 -> 1 (strummed / block
                  chords), <= 0.2 with >= 2 groups -> 0 (single notes: fingerpicked arpeggios, picked lines); other
                  bars are left out.
  role            comp take -> rhythm, solo take -> lead (every bar with >= 1 annotated onset).
Features (tutortab.arrange.texture_features + two register features for the role model) come from the audio only.
Model selection (Kong event threshold, L2 strength): leave-one-player-out CV over players 00-03, balanced accuracy,
both paths weighted equally. The chosen setting is refit on 00-03 and scored ONCE on player 04 (held out).
Threshold: the CV-optimal probability threshold (balanced accuracy, pooled over CV folds).
Caveat: the Kong checkpoints saw GuitarSet players 00-03 (and 04 for checkpoint selection) in training, so their
onset probabilities are cleaner there than on unseen audio; player 04 was not trained on.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402

DATA = ROOT / "outputs/cache/gate_data"
EV_THRS = [0.05, 0.1, 0.2, 0.3]
NORMS = [None, 99.0]
NORM_MARGIN = 0.01          # kong_events norm_pct: none, or relative to the recording's 99th pct per-frame max
CS = [0.1, 1.0, 10.0]
PEAK_REL, PEAK_GAP = 0.3, 0.05          # broadband onset peaks for texture features (fixed a priori)
GROUP_TOL, CHORDAL_MIN = 0.05, 3
ROLE_EXTRA = ["mean_pitch", "low_share"]


def annotation(stem):
    d = json.loads((cd.GS_DIR / "annotation" / f"{stem}.jams").read_text())
    notes, beats = [], []
    for a in d["annotations"]:
        if a["namespace"] == "note_midi":
            s = int(a["annotation_metadata"]["data_source"])
            notes += [(float(o["time"]), float(o["value"]), s) for o in a["data"]]
        elif a["namespace"] == "beat_position":
            beats = [(float(o["time"]), int(o["value"]["position"])) for o in a["data"]]
    dur = float(d["file_metadata"]["duration"])
    downs = [t for t, p in beats if p == 1]
    bars = [(a, b) for a, b in zip(downs, downs[1:] + [dur])]
    return sorted(notes), bars


def gate_label(notes, t0, t1):
    ns = [n for n in notes if t0 <= n[0] < t1]
    if not ns:
        return None
    groups = []
    for n in ns:
        if groups and n[0] - groups[-1][0][0] <= GROUP_TOL:
            groups[-1].append(n)
        else:
            groups.append([n])
    ch = [len(g) >= CHORDAL_MIN and len({x[2] for x in g}) >= CHORDAL_MIN for g in groups]
    share = float(np.mean(ch))
    if share >= 0.5:
        return 1
    if share <= 0.2 and len(groups) >= 2:
        return 0
    return None


def register(events, t0, t1):
    ps = [p for t, pp in events if t0 <= t < t1 for p in pp]
    if not ps:
        return [0.0, 0.0]
    ps = np.array(ps, float)
    return [float(ps.mean() - 60) / 12, float(np.mean(ps < 52))]


def build_rows():
    takes = sorted(p.stem for p in cd.gs_files() if cd.gs_split(p.name) in ("train", "dev"))
    rows = []
    for st in takes:
        notes, bars = annotation(st)
        for path in ("solo", "band"):
            f = DATA / f"{st}.{path}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            on = z["on"].astype(np.float32)
            peaks = ar.onset_peaks(z["env"], 100.0, PEAK_REL, PEAK_GAP)
            evs = {(thr, nm): ar.kong_events(on, 100.0, thr, norm_pct=nm) for thr in EV_THRS for nm in NORMS}
            for t0, t1 in bars:
                if t1 - t0 < 0.5:
                    continue
                g = gate_label(notes, t0, t1)
                has = any(t0 <= n[0] < t1 for n in notes)
                if g is None and not has:
                    continue
                rows.append({"take": st, "player": st[:2], "path": path, "mode": "comp" if "_comp" in st else "solo",
                             "gate": g, "role": (0 if "_comp" in st else 1) if has else None,
                             "X": {k: ar.texture_features(evs[k], t0, t1, peaks, z["breadth"]) for k in evs},
                             "R": {k: register(evs[k], t0, t1) for k in evs}})
    return rows


def weights(sel):
    """Equal total weight per path (solo / band) and per class."""
    w = np.ones(len(sel))
    for path in ("solo", "band"):
        for c in (0, 1):
            m = np.array([r["path"] == path and r["_y"] == c for r in sel])
            if m.any():
                w[m] = 1.0 / m.sum()
    return w * len(sel) / w.sum()


def fit(X, y, w, C):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, y, sample_weight=w)
    return {"mean": mu.tolist(), "std": sd.tolist(), "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def predict(m, X):
    return 1 / (1 + np.exp(-(((X - np.array(m["mean"])) / np.array(m["std"])) @ np.array(m["coef"]) + m["intercept"])))


def bal_acc(y, yh):
    return float(np.mean([np.mean(yh[y == c] == c) for c in (0, 1) if np.any(y == c)]))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def feats(r, thr, task):
    return r["X"][thr] + (r["R"][thr] if task == "role" else [])


def task_rows(rows, task, paths):
    out = []
    for r in rows:
        y = r[task]
        if y is None or r["path"] not in paths:
            continue
        out.append({**r, "_y": y})
    return out


def select(rows, task, paths):
    tr = [r for r in task_rows(rows, task, paths) if r["player"] in ("00", "01", "02", "03")]
    grid = []
    for thr in [(t, nm) for t in EV_THRS for nm in NORMS]:
        for C in CS:
            P, Y, PATH = [], [], []
            for hold in ("00", "01", "02", "03"):
                a = [r for r in tr if r["player"] != hold]
                b = [r for r in tr if r["player"] == hold]
                m = fit(np.array([feats(r, thr, task) for r in a]), np.array([r["_y"] for r in a]), weights(a), C)
                P += list(predict(m, np.array([feats(r, thr, task) for r in b])))
                Y += [r["_y"] for r in b]
                PATH += [r["path"] for r in b]
            P, Y, PATH = np.array(P), np.array(Y), np.array(PATH)
            ths = np.round(np.arange(0.2, 0.81, 0.05), 2)
            sc = [np.mean([bal_acc(Y[PATH == pa], (P[PATH == pa] >= th).astype(int)) for pa in paths]) for th in ths]
            k = int(np.argmax(sc))
            grid.append({"ev_thr": thr[0], "ev_norm_pct": thr[1], "C": C, "cv_bal_acc": round(float(sc[k]), 4), "threshold": float(ths[k]),
                         "cv_bal_acc_at_0.5": round(float(sc[list(ths).index(0.5)]), 4),
                         "cv_auc": {pa: round(auc(Y[PATH == pa], P[PATH == pa]), 4) for pa in paths}})
    top = max(g["cv_bal_acc"] for g in grid)
    # recording-normalised events are preferred when within NORM_MARGIN of the best CV score: GuitarSet CV cannot
    # measure the transfer to band recordings, where the onset head is far less confident (rule revised after the first
    # evaluation on the non-test originals showed the un-normalised gate seeing almost no events there)
    pool = [g for g in grid if g["ev_norm_pct"] and g["cv_bal_acc"] >= top - NORM_MARGIN] or grid
    best = max(pool, key=lambda g: (g["cv_bal_acc"], -g["C"], g["ev_thr"]))
    best["key"] = (best["ev_thr"], best["ev_norm_pct"])
    m = fit(np.array([feats(r, best["key"], task) for r in tr]), np.array([r["_y"] for r in tr]), weights(tr), best["C"])
    te = [r for r in task_rows(rows, task, paths) if r["player"] == "04"]
    held = {}
    for pa in paths:
        s = [r for r in te if r["path"] == pa]
        y = np.array([r["_y"] for r in s])
        p = predict(m, np.array([feats(r, best["key"], task) for r in s]))
        yh = (p >= best["threshold"]).astype(int)
        held[pa] = {"n_bars": len(s), "n_pos": int(y.sum()), "accuracy": round(float(np.mean(yh == y)), 4),
                    "balanced_accuracy": round(bal_acc(y, yh), 4), "auc": round(auc(y, p), 4),
                    "by_style": {}}
        for sty in ("BN", "Funk", "Jazz", "Rock", "SS"):
            k = np.array([r["take"][3:].startswith(sty) for r in s])
            if k.any():
                held[pa]["by_style"][sty] = {"n": int(k.sum()), "pos_share": round(float(y[k].mean()), 3),
                                             "pred_pos_share": round(float(yh[k].mean()), 3),
                                             "accuracy": round(float(np.mean(yh[k] == y[k])), 4)}
        for mode in ("comp", "solo"):
            k = np.array([r["mode"] == mode for r in s])
            if k.any():
                held[pa][f"{mode}_takes"] = {"n": int(k.sum()), "pos_share": round(float(y[k].mean()), 3),
                                             "pred_pos_share": round(float(yh[k].mean()), 3)}
    names = ar.TEXTURE_FEATS + (ROLE_EXTRA if task == "role" else [])
    model = {"feats": names, **m, "threshold": best["threshold"], "ev_thr": best["ev_thr"],
             "ev_norm_pct": best["ev_norm_pct"], "ev_tol": 0.03,
             "peak_rel_thr": PEAK_REL, "peak_min_gap": PEAK_GAP, "C": best["C"]}
    return model, {"grid": grid, "best": best, "held_out_player04": held,
                   "train_bars": {pa: sum(r["path"] == pa for r in tr) for pa in paths},
                   "train_pos": {pa: sum(r["path"] == pa and r["_y"] == 1 for r in tr) for pa in paths}}


def main():
    rows = build_rows()
    print(len(rows), "bar rows", flush=True)
    res = {"data": "GuitarSet players 00-03 fit (LOPO CV for selection), player 04 held out; player 05 never read",
           "label_rule": {"gate": f"onset groups within {GROUP_TOL * 1000:.0f} ms; chordal = >= {CHORDAL_MIN} notes on >= "
                                  f"{CHORDAL_MIN} strings; share >= .5 -> 1, <= .2 (>= 2 groups) -> 0, else left out",
                          "role": "comp take = rhythm (0), solo take = lead (1)"}}
    gate, gres = select(rows, "gate", ("solo", "band"))
    res["gate"] = gres
    print("gate", json.dumps(gres["best"]), json.dumps(gres["held_out_player04"], indent=None)[:900], flush=True)
    role, rres = select(rows, "role", ("band",))
    res["role_band"] = rres
    print("role_band", json.dumps(rres["best"]), json.dumps(rres["held_out_player04"])[:600], flush=True)
    md = ROOT / "models/arrange"
    gate["fit"] = role["fit"] = "scripts/fit_gate.py on GuitarSet players 00-03 (results/strum-gate.json)"
    (md / "gate.json").write_text(json.dumps(gate, indent=1))
    (md / "role_band.json").write_text(json.dumps(role, indent=1))
    res["models"] = {"gate": gate, "role_band": role}          # models/ is gitignored: the fitted models are kept here
    (ROOT / "results/strum-gate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
