"""Tune the arrangement's strum decoding and audio-evidence role fix on DEV material only -> results/strum-tune.json
(and the chosen values into models/arrange/params.json; the same values are the defaults in tutortab.arrange).

    PYTHONPATH=src python scripts/tune_strum.py

Dev material (never test): GuitarSet player 04 (comp + solo; GuitarSet players 00-03 train the role model, 05 is test)
and the 5 GZ2H dev lessons that scripts/tune_arrange.py uses (dev in data/eval/split.json and in split_v2).

A. Strum onsets (tutortab.arrange.onset_peaks + band-breadth filter) vs GuitarSet-04 comp annotations: a reference
   strum is a group of >= 3 annotated note onsets within 40 ms (first onset). F1 at +-50 ms; grid over rel_thr,
   min_gap, min_breadth; best mean F1 over the 30 comp takes.
B. Role fix: bars from the pipeline's chord decoding (tutortab.arrange.build, no notes), labelled rhythm / lead
   (GuitarSet: comp / solo; lessons: the train_arrange.py window rule applied to the bar), audio features per bar
   (chord-model confidence of the bar's chord, strum score with the A settings). Logistic regression rhythm ~ (conf,
   strum score), lessons and GuitarSet weighted equally -> role_audio_coef. Then role_sparse_nps (bars with fewer
   detected notes/s use the audio p instead of the role model) on a grid, scored by balanced accuracy of the final
   per-bar call under two note conditions: the listening-model notes the role model was trained on ("dense") and a
   sparse-detector simulation (each note kept with prob 0.25, at most one note per 40 ms onset group: ~ what
   sep_v2_s0 gives on band recordings); score = mean of the two, ties -> smaller role_sparse_nps.
Reported: fit-on-dev numbers (optimistic) plus a cross-check fitting on one source (lessons / GuitarSet) and scoring the other.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

NOTES = ROOT / "outputs/cache/notes/listening_model-206377e1e89ad6b2"
BE = ROOT / "outputs/cache/beats_eval"
LESSONS = ["-PWu3Ristmc", "DdO0Z3FDSgI", "_VN10TO6IJA", "d5BMMbEfg-o", "zSvM_qBfzNs"]
GRID_A = {"rel_thr": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], "min_gap": [0.08, 0.1, 0.15, 0.2, 0.25], "min_breadth": [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]}
SPARSE_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]


def load16(p):
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32)


def gs_strums(stem):
    d = json.loads((cd.GS_DIR / "annotation" / f"{stem}.jams").read_text())
    ons = sorted(float(o["time"]) for a in d["annotations"] if a["namespace"] == "note_midi" for o in a["data"])
    g = ar.groups([{"t": t} for t in ons], 0.04)
    return np.array([x[0]["t"] for x in g if len(x) >= 3])


def f1(ref, est, tol=0.05):
    if len(ref) == 0 and len(est) == 0:
        return 1.0
    used, k = set(), 0
    for t in est:
        j = np.where(np.abs(ref - t) <= tol)[0]
        j = [x for x in j if x not in used]
        if j:
            used.add(j[0])
            k += 1
    p = k / len(est) if len(est) else 0.0
    r = k / len(ref) if len(ref) else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def bars_for(audio, key, bnpz, cfg):
    z = np.load(bnpz)
    beats = [round(float(x), 4) for x in z["net_beats"]]
    downs = [round(float(x), 4) for x in z["net_downbeats"]]
    from tutortab import meter
    dact = meter.downbeat_activation(beats, z["downbeat"]) if "downbeat" in z.files else \
        [0.9 if any(abs(b - d) < 0.05 for d in downs) else 0.05 for b in beats]
    duration = tx.audio_duration(audio)
    cm_stage = tx.ChordModel(cfg)
    post = cm_stage.posteriors(audio, key)
    _, shape, a_params = ar.load_models(tx.rpath(cfg.get("arrange_dir", "models/arrange")))
    a_params = {k: v for k, v in a_params.items() if not k.endswith("tuned_on") and k not in ("by_detector", "rule")}
    dec = cm_stage.decode_params()
    cpar = dict(dec.get("params") or {})
    extra = cm_stage.template_frames(audio, key, float(cpar.get("tmpl_beta", 20.0))) if cpar.get("w_fuse", 0) > 0 else None
    arr = ar.build([], beats, dact, duration, post, role=None, shape=shape, params={**a_params, "strum_decode": False, "role_audio": False},
                   chord_params=cpar, prior=tx.state_prior(dec.get("transitions")), meter_params=cm_stage.meter_params(), extra=extra)
    return arr["bars"], beats


def lesson_label(vid, t0, t1):
    lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
    rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
    spans = [(s["t"], s["t_end"]) for s in lab["spans"]]
    chord_any = [(r["t"], r["t_end"]) for r in rows if r["kind"] == "chord"]
    strums = np.array(sorted(r["t"] for r in rows if r["kind"] == "strum"))
    tabs = np.array(sorted(r["t"] for r in rows if r["kind"] == "tab_note"))
    w = t1 - t0
    cov = sum(max(0, min(b, t1) - max(a, t0)) for a, b in spans) / w
    if cov >= 0.5:
        return 0
    anych = any(min(b, t1) > max(a, t0) for a, b in chord_any)
    if not anych and np.sum((strums >= t0) & (strums < t1)) == 0 and np.sum((tabs >= t0) & (tabs < t1)) >= w:
        return 1
    return None


def sparsify(notes, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for g in ar.groups(notes, 0.04):
        n = g[int(rng.integers(len(g)))]
        if rng.random() < 0.25:
            out.append(n)
    return out


def main():
    cfg = tx.load_config()
    res = {"dev_material": {"guitarset": "player 04 (comp + solo)", "lessons": LESSONS}}
    gs = sorted(p.stem for p in cd.gs_files() if cd.gs_split(p.name) == "dev")
    assert all(s.startswith("04_") for s in gs)
    # ---- A: strum onsets on GuitarSet-04 comp
    feats = {}
    for stem in gs:
        feats[stem] = ar.onset_features(load16(cd.gs_audio(stem)))
    comp = [s for s in gs if "_comp" in s]
    refs = {s: gs_strums(s) for s in comp}
    table = []
    for rt in GRID_A["rel_thr"]:
        for mg in GRID_A["min_gap"]:
            for mb in GRID_A["min_breadth"]:
                sc = []
                for s in comp:
                    pk = ar.onset_peaks(feats[s]["env"], 100.0, rt, mg)
                    est = np.array([t for t, _, i in pk if mb <= 0 or feats[s]["breadth"][i] >= mb])
                    sc.append(f1(refs[s], est))
                table.append({"rel_thr": rt, "min_gap": mg, "min_breadth": mb, "f1": round(float(np.mean(sc)), 4)})
    best = max(table, key=lambda r: (r["f1"], -r["min_breadth"], r["rel_thr"]))
    res["strum_onsets"] = {"best": best, "grid": table, "n_takes": len(comp), "ref_strums": int(sum(len(v) for v in refs.values()))}
    print("A best", best, flush=True)
    rt, mg, mb = best["rel_thr"], best["min_gap"], best["min_breadth"]
    # ---- B: bars, labels, features
    rows = []
    items = [("gs", s) for s in gs] + [("lesson", v) for v in LESSONS]
    for kind, iid in items:
        if kind == "gs":
            audio = cd.gs_audio(iid)
            of = feats[iid]
            bnpz = BE / f"gs_{iid}.npz"
            notes = json.loads((NOTES / f"chordeval-gs_{iid}.json").read_text())
        else:
            audio = cd.audio_for(iid)
            of = ar.onset_features(load16(audio))
            bnpz = BE / f"lesson_{iid}.npz"
            notes = json.loads((NOTES / f"chordeval-lesson_{iid}.json").read_text())
        key = f"{audio.stem}-{tx.sha256_file(audio)[:16]}"
        bars, beats = bars_for(audio, key, bnpz, cfg)
        pk = ar.onset_peaks(of["env"], 100.0, rt, mg)
        sp = sparsify(notes)
        for b in bars:
            y = (0 if "_comp" in iid else 1) if kind == "gs" else lesson_label(iid, b["t"], b["t_end"])
            if y is None:
                continue
            cc = b["chord"]["confidence"] if b.get("chord") else 0.0
            ss = ar.strum_score(pk, b["t"], b["t_end"], beats, of["breadth"], mb)
            rows.append({"src": kind, "id": iid, "y": y, "cc": cc, "ss": ss,
                         "f_dense": ar.role_features(notes, b["t"], b["t_end"]), "f_sparse": ar.role_features(sp, b["t"], b["t_end"])})
        print(kind, iid, len(bars), flush=True)
    from sklearn.linear_model import LogisticRegression
    role, _, _ = ar.load_models(ROOT / "models/arrange")

    def fit(sel):
        X = np.array([[r["cc"], r["ss"]] for r in sel])
        y = np.array([1 - r["y"] for r in sel])             # 1 = rhythm
        n_l = sum(r["src"] == "lesson" for r in sel)
        n_g = len(sel) - n_l
        w = np.array([0.5 / max(1, n_l) if r["src"] == "lesson" else 0.5 / max(1, n_g) for r in sel]) * len(sel)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y, sample_weight=w)
        return [float(clf.intercept_[0]), float(clf.coef_[0][0]), float(clf.coef_[0][1])]

    def bal(sel, coef, nps, cond):
        y = np.array([r["y"] for r in sel])
        F = np.array([r[cond] for r in sel])
        pl = role.p_lead(F)
        for k, r in enumerate(sel):
            if F[k][0] < nps:
                pl[k] = 1 - ar.audio_rhythm_p(r["cc"], r["ss"], coef)
        yh = (pl >= role.thr).astype(int)
        out = {}
        for src in ("lesson", "gs"):
            m = np.array([r["src"] == src for r in sel])
            if m.any():
                out[src] = float(np.mean([np.mean(yh[m & (y == c)] == c) for c in (0, 1) if np.any(m & (y == c))]))
        return float(np.mean(list(out.values()))), out

    coef = fit(rows)
    grid = []
    for nps in SPARSE_GRID:
        d, dd = bal(rows, coef, nps, "f_dense")
        s, ss_ = bal(rows, coef, nps, "f_sparse")
        grid.append({"role_sparse_nps": nps, "dense": round(d, 4), "sparse": round(s, 4), "score": round(0.5 * (d + s), 4),
                     "dense_by_src": {k: round(v, 4) for k, v in dd.items()}, "sparse_by_src": {k: round(v, 4) for k, v in ss_.items()}})
    bestg = max(grid, key=lambda r: (r["score"], -r["role_sparse_nps"]))
    # cross-check: fit on one source, score on the other (both conditions, chosen nps)
    cross = {}
    for tr, te_ in (("lesson", "gs"), ("gs", "lesson")):
        c2 = fit([r for r in rows if r["src"] == tr])
        sel = [r for r in rows if r["src"] == te_]
        cross[f"fit_{tr}_score_{te_}"] = {"coef": [round(x, 3) for x in c2],
                                          "dense": round(bal(sel, c2, bestg["role_sparse_nps"], "f_dense")[0], 4),
                                          "sparse": round(bal(sel, c2, bestg["role_sparse_nps"], "f_sparse")[0], 4),
                                          "sparse_role_model_only": round(bal(sel, c2, 0.0, "f_sparse")[0], 4)}
    res["role"] = {"coef": [round(x, 4) for x in coef], "grid": grid, "best": bestg, "cross_check": cross,
                   "bars": {"lesson": sum(r["src"] == "lesson" for r in rows), "gs": sum(r["src"] == "gs" for r in rows),
                            "rhythm": sum(r["y"] == 0 for r in rows), "lead": sum(r["y"] == 1 for r in rows)}}
    print("B coef", coef, "best", bestg, "cross", cross, flush=True)
    tuned = {"strum_rel_thr": rt, "strum_min_gap": mg, "strum_min_breadth": mb, "role_audio_coef": [round(x, 4) for x in coef],
             "role_sparse_nps": bestg["role_sparse_nps"]}
    res["tuned"] = tuned
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/strum-tune.json").write_text(json.dumps(res, indent=1))
    pp = ROOT / "models/arrange/params.json"
    if pp.exists():
        par = json.loads(pp.read_text())
        par.update(tuned)
        par["strum_tuned_on"] = {"guitarset": gs, "lessons": LESSONS, "rule": "scripts/tune_strum.py (results/strum-tune.json)"}
        pp.write_text(json.dumps(par, indent=1))
    print(json.dumps(tuned), flush=True)


if __name__ == "__main__":
    main()
