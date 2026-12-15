"""Late fusion of the listening model and Basic Pitch: the union of both detectors' notes, re-scored by a small
learned classifier (round 3).

    python scripts/listen_fusion.py fit  --run r3-s0 --stem guitar     # dev: grouped CV, threshold by dev e2e
    python scripts/listen_fusion.py test --run r3-s0 --stem guitar     # test: notes from the classifier fit on all dev

Candidates per file: the model's notes decoded at a low onset threshold (CAND_ON, frame FRAME_THR) and Basic Pitch's
notes (same audio: mix or stem), merged when same pitch and |dt| <= 50 ms. Features per candidate (FEATURES): the
model's onset peak and early frame mean at the candidate (computed for every candidate, also Basic-Pitch-only ones),
which detector proposed it, Basic Pitch velocity and duration, pitch, the model's onset at the octave and semitone
neighbours, and the number of simultaneous candidates. Label: the candidate matches a reference note (one-to-one,
same pitch, +-50 ms after the harness's auto offset); on-screen references are the cleaned ones (detector-free
cleaner), GuitarSet references are exact.
The classifier (sklearn HistGradientBoosting, depth 3) is trained on dev only: GuitarSet player 04 (12 files), the
Three Kings dev videos and the GZ2H dev lessons. Dev scores are out-of-fold (5 folds grouped by file), and the
probability threshold is chosen on those out-of-fold scores by the round-2 rule (highest threshold whose mean dev
end-to-end lesson recall is within 0.01 of the best). Test notes come from the classifier refit on all dev files.
Notes are written as Basic-Pitch-format CSVs to outputs/cache/listening/stems/notes/fusion_<run>/<stem>/<id>.csv
(dev and test), so scripts/listen_stems.py scores them like any detector (det name fusion_<run>).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import listen_stems as LS  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

CAND_ON = 0.3
FRAME_THR = 0.2
MATCH_S = 0.05
GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
FEATURES = ("m_on", "m_fr", "has_m", "has_bp", "bp_vel", "bp_logdur", "pitch", "oct_on", "semi_on", "n_sim")
E2E_TOL = 0.01


def log(*a):
    TL.log(*a)


def probs(run, it, stem, dev, split):
    from tutortab.listen_model import load
    f = ld.CACHE / "probs" / run / f"{stem}_{split}" / f"{it['id']}.npz"
    if f.exists():
        z = np.load(f)
        return z["on"].astype(np.float32), z["fr"].astype(np.float32), z["ws"].tolist()
    if run not in LS._MODELS:
        LS._MODELS[run] = load(TL.CK / run / "best.pt", dev)[0]
    si = LS.stem_item(it, stem)
    x = ld.cached_audio("stem_" + stem + "_" + it["id"], Path(si["audio_src"])) if stem != "mix" else TL.audio_of(it)
    orig = TL.audio_of
    TL.audio_of = lambda _it: x
    try:
        on, fr, ws = TL.predict_item(LS._MODELS[run], si, dev)
    finally:
        TL.audio_of = orig
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, on=on.astype(np.float16), fr=fr.astype(np.float16), ws=np.array(ws))
    return on.astype(np.float32), fr.astype(np.float32), ws


def bp_notes(it, stem):
    import report_listen as RL
    if stem == "mix":
        return RL.bp_notes(it)
    f = ld.CACHE / "stems" / "bp" / stem / f"{LS.stem_name(it)}.csv"
    return notes_from_basic_pitch_csv(f) if f.exists() else None


def candidates(it, on, fr, ws, bp):
    """Union of model and Basic Pitch notes with features."""
    from tutortab.listen_model import decode
    m = TL.notes_in_windows(decode(on, fr, CAND_ON, FRAME_THR), ws)
    b = [n for n in bp if ld.MIDI_LO <= n["pitch"] <= ld.MIDI_HI]
    if it["kind"] == "screen":
        b = TL.notes_in_windows(b, ws)
    cands = [{"t": float(n["t"]), "pitch": int(n["pitch"]), "dur": n.get("dur"), "has_m": 1, "has_bp": 0,
              "bp_vel": 0.0, "bp_logdur": 0.0} for n in m]
    by_p = {}
    for i, c in enumerate(cands):
        by_p.setdefault(c["pitch"], []).append(i)
    for n in b:
        best = min(by_p.get(int(n["pitch"]), []), key=lambda i: abs(cands[i]["t"] - n["t"]), default=None)
        extra = {"has_bp": 1, "bp_vel": float(n.get("velocity") or 0) / 127.0,
                 "bp_logdur": float(np.log(max(0.01, n.get("dur") or 0.01)))}
        if best is not None and abs(cands[best]["t"] - n["t"]) <= MATCH_S and not cands[best]["has_bp"]:
            cands[best].update(extra)
        else:
            cands.append({"t": float(n["t"]), "pitch": int(n["pitch"]), "dur": n.get("dur"), "has_m": 0, **extra})
    T = len(on)
    ts = np.array([c["t"] for c in cands]) if cands else np.zeros(0)
    for c in cands:
        f, p = ld.frame_of(c["t"]), c["pitch"] - ld.MIDI_LO
        lo, hi = max(0, f - 2), min(T, f + 3)

        def pk(q, M=on):
            return float(M[lo:hi, q].max()) if 0 <= q < ld.N_PITCH and hi > lo else 0.0
        c["m_on"] = pk(p)
        c["m_fr"] = float(fr[f: min(T, f + 6), p].mean()) if f < T else 0.0
        c["oct_on"] = max(pk(p - 12), pk(p + 12))
        c["semi_on"] = max(pk(p - 1), pk(p + 1))
        c["n_sim"] = int((np.abs(ts - c["t"]) <= MATCH_S).sum())
        c["pitch_raw"] = c["pitch"]
    return cands


def labels(it, cands, ref_fn):
    """1 if the candidate matches a reference note one-to-one (same pitch, +-50 ms after the auto offset)."""
    from tutortab import tab_eval as te
    ref = ref_fn(it)["notes"]
    if not cands:
        return np.zeros(0)
    off = te.estimate_offset(ref, [{"t": c["t"], "pitch": c["pitch"]} for c in cands], max_offset=1.0, tol=0.05)["offset_s"]
    y = np.zeros(len(cands))
    used = set()
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["m_on"])
    for i in order:
        c = cands[i]
        best, bd = None, MATCH_S + 1e-9
        for j, r in enumerate(ref):
            if j in used or r["pitch"] != c["pitch"]:
                continue
            d = abs(r["t"] + off - c["t"])
            if d <= bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            y[i] = 1
    return y


def X_of(cands):
    return np.array([[c[k] if k != "pitch" else (c["pitch"] - ld.MIDI_LO) / ld.N_PITCH for k in FEATURES]
                     for c in cands], np.float32).reshape(-1, len(FEATURES))


def clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.1, random_state=0)


def out_path(run, stem, vid):
    return ld.CACHE / "stems" / "notes" / f"fusion_{run}" / stem / f"{vid}.csv"


def write(cands, score, thr, f):
    from tutortab.listen_model import write_notes_csv
    keep = [{"t": c["t"], "pitch": c["pitch"], "dur": c.get("dur") or 0.1, "velocity": 0.8}
            for c, s in zip(cands, score) if s >= thr]
    keep.sort(key=lambda n: (n["t"], n["pitch"]))
    f.parent.mkdir(parents=True, exist_ok=True)
    write_notes_csv(keep, f)


def dev_set():
    gs_dev, tk_dev, gz_dev = TL.dev_items(with_gz=True)
    return gs_dev[:12], tk_dev, gz_dev


def build(items, run, stem, dev, split):
    data = []
    for it in items:
        bp = bp_notes(it, stem)
        if bp is None or (stem != "mix" and not (LS.STEMS / stem / f"{LS.stem_name(it)}.wav").exists()):
            log("skip (no stem / BP)", it["id"])
            continue
        on, fr, ws = probs(run, it, stem, dev, split)
        cands = candidates(it, on, fr, ws, bp)
        data.append((it, cands, X_of(cands), labels(it, cands, LS.ref_tab_clean)))
    return data


def cmd_fit(a):
    import listen_e2e as E
    dev = TL.device()
    gs, tk, gz = dev_set()
    data = build(gs + tk + gz, a.run, a.stem, dev, "dev")
    rng = np.random.default_rng(0)
    fold = {d[0]["id"]: k % 5 for k, d in enumerate(sorted(data, key=lambda d: rng.random()))}
    oof = {}
    for k in range(5):
        tr = [d for d in data if fold[d[0]["id"]] != k]
        m = clf().fit(np.concatenate([d[2] for d in tr]), np.concatenate([d[3] for d in tr]))
        for d in data:
            if fold[d[0]["id"]] == k and len(d[2]):
                oof[d[0]["id"]] = m.predict_proba(d[2])[:, 1]
    pool = E.Pool(cnn_tag=a.stem)
    lesson = {"three_kings": [d for d in data if d[0] in tk],
              "gz2h": [d for d in data if d[0] in gz and d[0]["id"] not in TL.E2E_EXCLUDE_DEV]}
    curve = {}
    for thr in GRID:
        row = {}
        for g, ds in lesson.items():
            kr = nr = 0
            for it, cands, _, _ in ds:
                notes = [c for c, s in zip(cands, oof.get(it["id"], [])) if s >= thr]
                e = E.e2e_file(pool, LS.stem_item(it, a.stem), notes, TL.ref_tab)
                kr += e["e2e_recall"]["k"]
                nr += e["e2e_recall"]["n"]
            row[g] = round(kr / max(1, nr), 4)
        row["mean"] = round(float(np.mean([row[g] for g in lesson])), 4)
        curve[str(thr)] = row
        log(a.run, a.stem, "thr", thr, row)
    best = max(r["mean"] for r in curve.values())
    op = max((float(t) for t, r in curve.items() if r["mean"] >= best - E2E_TOL))
    for it, cands, _, _ in data:
        write(cands, oof.get(it["id"], np.zeros(len(cands))), op, out_path(a.run, a.stem, it["id"]))
    final = clf().fit(np.concatenate([d[2] for d in data]), np.concatenate([d[3] for d in data]))
    import pickle
    run_dir = TL.CK / f"fusion_{a.run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"clf_{a.stem}.pkl").write_bytes(pickle.dumps(final))
    thr_f = run_dir / "thresholds.json"
    j = json.loads(thr_f.read_text()) if thr_f.exists() else {"fusion": True}
    j[a.stem] = {"prob_thr": op, "curve_dev_oof": curve, "features": FEATURES, "cand_onset_thr": CAND_ON,
                 "frame_thr": FRAME_THR, "base_run": a.run, "dev_files": [d[0]["id"] for d in data],
                 "positives_dev": int(sum(d[3].sum() for d in data)), "candidates_dev": int(sum(len(d[3]) for d in data)),
                 "rule": "classifier trained on dev (5-fold grouped CV gives out-of-fold dev scores); threshold = highest "
                         "grid value whose mean dev e2e lesson recall (Three Kings dev, GZ2H dev; raw references) is "
                         f"within {E2E_TOL} of the best; test uses the classifier refit on all dev files"}
    thr_f.write_text(json.dumps(j, indent=1))
    log("fusion threshold", op)


def cmd_test(a):
    import pickle
    dev = TL.device()
    run_dir = TL.CK / f"fusion_{a.run}"
    op = json.loads((run_dir / "thresholds.json").read_text())[a.stem]["prob_thr"]
    m = pickle.loads((run_dir / f"clf_{a.stem}.pkl").read_bytes())
    gs, sc = TL.test_items()
    for it in gs + sc:
        f = out_path(a.run, a.stem, it["id"])
        if f.exists():
            continue
        bp = bp_notes(it, a.stem)
        if bp is None or (a.stem != "mix" and not (LS.STEMS / a.stem / f"{LS.stem_name(it)}.wav").exists()):
            continue
        on, fr, ws = probs(a.run, it, a.stem, dev, "test")
        cands = candidates(it, on, fr, ws, bp)
        write(cands, m.predict_proba(X_of(cands))[:, 1] if cands else [], op, f)
    log("fusion test notes written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "test"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--stem", default="mix")
    a = ap.parse_args()
    {"fit": cmd_fit, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
