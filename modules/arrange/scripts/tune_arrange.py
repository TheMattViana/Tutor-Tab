"""Tune the arrangement's lead-note confidence threshold and the rhythm-bar fold mode on dev lessons by end-to-end score -> models/arrange/params.json.

    PYTHONPATH=src .venv/bin/python scripts/tune_arrange.py [--detector basic_pitch]

With --detector other than the config default, only that detector's lead threshold is tuned (its confidences are on
another scale), with fold / no_shape kept, and stored under params.json "by_detector".

For each GZ2H dev lesson with on-screen tab (dev in data/eval/split.json AND ../gta-data/data/eval/split_v2.json; round 6
dropped JTMEAMa4sUE and XTV6_A14Ox8, which are test in v2): the full pipeline (config/transcribe.json, cached stages), then the
arrangement re-run for each threshold; notes scored with tutortab.tab_eval against the screen tab (capo from the lesson's
checked shift). Score = end-to-end F1 (pitch + string + fret + onset +-50 ms; precision inside labelled spans), summed
over lessons. Also writes the per-threshold table to models/arrange/tune.json.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab import tab_io  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

THRS = (0.0, 0.85, 0.9, 0.93)
FOLDS = ("strict", "tones", "none")
NOSHAPE = ("drop", "keep")
SPLIT_V2 = ROOT.parent / "gta-data/data/eval/split_v2.json"


def e2e(ref, notes, base):
    ev = te.evaluate(ref, dict(base, notes=notes))
    r = ev["end_to_end"]["recall"]
    p = ev["end_to_end"].get("precision") or {}
    return r.get("k", 0), r.get("n", 0), p.get("k", 0), p.get("n", 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector")
    a = ap.parse_args(argv)
    base_det = tx.load_config()["detector"]
    cfg = tx.load_config(detector=a.detector)
    side = a.detector is not None and a.detector != base_det
    global THRS, FOLDS, NOSHAPE
    old = json.loads((ROOT / "models/arrange/params.json").read_text()) if (ROOT / "models/arrange/params.json").exists() else {}
    if side:
        THRS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)
        FOLDS, NOSHAPE = (old.get("fold", "none"),), (old.get("no_shape", "drop"),)
    sides = cd.splits()
    v2 = json.loads(SPLIT_V2.read_text())
    v2_dev = set(v2["dev"]) - set(v2["test"])       # round 6: dev in both split.json and split_v2 (never a v2 test video)
    out_dir = ROOT / "models/arrange"
    role, shape, _ = ar.load_models(out_dir)
    cmst = tx.ChordModel(cfg)
    dec = cmst.decode_params()
    rows = {}
    for vid in cd.used_ids():
        if sides.get(vid) != "dev" or vid not in v2_dev:
            continue
        lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
        caps = [max(0, s["shift"]) for s in lab["segments"] if s.get("kept")]
        capo = max(set(caps), key=caps.count) if caps else 0
        ref = tab_io.from_screen_labels(cd.SCREEN_DIR / f"{vid}.jsonl", capo=capo)
        if len(ref["notes"]) < 50:
            continue
        audio = cd.audio_for(vid)
        key = f"{vid}-{tx.sha256_file(audio)[:16]}"
        bsrc = ROOT / "outputs/cache/beats_eval" / f"lesson_{vid}.npz"
        bdst = tx.CACHE / "beats" / f"{key}.npz"
        if bsrc.exists() and not bdst.exists():
            bdst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(bsrc, bdst)
        res = tx.transcribe(str(audio), cfg)
        beats = res["beats"]
        z = np.load(bdst)
        from tutortab import meter
        dact = meter.downbeat_activation(beats, z["downbeat"])
        post = cmst.posteriors(audio, key)
        extra = None      # the pipeline's template fusion (chord model decode.json w_fuse), as tutortab.transcribe does
        if dec["params"].get("w_fuse", 0) > 0:
            extra = cmst.template_frames(audio, key, float(dec["params"].get("tmpl_beta", 20.0)))
        shp = {k: v for k, v in old.items() if k.startswith("shape_")}     # shape settings (scripts/tune_shapes.py)
        rows[vid] = {}
        for thr in THRS:
            for fold in FOLDS:
                for nsh in NOSHAPE:
                    arr = ar.build(res["raw_notes"], beats, dact, res["duration"], post, role=role, shape=shape,
                                   params={**shp, "lead_conf_thr": thr, "fold": fold, "no_shape": nsh}, chord_params=dec["params"],
                                   prior=tx.state_prior(dec.get("transitions")), meter_params=cmst.meter_params(), extra=extra)
                    rows[vid][f"{thr}|{fold}|{nsh}"] = e2e(ref, arr["notes"], res)
        rows[vid]["raw"] = e2e(ref, res["raw_notes"], res)
        print(vid, rows[vid], flush=True)
    table = {}
    combos = [f"{t}|{f}|{n}" for t in THRS for f in FOLDS for n in NOSHAPE]
    for thr in combos + ["raw"]:
        rk = sum(rows[v][thr][0] for v in rows)
        rn = sum(rows[v][thr][1] for v in rows)
        pk = sum(rows[v][thr][2] for v in rows)
        pn = sum(rows[v][thr][3] for v in rows)
        R, P = rk / max(1, rn), pk / max(1, pn)
        table[str(thr)] = {"recall": round(R, 4), "precision": round(P, 4), "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0}
    best = max(combos, key=lambda t: table[t]["f1"])
    det = cfg["detector"]
    (out_dir / f"tune{'-' + det if side else ''}.json").write_text(json.dumps({"detector": det, "lessons": list(rows), "table": table, "per_lesson": {v: {str(k): x for k, x in r.items()} for v, r in rows.items()}}, indent=1))
    thr = float(best.split("|")[0])
    if side:
        params = {**old, "by_detector": {**old.get("by_detector", {}), det: {"lead_conf_thr": thr, "dev_f1": table[best]["f1"]}}}
    else:
        params = {**old, "lead_conf_thr": thr, "fold": best.split("|")[1], "no_shape": best.split("|")[2],
                  "tuned_on": list(rows), "rule": "best dev end-to-end F1"}
        params["by_detector"] = {**old.get("by_detector", {}), det: {"lead_conf_thr": thr, "dev_f1": table[best]["f1"]}}
    (out_dir / "params.json").write_text(json.dumps(params, indent=1))
    print(json.dumps(table, indent=1), "best", best)


if __name__ == "__main__":
    main()
