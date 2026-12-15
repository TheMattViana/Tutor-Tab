"""Repeat-pooling ablation on Layla (test readout, reported, not used for selection).

    PYTHONPATH=src:scripts .venv/bin/python scripts/ablate_pooling.py [--detector listening_model]

Runs the same pipeline with pool_weight 0 (no pooling across repeated sections) and with the shipped value, and
scores both against the Layla chart with model_app_eval.layla_arrangement. Also (dev, used for the setting): chord
accuracy of the arrangement's chords on the GZ2H dev lessons against their lesson chord spans, for pool_weight in
(0, 0.25, 0.5). Writes results/pooling-ablation.json.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import arrange  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402
import model_app_eval as mae  # noqa: E402


def dev_check(cfg):
    import numpy as np
    from tutortab import chord_data as cd
    from tutortab import chord_eval as ce
    from tutortab import meter
    role, shape, prm = arrange.load_models(tx.rpath(cfg.get("arrange_dir", "models/arrange")))
    prm = {k: v for k, v in prm.items() if k not in ("by_detector", "tuned_on", "rule")}
    cmst = tx.ChordModel(cfg)
    dec = cmst.decode_params()
    sides = cd.splits()
    tot = {}
    for vid in cd.used_ids():
        if sides.get(vid) != "dev":
            continue
        lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
        ref = [(s["t"], s["t_end"], tuple(s["chord"])) for s in lab["spans"] if s["chord"][0] is not None]
        audio = cd.audio_for(vid)
        key = f"{vid}-{tx.sha256_file(audio)[:16]}"
        bfile = tx.CACHE / "beats" / f"{key}.npz"
        if not ref or not bfile.exists():
            continue
        res = tx.transcribe(str(audio), cfg)
        dact = meter.downbeat_activation(res["beats"], np.load(bfile)["downbeat"])
        post = cmst.posteriors(audio, key)
        for w in (0.0, 0.25, 0.5):
            arr = arrange.build(res["raw_notes"], res["beats"], dact, res["duration"], post, role=role, shape=shape,
                                params={**prm, "pool_weight": w}, chord_params=dec["params"],
                                prior=tx.state_prior(dec.get("transitions")), meter_params=cmst.meter_params())
            est = []
            for c in arr["chords"]:
                ch = cv_parse(c["name"])
                est.append((c["t"], c["t_end"], ch if ch is not None else (None, None, None)))
            sc = ce.score_file(ref, est)
            for m, v in sc.items():
                t = tot.setdefault(str(w), {}).setdefault(m, [0.0, 0.0])
                t[0] += v["hit"]
                t[1] += v["s"]
        print("dev", vid, flush=True)
    return {w: {m: round(h / s, 4) if s else None for m, (h, s) in ms.items()} for w, ms in tot.items()}


def cv_parse(name):
    from tutortab import chord_vocab as cv
    return cv.parse_name(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="listening_model")
    a = ap.parse_args(argv)
    base = tx.load_config(None, detector=a.detector)
    src = tx.rpath(base.get("arrange_dir", "models/arrange"))
    shipped = {**arrange.DEFAULT_PARAMS, **json.loads((src / "params.json").read_text())}
    out = {"video": mae.LAYLA[0], "detector": a.detector, "shipped_params": shipped, "runs": {}}
    for w in (0.0, shipped["pool_weight"]):
        d = ROOT / f"outputs/cache/ablate/arrange-pool{w}"
        d.mkdir(parents=True, exist_ok=True)
        for f in ("role.json", "shapes.json"):
            shutil.copy(src / f, d / f)
        (d / "params.json").write_text(json.dumps({**shipped, "pool_weight": w}))
        cfg = dict(base, arrange_dir=str(d), out_dir=str(ROOT / f"outputs/cache/ablate/tx-pool{w}"))
        res = tx.transcribe(mae.LAYLA[0], cfg)
        r = mae.layla_arrangement(res)
        r["pooling_changed_beats"] = res["arrangement"].get("pooling_changed_beats")
        r["sections"] = r.get("sections")
        out["runs"][str(w)] = r
        print(w, json.dumps({k: r[k] for k in ("chords", "pooling_changed_beats")}), flush=True)
    out["dev"] = dev_check(base)
    p = ROOT / "results/pooling-ablation.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
