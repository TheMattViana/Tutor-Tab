"""Retune sectioning on dev: non-test original recordings that have a structure map (data/structure/<song_id>.json).

    PYTHONPATH=src .venv/bin/python scripts/tune_sections.py [--run c4]

For each original (data/manifest.csv kind=original, whose video and song are not in the test split): the full
pipeline (config/transcribe.json, cached stages; chord model = --run), then the arrangement re-run for every
setting of section_tau x section_lengths x section_merge. Score: mir_eval pairwise F between the structure map's
rhythm-layer sections (contiguous, labels as given) and the model's sections, summed per recording (mean F).
The structure maps are reference annotations of the songs (not checked here); they are used for dev tuning only.
Writes models/arrange/params.json (section_* keys) and results/sections-tune.json.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

TAUS = (0.75, 0.8, 0.85, 0.9, 0.95)
LENGTHS = ((4, 8), (8,), (8, 16), (4, 8, 16))
MERGE = (False, True)


def originals():
    test = json.dumps(json.loads((ROOT / "data/eval/split.json").read_text()).get("test", ""))
    out = []
    for r in csv.DictReader(open(ROOT / "data/manifest.csv")):
        sp = ROOT / "data/structure" / f"{r['song_id']}.json"
        if r["kind"] != "original" or r["video_id"] in test or r["song_id"] in test or not sp.exists():
            continue
        out.append((r["video_id"], r["song_id"], sp))
    return out


def ref_sections(sp: Path):
    rows = json.loads(sp.read_text())
    rh = [r for r in rows if r.get("layer") == "rhythm"] or rows
    rh = sorted(rh, key=lambda r: r["start"])
    iv = [[r["start"], rh[i + 1]["start"] if i + 1 < len(rh) else r["end"]] for i, r in enumerate(rh)]
    return np.array(iv, float), [r["section"] for r in rh]


def pairwise_f(ri, rl, secs):
    import mir_eval
    t0, t1 = ri[0, 0], ri[-1, 1]
    est = [(max(t0, s["t"]), min(t1, s["t_end"]), s["label"]) for s in secs if min(t1, s["t_end"]) > max(t0, s["t"])]
    if not est:
        return 0.0, 0
    ei = np.array([[a, b] for a, b, _ in est])
    ei[0, 0], ei[-1, 1] = t0, t1
    for k in range(1, len(ei)):
        ei[k, 0] = ei[k - 1, 1]
    keep = ei[:, 1] > ei[:, 0]
    ei = ei[keep]
    el = [l for (_, _, l), k in zip(est, keep) if k]
    _, _, F = mir_eval.segment.pairwise(ri - t0, rl, ei - t0, el)
    return float(F), len(el)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    cfg = tx.load_config()
    if a.run:
        cfg["chord_model_run"] = f"models/chords/{a.run}"
    out_dir = ROOT / "models/arrange"
    role, shape, old = ar.load_models(out_dir)
    cmst = tx.ChordModel(cfg)
    dec = cmst.decode_params()
    base = {**ar.DEFAULT_PARAMS, **{k: v for k, v in old.items() if k in ar.DEFAULT_PARAMS}}
    det = old.get("by_detector", {}).get(cfg["detector"], {})
    if "lead_conf_thr" in det:
        base["lead_conf_thr"] = det["lead_conf_thr"]
    combos = [(t, L, m) for t in TAUS for L in LENGTHS for m in MERGE]
    rows = {}
    for vid, song, sp in originals():
        audio = cd.audio_for(vid)
        if audio is None:
            continue
        key = f"{vid}-{tx.sha256_file(audio)[:16]}"
        bsrc = ROOT / "outputs/cache/beats_eval" / f"rec_{vid}.npz"
        bdst = tx.CACHE / "beats" / f"{key}.npz"
        if bsrc.exists() and not bdst.exists():
            bdst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(bsrc, bdst)
        res = tx.transcribe(str(audio), cfg)
        beats = res["beats"]
        from tutortab import meter
        z = np.load(bdst)
        dact = meter.downbeat_activation(beats, z["downbeat"])
        post = cmst.posteriors(audio, key)
        ri, rl = ref_sections(sp)
        r = {}
        for t, L, m in combos:
            arr = ar.build(res["raw_notes"], beats, dact, res["duration"], post, role=role, shape=shape,
                           params={**base, "section_tau": t, "section_lengths": list(L), "section_merge": m},
                           chord_params=dec["params"], prior=tx.state_prior(dec.get("transitions")),
                           meter_params=cmst.meter_params())
            F, n = pairwise_f(ri, rl, arr["sections"])
            r[f"{t}|{'-'.join(map(str, L))}|{int(m)}"] = {"f": round(F, 4), "n_est": n}
        rows[vid] = {"song": song, "ref_sections": len(rl), "by": r}
        cur = r[f"{base['section_tau']}|4-8|0"]
        print(vid, song, len(rl), "current", cur, "best", max(r.items(), key=lambda kv: kv[1]["f"]), flush=True)
    keys = list(next(iter(rows.values()))["by"]) if rows else []
    table = {k: {"mean_f": round(float(np.mean([rows[v]["by"][k]["f"] for v in rows])), 4),
                 "mean_est_sections": round(float(np.mean([rows[v]["by"][k]["n_est"] for v in rows])), 1)} for k in keys}
    ref_n = float(np.mean([rows[v]["ref_sections"] for v in rows]))
    # ties in pairwise F (merging repeated neighbours never changes it): closest section count to the references
    best = max(keys, key=lambda k: (table[k]["mean_f"], -abs(table[k]["mean_est_sections"] - ref_n)))
    t, L, m = best.split("|")
    cur = f"{base['section_tau']}|4-8|0"
    out = {"what": __doc__.strip().split("\n\n")[1], "run": a.run or cfg["chord_model_run"], "recordings": len(rows),
           "mean_ref_sections": round(float(np.mean([rows[v]["ref_sections"] for v in rows])), 1),
           "current": {"setting": cur, **table[cur]}, "best": {"setting": best, **table[best]}, "table": table,
           "per_recording": rows}
    (ROOT / "results/sections-tune.json").write_text(json.dumps(out, indent=1))
    params = {**old, "section_tau": float(t), "section_lengths": [int(x) for x in L.split("-")], "section_merge": bool(int(m)),
              "sections_tuned_on": list(rows)}
    (out_dir / "params.json").write_text(json.dumps(params, indent=1))
    print("current", out["current"], "best", out["best"])


if __name__ == "__main__":
    main()
