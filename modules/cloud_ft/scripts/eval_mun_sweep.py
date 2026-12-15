"""Dev-only E2E sweep of the Colab retrain `sep_v2_bandmix_mun_kong_s0` (lesson frame mode mask_until_next, sep-bank
augmentation, no loss clip) against the standing `sep_v2_bandmix_kong_s0` (step 33k), both with `playing_model_r5`.

Same scoring as scripts/eval_r5_and_sepv2.py (12 Grade-A dev lessons + GuitarSet-04; zero test split access). Both
checkpoints are swept over the same onset x frame x max_dur grid, so neither gets a selection advantage; each is reported
at its own dev-best standing point, and the new one is also bootstrapped against the standing preset (.15/.7/.35).

    P="nice -n 10 .venv/bin/python"
    $P scripts/kong_e2e_sweep.py infer --name sep_v2_mun_s0 \
        --results outputs/cloud_results/sep_v2_bandmix_mun_kong_s0/results --pack outputs/cloud_pack/sep_v2_bandmix
    $P scripts/eval_mun_sweep.py            # resumable: per-config rows in outputs/cache/kong_sweep/mun_sweep/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent
sys.path.insert(0, str(HERE / "scripts"))

import eval_r5_and_sepv2 as R5  # noqa: E402
import kong_e2e_sweep as K  # noqa: E402

MODELS = {"old": "sep_v2_bandmix_s0_33k", "new": "sep_v2_mun_s0"}
STANDING = ("old", 0.15, 0.7, 0.35)


def key(m, o, f, d):
    return f"{m}@{o:g}/{f:g}/{'none' if d is None else f'{d:g}'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onsets", default="0.1,0.125,0.15,0.175,0.2,0.25,0.3")
    ap.add_argument("--frames", default="0.5,0.7")
    ap.add_argument("--maxdurs", default="0.3,0.35,none")
    ap.add_argument("--models", default="old,new")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    torch.set_num_threads(6)
    ctx = K.Ctx(GH / "gta-mix")
    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn
    from tutortab import tab_eval as te
    r5_cfg, r5_models, r5_costs, probe = R5.load_r5_models(GH / "gta-model/models/playing_model_r5", fg, fnn)
    cache = K.CACHE / "mun_sweep"
    cache.mkdir(parents=True, exist_ok=True)
    rows_f = cache / "rows.jsonl"
    done = {}
    if rows_f.exists():
        for line in rows_f.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    grid = [(m, float(o), float(f), None if d == "none" else float(d))
            for m in a.models.split(",") for o in a.onsets.split(",") for f in a.frames.split(",")
            for d in a.maxdurs.split(",")]
    if STANDING not in grid:
        grid.append(STANDING)
    with open(rows_f, "a") as fh:
        for m, o, f, d in grid:
            k = key(m, o, f, d)
            if k in done:
                continue
            t0 = time.time()
            rows, s = R5.eval_system(ctx, k, [MODELS[m]], o, f, d, r5_cfg, r5_models, r5_costs, probe, fg, fnn, te)
            rec = {"key": k, "model": m, "onset": o, "frame": f, "max_dur": d, "summary": s, "rows": rows}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[k] = rec
            R5.log(f"{k:34s} standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_det={s['guitarset_det']:.4f} "
                   f"gs_e2e={s['guitarset_e2e']:.4f} ({time.time() - t0:.0f}s)")

    def best(m):
        ks = [k for k, r in done.items() if r["model"] == m]
        return max(ks, key=lambda k: done[k]["summary"]["standing"])

    sk = key(*STANDING)
    bo, bn = best("old"), best("new")
    g = lambda k: ctx.grade_rows(done[k]["rows"])  # noqa: E731
    r7_r3 = ctx.grade_rows(list(K.laptop_rows(ctx, K.R7_FILES).values()))
    boot = {f"{bn}_vs_{sk}": K.SW.paired_bootstrap(g(bn), g(sk), n=a.boot),
            f"{bn}_vs_{bo}": K.SW.paired_bootstrap(g(bn), g(bo), n=a.boot),
            f"{bn}_vs_r7_r3": K.SW.paired_bootstrap(g(bn), r7_r3, n=a.boot),
            f"{sk}_vs_r7_r3": K.SW.paired_bootstrap(g(sk), r7_r3, n=a.boot)}
    out = {"protocol": "dev-only (12 Grade-A lessons + GuitarSet-04), playing_model_r5; same grid for both checkpoints",
           "models": MODELS, "grid": {"onsets": a.onsets, "frames": a.frames, "maxdurs": a.maxdurs},
           "standing_preset": sk, "best_old": bo, "best_new": bn,
           "summary": {k: done[k]["summary"] for k in sorted(done)}, "bootstrap": boot}
    dst = HERE / "results" / "kong-mun-dev.json"
    dst.write_text(json.dumps(out, indent=1))
    for k in (sk, bo, bn):
        R5.log("SUMMARY", k, done[k]["summary"])
    for k, v in boot.items():
        R5.log("BOOT", k, v["a"], v["b"], v["diff_ci"], v["p_diff_le_0"])
    R5.log("->", dst)


if __name__ == "__main__":
    main()
