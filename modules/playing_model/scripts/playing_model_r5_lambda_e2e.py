"""End-to-end dev check (detected notes -> string+fret F1) of playing_model_r5 at a few (lambda, cnn_weight, w_trans).

DEV ONLY: the 12 Grade-A dev lessons (+ AB mean) and GuitarSet-04, through gta-cloud's existing harness
(`scripts/eval_r5_and_sepv2.py`, imported read-only; nothing is written in gta-cloud). Uses only existing caches:
detector probabilities (outputs/cache/kong_sweep/<model>/probs) and full-frame Kong mix_v1_s1 embeddings
(outputs/cache/kong_embed_dev_full). Detector: ens_all3 (kong_mix_v1_s0 + kong_mix_v1_s1 + kong_sep_v1_s0) at
onset 0.175 / frame 0.99, i.e. the `ens_all3_r5` row of gta-cloud/results/kong-r5-sepv2-dev.json.
Run with PYTHONDONTWRITEBYTECODE=1. Output: results/playing-model-r5-lambda-e2e.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
CLOUD = GH / "gta-cloud"
sys.path.insert(0, str(CLOUD / "scripts"))
sys.path.insert(0, str(CLOUD / "src/tutortab"))

import eval_r5_and_sepv2 as R  # noqa: E402

OUT = ROOT / "results/playing-model-r5-lambda-e2e.json"
SETTINGS = [  # (key, lam, cnn_w, w_trans)
    ("shipped_lam2_w1_wt1", 2.0, 1.0, 1.0),
    ("lam1_w1_wt2", 1.0, 1.0, 2.0),
    ("lam1_w1_wt1", 1.0, 1.0, 1.0),
    ("lam2_w1_wt2", 2.0, 1.0, 2.0),
    ("lam0_w1_wt1", 0.0, 1.0, 1.0),
    ("lam0_w1_wt2", 0.0, 1.0, 2.0),
]
DET = (["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], 0.175, 0.99, None)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    torch.set_num_threads(4)
    K, KEE, KE = R.K, R.KEE, R.KE
    ctx = K.Ctx(GH / "gta-mix")
    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn
    from tutortab import tab_eval as te
    cfg, models, costs, probe = R.load_r5_models(ROOT / "models/playing_model_r5", fg, fnn)
    names, on_thr, fr_thr, md = DET
    cache = {}
    t0 = time.time()
    for it in ctx.items:
        probs = KE.load_ensemble_probs(names, it["id"])
        raw = KE.decode_capped(probs, on_thr, fr_thr, md, ctx.windows(it))
        if it["kind"] == "screen":
            raw = ctx.TL.notes_in_windows(raw, ctx.TL.merged_windows(it["spans"], 3.0))
        shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
        ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")}
                     for n in raw if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
        if not ns:
            cache[it["id"]] = (raw, ns, None, None)
            continue
        full_emb = np.load(KEE.EMB_CACHE / f"{it['id']}.npy", mmap_mode="r")
        pr = KEE.probe_probs(probe, full_emb, ns, te)
        for n, p in zip(ns, pr):
            n["cnn"] = p
        lps = [fnn.log_probs(m, ns, True, "cpu") for m in models]
        with np.errstate(divide="ignore"):
            lp = np.log(np.mean([np.exp(x) for x in lps], axis=0))
        cache[it["id"]] = (raw, ns, lp, pr)
    log(f"features for {len(ctx.items)} dev items ({time.time() - t0:.0f}s)")

    summary, rows_all = {}, {}
    for key, lam, cnn_w, wt in SETTINGS:
        c = fg.HandCosts.from_json(costs.to_json())
        c.w_extra = 1.0
        c.w_trans = wt
        rows = []
        for it in ctx.items:
            raw, ns, lp, pr = cache[it["id"]]
            if not ns:
                pred = []
            else:
                extra = lam * np.where(np.isfinite(lp), -lp, 1e9)
                if cnn_w > 0:
                    for j, p in enumerate(pr):
                        if p is not None:
                            extra[j, 1:] += cnn_w * -np.log(np.asarray(p) + 1e-3)
                out_pos = fg.decode(ns, c, extra=extra)
                pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
            rows.append(KEE.score_fingered(ctx, it, pred, raw, key, te))
        s = ctx.summarize(rows)[key]
        summary[key], rows_all[key] = s, rows
        log(f"{key:22s} standing(A e2e)={s['standing']:.4f} AB={s['e2e_mean_AB']:.4f} gs_e2e={s['guitarset_e2e']:.4f} "
            f"det_A={s['det_mean_A']:.4f} gs_det={s['guitarset_det']:.4f}")

    base = ctx.grade_rows(rows_all[SETTINGS[0][0]])
    boot = {k: K.SW.paired_bootstrap(ctx.grade_rows(rows_all[k]), base, n=10000) for k, *_ in SETTINGS[1:]}
    for k, b in boot.items():
        log(k, "vs shipped:", b)
    OUT.write_text(json.dumps({
        "protocol": "DEV ONLY e2e (12 Grade-A dev lessons [standing] + AB mean + GuitarSet-04), gta-cloud harness "
                    "eval_r5_and_sepv2.py read-only, detector ens_all3 @0.175/0.99, probe on cached mix_v1_s1 "
                    "full-frame embeddings; only (lambda, cnn_weight, w_trans) vary.",
        "reference_ens_all3_r5": {"standing": 0.598, "guitarset_e2e": 0.7606},
        "settings": {k: dict(lam=l, cnn_w=w, w_trans=t) for k, l, w, t in SETTINGS},
        "summary": summary, "bootstrap_vs_shipped": boot,
        "per_file": {k: {r["file"]: [r["e2e_recall"], r["e2e_precision"]] for r in v} for k, v in rows_all.items()},
    }, indent=1))
    log("->", OUT)


if __name__ == "__main__":
    main()
