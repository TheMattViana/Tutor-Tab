"""Official dev-only E2E evaluation of `playing_model_r5` + `sep_v2_bandmix_kong_s0` (step 33k) & ensembles.

Evaluates on the 12 Grade-A dev lessons + GuitarSet-04 (dev only — zero test split access) with 10,000-resample
paired bootstraps against `r7 + r3` and `ens_all3 + r4`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(GH / "gta-cloud/src/tutortab"))

import kong_e2e_sweep as K  # noqa: E402
import kong_embed_e2e as KEE  # noqa: E402
import kong_ensemble_eval as KE  # noqa: E402
import kong_r4_eval as KR4  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_r5_models(pm_dir: Path, fg, fnn):
    cfg = json.loads((pm_dir / "config.json").read_text())
    models = [fnn.load(pm_dir / c, "cpu")[0] for c in cfg["checkpoints"]]
    costs = fg.HandCosts.from_json(json.loads((pm_dir / cfg["hmm"]).read_text()))
    costs.w_extra = 1.0
    pck = torch.load(pm_dir / cfg["kong_probe_model"], map_location="cpu", weights_only=False)
    probe = KEE.Probe(pck["d_in"])
    probe.load_state_dict(pck["state_dict"])
    probe.eval()
    return cfg, models, costs, probe


def eval_system(ctx, det_key: str, names: list[str], on_thr: float, fr_thr: float, max_dur: float | None,
                r5_cfg, r5_models, r5_costs, probe, fg, fnn, te):
    lam = float(r5_cfg["lambda"])
    cnn_w = float(r5_cfg.get("cnn_weight", 1.0))
    rows = []
    for it in ctx.items:
        probs = KE.load_ensemble_probs(names, it["id"])
        raw = KE.decode_capped(probs, on_thr, fr_thr, max_dur, ctx.windows(it))
        if it["kind"] == "screen":
            raw = ctx.TL.notes_in_windows(raw, ctx.TL.merged_windows(it["spans"], 3.0))
        shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
        ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")}
                     for n in raw if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
        if not ns:
            pred = []
        else:
            full_emb = np.load(KEE.EMB_CACHE / f"{it['id']}.npy", mmap_mode="r")
            pr = KEE.probe_probs(probe, full_emb, ns, te)
            for n, p in zip(ns, pr):
                n["cnn"] = p
            lps = [fnn.log_probs(m, ns, True, "cpu") for m in r5_models]
            with np.errstate(divide="ignore"):
                lp = np.log(np.mean([np.exp(x) for x in lps], axis=0))
            extra = lam * np.where(np.isfinite(lp), -lp, 1e9)
            if cnn_w > 0:
                for j, p in enumerate(pr):
                    if p is not None:
                        extra[j, 1:] += cnn_w * -np.log(np.asarray(p) + 1e-3)
            out_pos = fg.decode(ns, r5_costs, extra=extra)
            pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
        rows.append(KEE.score_fingered(ctx, it, pred, raw, det_key, te))
    return rows, ctx.summarize(rows)[det_key]


def main():
    torch.set_num_threads(6)
    ctx = K.Ctx(GH / "gta-mix")
    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn
    from tutortab import tab_eval as te

    r5_dir = GH / "gta-model/models/playing_model_r5"
    r5_cfg, r5_models, r5_costs, probe = load_r5_models(r5_dir, fg, fnn)
    log(f"loaded playing_model_r5 ({r5_cfg['name']}, {len(r5_models)} seeds, lam={r5_cfg['lambda']}, cnn_w={r5_cfg['cnn_weight']})")

    configs = [
        ("ens_all3_r5", ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], 0.175, 0.99, None),
        ("sepv2_s0_33k_r5_015_07", ["sep_v2_bandmix_s0_33k"], 0.15, 0.7, 0.35),
        ("sepv2_s1_r5_015_07", ["sep_v2_bandmix_s1"], 0.15, 0.7, 0.35),
        ("sepv2_s0s1_r5_015_05", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1"], 0.15, 0.5, 0.35),
        ("sepv2_s0s1_r5_015_07", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1"], 0.15, 0.7, 0.35),
        ("sepv2_s0s1_r5_0175_05", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1"], 0.175, 0.5, 0.35),
        ("sepv2_s0s1_r5_0175_07", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1"], 0.175, 0.7, 0.35),
        ("sepv2_s0s1_r5_020_07", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1"], 0.20, 0.7, 0.35),
        ("ens_v2_s0s1_mix1_r5_0175_07", ["sep_v2_bandmix_s0_33k", "sep_v2_bandmix_s1", "kong_mix_v1_s1"], 0.175, 0.7, 0.35),
    ]

    summary, all_rows = {}, {}
    for det_key, names, on_thr, fr_thr, md in configs:
        t0 = time.time()
        rows, s = eval_system(ctx, det_key, names, on_thr, fr_thr, md, r5_cfg, r5_models, r5_costs, probe, fg, fnn, te)
        summary[det_key] = s
        all_rows[det_key] = rows
        log(f"{det_key:26s} standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} AB={s['e2e_mean_AB']:.4f} "
            f"gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f} ({time.time()-t0:.1f}s)")

    r7_r3 = ctx.grade_rows(list(K.laptop_rows(ctx, K.R7_FILES).values()))
    boot = {}
    best_k = max(summary, key=lambda k: summary[k]["standing"])
    for k in summary:
        ka = ctx.grade_rows(all_rows[k])
        boot[f"{k}_vs_r7_r3"] = K.SW.paired_bootstrap(ka, r7_r3, n=10000)
        if k != "ens_all3_r5":
            boot[f"{k}_vs_ens_all3_r5"] = K.SW.paired_bootstrap(ka, ctx.grade_rows(all_rows["ens_all3_r5"]), n=10000)

    out = {
        "protocol": "dev-only (12 Grade-A lessons + GuitarSet-04); playing_model_r5 + sep_v2_bandmix_kong_s0 (step 33k)",
        "best": best_k,
        "summary": summary,
        "bootstrap": boot,
    }
    dst = HERE / "results" / "kong-r5-sepv2-dev.json"
    dst.write_text(json.dumps(out, indent=1))
    log(f"BEST: {best_k} -> {summary[best_k]}")
    log("vs r7+r3:", boot[f"{best_k}_vs_r7_r3"])
    log("->", dst)


if __name__ == "__main__":
    main()
