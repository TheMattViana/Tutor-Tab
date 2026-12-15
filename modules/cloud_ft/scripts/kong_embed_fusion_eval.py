"""End-to-end dev evaluation of the full 735-lesson Kong-embedding string probe fused with playing_model_r4 BiGRU+HMM.

Evaluates on the 12 Grade-A dev lessons + GuitarSet-04 (dev only) with 10,000-resample paired bootstraps against
`r7 + r3` and `Kong ens_all3 + r4` (baseline w=0).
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


def main():
    torch.set_num_threads(6)
    ctx = K.Ctx(GH / "gta-mix")
    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn
    from tutortab import tab_eval as te

    pool_r4 = KR4.make_r4_pool(ctx.E, GH / "gta-model/models/playing_model_r4")
    pck = torch.load(KEE.PROBE_CKPT, map_location="cpu", weights_only=False)
    probe = KEE.Probe(pck["d_in"])
    probe.load_state_dict(pck["state_dict"])
    probe.eval()
    log(f"loaded full probe (trained on {pck['res'].get('n_train_lessons')} lessons, {pck['res'].get('n_train_notes')} notes)")

    cache = {}
    for it in ctx.items:
        probs = KE.load_ensemble_probs(["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], it["id"])
        raw = KE.decode_capped(probs, 0.175, 0.99, None, ctx.windows(it))
        if it["kind"] == "screen":
            raw = ctx.TL.notes_in_windows(raw, ctx.TL.merged_windows(it["spans"], 3.0))
        shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
        ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")}
                     for n in raw if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
        if not ns:
            cache[it["id"]] = (raw, ns, None, None)
            continue
        for n, p in zip(ns, pool_r4.cnn_probs(it, ns, shift)):
            n["cnn"] = p
        lps = [fnn.log_probs(m, ns, True, "cpu") for m in pool_r4.models]
        with np.errstate(divide="ignore"):
            lp = np.log(np.mean([np.exp(x) for x in lps], axis=0))
        full_emb = np.load(KEE.EMB_CACHE / f"{it['id']}.npy", mmap_mode="r")
        pr = KEE.probe_probs(probe, full_emb, ns, te)
        cache[it["id"]] = (raw, ns, lp, pr)

    summary = {}
    all_rows = {}
    # Standalone probe + HMM (w=1) and fused r4 BiGRU + w * probe + HMM
    modes = [("probe_hmm_only", None)] + [(f"r4_plus_kongprobe_w{w:g}", w) for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)]
    for det_key, w in modes:
        rows = []
        for it in ctx.items:
            raw, ns, lp, pr = cache[it["id"]]
            if not ns:
                pred = []
            elif w is None:
                extra = np.zeros((len(ns), 7), np.float64)
                for j, p in enumerate(pr):
                    if p is not None:
                        extra[j, 1:] = -np.log(np.asarray(p) + 1e-3)
                out_pos = fg.decode(ns, pool_r4.costs, extra=extra)
                pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
            else:
                extra = float(pool_r4.cfg["lambda"]) * np.where(np.isfinite(lp), -lp, 1e9)
                if w > 0:
                    for j, p in enumerate(pr):
                        if p is not None:
                            extra[j, 1:] += w * -np.log(np.asarray(p) + 1e-3)
                out_pos = fg.decode(ns, pool_r4.costs, extra=extra)
                pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
            rows.append(KEE.score_fingered(ctx, it, pred, raw, det_key, te))
        s = ctx.summarize(rows)[det_key]
        summary[det_key] = s
        all_rows[det_key] = rows
        log(f"{det_key}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f}")

    r7_r3 = ctx.grade_rows(list(K.laptop_rows(ctx, K.R7_FILES).values()))
    base_r4 = ctx.grade_rows(all_rows["r4_plus_kongprobe_w0"])
    boot = {}
    for k in summary:
        if k == "r4_plus_kongprobe_w0":
            continue
        ka = ctx.grade_rows(all_rows[k])
        boot[f"{k}_vs_r7_r3"] = K.SW.paired_bootstrap(ka, r7_r3, n=10000)
        boot[f"{k}_vs_ens_all3_r4"] = K.SW.paired_bootstrap(ka, base_r4, n=10000)

    best_k = max(summary, key=lambda k: summary[k]["standing"])
    out = {
        "protocol": "dev-only (12 Grade-A lessons + GuitarSet-04); full 735-lesson Kong-embedding string probe + r4 BiGRU + HMM",
        "probe_meta": pck["res"],
        "best": best_k,
        "summary": summary,
        "bootstrap": boot,
    }
    dst = HERE / "results" / "kong-embed-fusion-e2e.json"
    dst.write_text(json.dumps(out, indent=1))
    log(f"BEST: {best_k} -> {summary[best_k]}")
    log("vs r7+r3:", boot[f"{best_k}_vs_r7_r3"])
    log("vs ens_all3+r4:", boot[f"{best_k}_vs_ens_all3_r4"])
    log("->", dst)


if __name__ == "__main__":
    main()
