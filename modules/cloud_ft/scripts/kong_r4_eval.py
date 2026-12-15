"""Evaluate top Kong single models, ensembles, and r7 through playing_model_r4 (cnn4b + r4_ab BiGRU + HMM) on dev.

Inference only, dev only. Uses playing_model_r4's own string_cnn.pt (cnn4b-all-s0) with a separate CNN cache tag.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import kong_e2e_sweep as K  # noqa: E402
import kong_ensemble_eval as KE  # noqa: E402

SW = K.SW


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_r4_pool(E, pm_dir: Path):
    from tutortab.tab_predict import StringCNN
    pool = E.Pool(model_dir=pm_dir, device="cpu", cnn_tag="mix_r4")
    cnn_path = pm_dir / pool.cfg["cnn_model"]
    pool._cnn = StringCNN(cnn_path)
    pool._cnn._load()
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", default=str(K.GH / "gta-mix"))
    ap.add_argument("--pm-dir", default=str(K.GH / "gta-model/models/playing_model_r4"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    ctx = K.Ctx(Path(a.source_root))
    pm_dir = Path(a.pm_dir).resolve()
    ctx.pool = make_r4_pool(ctx.E, pm_dir)
    log(f"loaded playing_model_r4: {ctx.pool.name} ({pm_dir})")

    out_dir = K.CACHE / "kong_r4"
    out_dir.mkdir(parents=True, exist_ok=True)
    fj = out_dir / "eval.files.jsonl"
    done = K.read_rows(fj)

    configs = [
        ("r7_r4", None, None, None, None),
        ("mix_s0_r4:o0.2_f0.97", ["kong_mix_v1_s0"], 0.2, 0.97, None),
        ("mix_s1_r4:o0.15_f0.9999", ["kong_mix_v1_s1"], 0.15, 0.9999, None),
        ("mix_s1_r4:o0.15_f0.5_cap0.3", ["kong_mix_v1_s1"], 0.15, 0.5, 0.3),
        ("sep_s0_r4:o0.15_f0.999", ["kong_sep_v1_s0"], 0.15, 0.999, None),
        ("ens_mix_s01_r4:o0.175_f0.97", ["kong_mix_v1_s0", "kong_mix_v1_s1"], 0.175, 0.97, None),
        ("ens_s1_sep_r4:o0.15_f0.999", ["kong_mix_v1_s1", "kong_sep_v1_s0"], 0.15, 0.999, None),
        ("ens_s1_sep_r4:o0.175_f0.99", ["kong_mix_v1_s1", "kong_sep_v1_s0"], 0.175, 0.99, None),
        ("ens_all3_r4:o0.175_f0.99", ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], 0.175, 0.99, None),
        ("mix_v2_v4_s0_r4:o0.15_f0.95", ["kong_mix_v2_v4_s0"], 0.15, 0.95, None),
        ("mix_v2_v4_s0_r4:o0.15_f0.5_cap0.3", ["kong_mix_v2_v4_s0"], 0.15, 0.5, 0.3),
        ("ens_all4_r4:o0.15_f0.99", ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0", "kong_mix_v2_v4_s0"], 0.15, 0.99, None),
        ("ens_all4_r4:o0.175_f0.99", ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0", "kong_mix_v2_v4_s0"], 0.175, 0.99, None),
        ("ens_all4_r4:o0.175_f0.97", ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0", "kong_mix_v2_v4_s0"], 0.175, 0.97, None),
    ]

    summary = {}
    all_rows = {}
    with open(fj, "a") as fh:
        for dkey, mlist, on, fr, md in configs:
            t0 = time.time()
            rows = []
            for it in ctx.items:
                fid = it["id"]
                if fid in done.get(dkey, {}):
                    rows.append(done[dkey][fid])
                    continue
                if mlist is None:
                    notes = K.r7_notes(ctx, it)
                else:
                    probs = KE.load_ensemble_probs(mlist, fid)
                    notes = KE.decode_capped(probs, on, fr, md, ctx.windows(it))
                r = ctx.score_file(it, notes, dkey)
                done.setdefault(dkey, {})[fid] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                rows.append(r)
            s = ctx.summarize(rows)[dkey]
            summary[dkey] = s
            all_rows[dkey] = rows
            log(f"{dkey}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f} ({time.time() - t0:.0f}s)")

    # Paired bootstrap vs r7+r3 and vs sep_s0+r3 and vs ens_s1_sep+r3
    r7_r3 = ctx.grade_rows(list(K.laptop_rows(ctx, K.R7_FILES).values()))
    sep_r3 = ctx.grade_rows(list(K.read_rows(K.CACHE / "kong_sep_v1_s0" / "sweep.files.jsonl")["0.15/0.999/0"].values()))
    ens_r3 = ctx.grade_rows(list(K.read_rows(K.CACHE / "ensembles" / "eval.files.jsonl")["ens_s1_sep:o0.15_f0.999"].values()))

    boot = {}
    for dkey in summary:
        ka = ctx.grade_rows(all_rows[dkey])
        boot[f"{dkey}_vs_r7_r3"] = SW.paired_bootstrap(ka, r7_r3, n=a.boot)
        boot[f"{dkey}_vs_sep_r3"] = SW.paired_bootstrap(ka, sep_r3, n=a.boot)
        boot[f"{dkey}_vs_ens_s1_sep_r3"] = SW.paired_bootstrap(ka, ens_r3, n=a.boot)

    best_key = max(summary, key=lambda k: summary[k]["standing"])
    out = {
        "protocol": "dev-only (12 grade-A dev lessons standing F1 + GuitarSet-04); playing_model_r4 (r4_ab/d4 + cnn4b)",
        "playing_model": str(pm_dir),
        "best": best_key,
        "summary": summary,
        "bootstrap": boot,
    }
    dst = HERE / "results" / "kong-r4-e2e.json"
    dst.write_text(json.dumps(out, indent=1))
    log(f"BEST with r4: {best_key} -> {summary[best_key]}")
    log("->", dst)


if __name__ == "__main__":
    main()
