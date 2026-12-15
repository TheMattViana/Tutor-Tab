"""Evaluate multi-seed Kong probability ensembles and calibration-free max-duration clamping on dev (inference only).

Usage:
    nice -n 10 $P scripts/kong_ensemble_eval.py --boot 10000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import kong_e2e_sweep as K  # noqa: E402

SW = K.SW


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_ensemble_probs(names: list[str], item_id: str) -> list[tuple]:
    """Average (onset, frame, offset) probabilities across cached models for one dev item."""
    all_w = [SW.load_probs(K.CACHE / n / "probs" / f"{item_id}.npz") for n in names]
    n_win = len(all_w[0])
    out = []
    for i in range(n_win):
        w0 = all_w[0][i][0]
        # Align minor length differences if any (should be identical)
        t_min = min(w[i][1].shape[0] for w in all_w)
        on = np.mean([w[i][1][:t_min] for w in all_w], axis=0).astype(np.float32)
        fr = np.mean([w[i][2][:t_min] for w in all_w], axis=0).astype(np.float32)
        off = np.mean([w[i][3][:t_min] for w in all_w], axis=0).astype(np.float32)
        out.append((w0, on, fr, off))
    return out


def decode_capped(windows, onset_thr: float, frame_thr: float, max_dur_s: float | None,
                  keep_spans) -> list[dict]:
    notes = SW.decode_item(windows, onset_thr, frame_thr, K.FPS, K.MIDI_LO, keep_spans)
    if max_dur_s is not None:
        notes = [dict(n, dur=round(min(float(n["dur"]), max_dur_s), 4)) for n in notes]
    return notes


def eval_config(ctx, probs_by_id: dict, det_key: str, onset_thr: float, frame_thr: float,
                max_dur_s: float | None, done: dict, fh) -> list[dict]:
    rows = []
    for it in ctx.items:
        fid = it["id"]
        if fid in done.get(det_key, {}):
            rows.append(done[det_key][fid])
            continue
        notes = decode_capped(probs_by_id[fid], onset_thr, frame_thr, max_dur_s, ctx.windows(it))
        r = ctx.score_file(it, notes, det_key)
        done.setdefault(det_key, {})[fid] = r
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", default=str(K.GH / "gta-mix"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    ctx = K.Ctx(Path(a.source_root))
    out_dir = K.CACHE / "ensembles"
    out_dir.mkdir(parents=True, exist_ok=True)
    fj = out_dir / "eval.files.jsonl"
    done = K.read_rows(fj)

    models = {
        "mix_s0": ["kong_mix_v1_s0"],
        "mix_s1": ["kong_mix_v1_s1"],
        "sep_s0": ["kong_sep_v1_s0"],
        "ens_mix_s01": ["kong_mix_v1_s0", "kong_mix_v1_s1"],
        "ens_s1_sep": ["kong_mix_v1_s1", "kong_sep_v1_s0"],
        "ens_all3": ["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"],
    }

    summary = {}
    all_rows = {}

    with open(fj, "a") as fh:
        # 1. Calibration-free max-duration clamping on single models (at stable frame_thr=0.5)
        for mkey in ("mix_s0", "mix_s1", "sep_s0"):
            probs = {it["id"]: load_ensemble_probs(models[mkey], it["id"]) for it in ctx.items}
            on_best = 0.2 if mkey == "mix_s0" else 0.15
            for md in (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30):
                dkey = f"{mkey}:o{on_best:g}_f0.5_cap{md:g}"
                rows = eval_config(ctx, probs, dkey, on_best, 0.5, md, done, fh)
                s = ctx.summarize(rows)[dkey]
                summary[dkey] = s
                all_rows[dkey] = rows
                log(f"{dkey}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f}")
            del probs

        # 2. Ensembles: sweep onset x (high frame_thr AND explicit max_dur_s cap)
        for ekey in ("ens_mix_s01", "ens_s1_sep", "ens_all3"):
            probs = {it["id"]: load_ensemble_probs(models[ekey], it["id"]) for it in ctx.items}
            for on in (0.125, 0.15, 0.175, 0.2):
                for fr in (0.95, 0.97, 0.99, 0.995, 0.999):
                    dkey = f"{ekey}:o{on:g}_f{fr:g}"
                    rows = eval_config(ctx, probs, dkey, on, fr, None, done, fh)
                    s = ctx.summarize(rows)[dkey]
                    summary[dkey] = s
                    all_rows[dkey] = rows
                    log(f"{dkey}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f}")
                for md in (0.08, 0.12, 0.15, 0.20):
                    dkey = f"{ekey}:o{on:g}_f0.5_cap{md:g}"
                    rows = eval_config(ctx, probs, dkey, on, 0.5, md, done, fh)
                    s = ctx.summarize(rows)[dkey]
                    summary[dkey] = s
                    all_rows[dkey] = rows
                    log(f"{dkey}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f}")
            del probs

    # Pick best per group + paired bootstrap against r7 and single models
    r7_rows = list(K.laptop_rows(ctx, K.R7_FILES).values())
    r7_grade = ctx.grade_rows(r7_rows)
    s0_rows = list(K.read_rows(K.CACHE / "kong_mix_v1_s0" / "sweep.files.jsonl")["0.2/0.97/0"].values())
    s0_grade = ctx.grade_rows(s0_rows)
    sep_rows = list(K.read_rows(K.CACHE / "kong_sep_v1_s0" / "sweep.files.jsonl")["0.15/0.999/0"].values())
    sep_grade = ctx.grade_rows(sep_rows)

    best_by_group = {}
    for g in ("mix_s0", "mix_s1", "sep_s0", "ens_mix_s01", "ens_s1_sep", "ens_all3"):
        sub = {k: v for k, v in summary.items() if k.startswith(g + ":")}
        if sub:
            bk = max(sub, key=lambda k: sub[k]["standing"])
            best_by_group[g] = {"key": bk, **sub[bk]}

    boot = {}
    for g, info in best_by_group.items():
        ka = ctx.grade_rows(all_rows[info["key"]])
        boot[f"{g}_vs_r7"] = SW.paired_bootstrap(ka, r7_grade, n=a.boot)
        boot[f"{g}_vs_mix_s0"] = SW.paired_bootstrap(ka, s0_grade, n=a.boot)
        boot[f"{g}_vs_sep_s0"] = SW.paired_bootstrap(ka, sep_grade, n=a.boot)

    out = {
        "protocol": "dev-only (12 grade-A dev lessons standing F1 + GuitarSet-04); probability-averaged ensembles and max_dur_s capping",
        "best_by_group": best_by_group,
        "bootstrap": boot,
        "all_points": summary,
    }
    dst = HERE / "results" / "kong-ensemble-eval.json"
    dst.write_text(json.dumps(out, indent=1))
    log("BEST BY GROUP:")
    for g, info in best_by_group.items():
        log(f"  {g}: {info['key']} standing={info['standing']:.4f} det_A={info['det_mean_A']:.4f} gs_e2e={info['guitarset_e2e']:.4f}")
    log("->", dst)


if __name__ == "__main__":
    main()
