"""Locked final test-set evaluation script for TutorTab (DRY-RUN by default; never touches test without --confirm-final-test).

Evaluates the locked dev progression (selected strictly on dev, zero test peeking):
  1. kong_ens_all3_r4   : Kong ens_all3 (mix_v1_s0 + mix_v1_s1 + sep_v1_s0) @ 0.175/0.99 + playing_model_r4
  2. kong_sep_s0_r4     : Kong sep_v1_s0 (single model) @ 0.15/0.999 + playing_model_r4
  3. kong_sep_v2_s0_r5  : Kong sep_v2_bandmix_s0 (calibrated, single model) @ 0.15/0.7 + cap 0.35s + playing_model_r5
  4. kong_sep_v2_s0s1_r5: Kong sep_v2_bandmix_s0 + s1 (calibrated 2-seed ensemble) @ 0.175/0.7 + cap 0.35s + playing_model_r5

Usage:
    $P scripts/run_final_test.py                     # dry-run: verifies all checkpoints, models, and code paths exist
    $P scripts/run_final_test.py --confirm-final-test --device mps
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent

PROBE_KONG_CKPT = HERE / "outputs/cloud_results/mix_v1_kong_s1/results/best_weights.pt"

LOCKED_SYSTEMS = {
    "kong_ens_all3_r4": {
        "checkpoints": [
            HERE / "outputs/cloud_results/mix_v1_kong_s0/results/best_weights.pt",
            HERE / "outputs/cloud_results/mix_v1_kong_s1/results/best_weights.pt",
            HERE / "outputs/cloud_results/sep_v1_kong_s0/results/best_weights.pt",
        ],
        "onset_thr": 0.175,
        "frame_thr": 0.99,
        "max_dur_s": None,
        "playing_model_dir": GH / "gta-model/models/playing_model_r4",
        "dev_standing_f1": 0.5851,
        "dev_gs_e2e": 0.7160,
    },
    "kong_sep_s0_r4": {
        "checkpoints": [
            HERE / "outputs/cloud_results/sep_v1_kong_s0/results/best_weights.pt",
        ],
        "onset_thr": 0.15,
        "frame_thr": 0.999,
        "max_dur_s": None,
        "playing_model_dir": GH / "gta-model/models/playing_model_r4",
        "dev_standing_f1": 0.5803,
        "dev_gs_e2e": 0.7120,
    },
    "kong_sep_v2_s0_r5": {
        "checkpoints": [
            HERE / "outputs/cloud_results/sep_v2_bandmix_kong_s0/results/best_weights.pt",
        ],
        "onset_thr": 0.15,
        "frame_thr": 0.7,
        "max_dur_s": 0.35,
        "playing_model_dir": GH / "gta-model/models/playing_model_r5",
        "dev_standing_f1": 0.6014,
        "dev_gs_e2e": 0.7722,
    },
    "kong_sep_v2_s0s1_r5": {
        "checkpoints": [
            HERE / "outputs/cloud_results/sep_v2_bandmix_kong_s0/results/best_weights.pt",
            HERE / "outputs/cloud_results/sep_v2_bandmix_kong_s1/results/best_weights.pt",
        ],
        "onset_thr": 0.175,
        "frame_thr": 0.7,
        "max_dur_s": 0.35,
        "playing_model_dir": GH / "gta-model/models/playing_model_r5",
        "dev_standing_f1": 0.5930,
        "dev_gs_e2e": 0.7730,
    },
}


def verify_assets() -> list[str]:
    errs = []
    if not PROBE_KONG_CKPT.exists():
        errs.append(f"missing probe backbone checkpoint {PROBE_KONG_CKPT}")
    for name, spec in LOCKED_SYSTEMS.items():
        for ck in spec["checkpoints"]:
            if not ck.exists():
                errs.append(f"{name}: missing checkpoint {ck}")
        pm = spec["playing_model_dir"]
        if not (pm / "config.json").exists():
            errs.append(f"{name}: missing playing model config {pm / 'config.json'}")
        else:
            cfg = json.loads((pm / "config.json").read_text())
            if cfg.get("audio_feature") == "kong_string_probe":
                pr = pm / cfg["kong_probe_model"]
                if not pr.exists():
                    errs.append(f"{name}: missing kong string probe {pr}")
            else:
                if not (pm / cfg["cnn_model"]).exists():
                    errs.append(f"{name}: missing string CNN {pm / cfg['cnn_model']}")
    return errs


def load_16k(path, np):
    import subprocess
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def extract_note_embs_mps(model, x, notes, dev, KM, torch, np):
    """Extract (len(notes), 1024) float32 embeddings in-memory around only the note times (0 bytes disk!)."""
    if not notes:
        return np.zeros((0, 1024), np.float32)
    T_ = len(x) // KM.HOP + 1
    cf, of = int(10.0 * KM.FPS), int(1.0 * KM.FPS)
    step = cf - 2 * of
    n = (cf - 1) * KM.HOP
    # Only run Kong on 10s chunks that actually contain at least one note!
    note_frames = [int(round(float(nt["t"]) * KM.FPS)) for nt in notes]
    needed_starts = sorted({max(0, (c // step) * step) for c in note_frames})
    f_buf, o_buf = [], []

    def hk_f(_m, inp):
        f_buf.append(inp[0].detach().cpu().numpy())

    def hk_o(_m, inp):
        o_buf.append(inp[0].detach().cpu().numpy())

    h1 = model.frame_model.fc.register_forward_pre_hook(hk_f)
    h2 = model.reg_onset_model.fc.register_forward_pre_hook(hk_o)
    chunk_map = {}
    try:
        clips = []
        for s in needed_starts:
            a0 = (s - of) * KM.HOP
            seg = np.zeros(n, np.float32)
            lo, hi = max(0, a0), min(len(x), a0 + n)
            if hi > lo:
                seg[lo - a0: hi - a0] = x[lo:hi]
            clips.append((s, seg))
        with torch.no_grad():
            for i in range(0, len(clips), 8):
                grp = clips[i: i + 8]
                f_buf.clear(); o_buf.clear()
                _ = model(torch.from_numpy(np.stack([g[1] for g in grp])).to(dev))
                emb = np.concatenate([f_buf[0], o_buf[0]], axis=-1)
                for j, (s, _) in enumerate(grp):
                    chunk_map[s] = emb[j][of: of + step].astype(np.float32)
    finally:
        h1.remove(); h2.remove()

    X = np.zeros((len(notes), 1024), np.float32)
    for k, c in enumerate(note_frames):
        s = max(0, (c // step) * step)
        ch = chunk_map.get(s)
        if ch is None:
            continue
        loc = c - s
        a, b = max(0, loc), min(len(ch), loc + 6)
        if b > a:
            X[k] = ch[a:b].mean(axis=0)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final-test", action="store_true",
                    help="REQUIRED to actually read and score the held-out test split (one-shot final evaluation).")
    ap.add_argument("--source-root", default=str(GH / "gta-mix"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    errs = verify_assets()
    if errs:
        raise SystemExit("Asset verification failed:\n" + "\n".join(errs))

    print("Asset check PASSED for all locked systems:")
    for name, spec in LOCKED_SYSTEMS.items():
        cap_s = f", cap={spec['max_dur_s']}s" if spec["max_dur_s"] else ""
        print(f"  - {name}: {len(spec['checkpoints'])} ckpt(s), thr={spec['onset_thr']}/{spec['frame_thr']}{cap_s}, "
              f"pm={spec['playing_model_dir'].name}, dev_standing={spec['dev_standing_f1']:.4f}, dev_gs={spec['dev_gs_e2e']:.4f}")

    if not a.confirm_final_test:
        print("\nDRY-RUN complete. Test split was NOT read. Pass --confirm-final-test when ready for the final run.")
        return

    # Full test-set evaluation path (only executed with explicit --confirm-final-test)
    import numpy as np
    import torch
    torch.set_num_threads(6)
    sys.path.insert(0, str(HERE / "scripts"))
    sys.path.insert(0, str(HERE / "src"))
    sys.path.insert(0, str(GH / "gta-cloud/src/tutortab"))
    import eval_r5_and_sepv2 as ER5  # noqa: E402
    import kong_e2e_sweep as K  # noqa: E402
    import kong_embed_e2e as KEE  # noqa: E402
    import kong_r4_eval as KR4  # noqa: E402
    import kong_sep_eval as KS  # noqa: E402

    ctx = K.Ctx(Path(a.source_root))
    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn
    from tutortab import tab_eval as te

    gs_test, sc_test = ctx.EV.split_items("test")
    test_items = gs_test + sc_test
    print(f"Loaded held-out test split: {len(gs_test)} GuitarSet-05 + {len(sc_test)} test lessons", flush=True)

    out = {"created": time.strftime("%Y-%m-%d %H:%M"), "n_guitarset_test": len(gs_test),
           "n_lesson_test": len(sc_test), "systems": {}, "bootstrap": {}}
    cache_dir = HERE / "outputs/cache/final_test_probs"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Infer note probabilities for all unique Kong checkpoints on held-out test items
    unique_ckpts = sorted({ck for spec in LOCKED_SYSTEMS.values() for ck in spec["checkpoints"]})
    for ck in unique_ckpts:
        tag = ck.parent.parent.name
        cdir = cache_dir / tag
        cdir.mkdir(parents=True, exist_ok=True)
        need = [it for it in test_items if not (cdir / f"{it['id']}.npz").exists()]
        if not need:
            print(f"  infer {tag}: all {len(test_items)} cached", flush=True)
            continue
        model, hp, ks, _, KM = KS.load_kong(ck.parent, a.device)
        t0 = time.time()
        for i, it in enumerate(need):
            pf = cdir / f"{it['id']}.npz"
            x = load_16k(it["audio_src"], np)
            wins = [[0.0, len(x) / 16000.0]] if it["kind"] == "guitarset" else ctx.TL.merged_windows(it["spans"], 6.0, len(x) / 16000.0)
            w_out = []
            for a0, b0 in wins:
                seg = x[int(round(a0 * 16000)):int(round(b0 * 16000))]
                on, fr, off = K.infer3(model, seg, a.device, ks, hp, torch, KM)
                w_out.append((a0, on, fr, off))
            K.SW.save_probs(pf, w_out)
            if (i + 1) % 20 == 0 or (i + 1) == len(need):
                print(f"  infer {tag}: {i + 1}/{len(need)} ({time.time() - t0:.0f}s)", flush=True)
        del model

    # 2. Load probe backbone once for in-memory r5 embedding extraction (0 disk usage!)
    probe_backbone, _, _, _, KM_probe = KS.load_kong(PROBE_KONG_CKPT.parent, a.device)

    # 3. Score each locked system on held-out test items
    all_rows = {}
    for name, spec in LOCKED_SYSTEMS.items():
        pm_dir = spec["playing_model_dir"]
        pm_cfg = json.loads((pm_dir / "config.json").read_text())
        use_r5 = pm_cfg.get("audio_feature") == "kong_string_probe"
        if use_r5:
            r5_cfg, r5_models, r5_costs, probe = ER5.load_r5_models(pm_dir, fg, fnn)
            lam = float(r5_cfg["lambda"])
            cnn_w = float(r5_cfg.get("cnn_weight", 1.0))
        else:
            ctx.pool = KR4.make_r4_pool(ctx.E, pm_dir)

        tags = [ck.parent.parent.name for ck in spec["checkpoints"]]
        rows = []
        for it in test_items:
            all_w = [K.SW.load_probs(cache_dir / t / f"{it['id']}.npz") for t in tags]
            ens_w = []
            for wi in range(len(all_w[0])):
                w0 = all_w[0][wi][0]
                tmin = min(w[wi][1].shape[0] for w in all_w)
                ens_w.append((
                    w0,
                    np.mean([w[wi][1][:tmin] for w in all_w], axis=0).astype(np.float32),
                    np.mean([w[wi][2][:tmin] for w in all_w], axis=0).astype(np.float32),
                    np.mean([w[wi][3][:tmin] for w in all_w], axis=0).astype(np.float32),
                ))
            raw = K.SW.decode_item(ens_w, spec["onset_thr"], spec["frame_thr"], K.FPS, K.MIDI_LO, ctx.windows(it))
            if spec["max_dur_s"] is not None:
                raw = [dict(n, dur=round(min(float(n["dur"]), spec["max_dur_s"]), 4)) for n in raw]

            if not use_r5:
                rows.append(ctx.score_file(it, raw, name))
            else:
                if it["kind"] == "screen":
                    raw = ctx.TL.notes_in_windows(raw, ctx.TL.merged_windows(it["spans"], 3.0))
                shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
                ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")}
                             for n in raw if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
                if not ns:
                    pred = []
                else:
                    x_aud = load_16k(it["audio_src"], np)
                    X_emb = extract_note_embs_mps(probe_backbone, x_aud, ns, a.device, KM_probe, torch, np)
                    midi_arr = np.array([int(n["pitch"]) for n in ns], dtype=np.int64)
                    mask_arr = np.zeros((len(ns), 6), bool)
                    for k_i, n in enumerate(ns):
                        for s_i, _ in te.positions_for(int(n["pitch"]), "standard", 0, 22):
                            mask_arr[k_i, s_i - 1] = True
                    with torch.no_grad():
                        pr_np = torch.softmax(probe(torch.from_numpy(X_emb), torch.from_numpy(midi_arr), torch.from_numpy(mask_arr)), dim=1).numpy()
                    pr = [pr_np[k_i].tolist() if mask_arr[k_i].any() else None for k_i in range(len(ns))]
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
                rows.append(KEE.score_fingered(ctx, it, pred, raw, name, te))

        all_rows[name] = rows
        out["systems"][name] = {"summary": ctx.summarize(rows)[name], "rows": rows}
        print(f"FINAL TEST {name}: {out['systems'][name]['summary']}", flush=True)

    # 4. Paired bootstraps on held-out Grade-A test lessons
    base_rows = ctx.grade_rows(all_rows["kong_ens_all3_r4"])
    for name in ("kong_sep_v2_s0_r5", "kong_sep_v2_s0s1_r5"):
        out["bootstrap"][f"{name}_vs_ens_all3_r4"] = K.SW.paired_bootstrap(
            ctx.grade_rows(all_rows[name]), base_rows, n=a.boot
        )
        print(f"BOOT {name} vs ens_all3_r4:", out["bootstrap"][f"{name}_vs_ens_all3_r4"], flush=True)

    dst = HERE / "results" / "final-test-eval.json"
    dst.write_text(json.dumps(out, indent=1))
    print("WROTE ->", dst, flush=True)


if __name__ == "__main__":
    main()
