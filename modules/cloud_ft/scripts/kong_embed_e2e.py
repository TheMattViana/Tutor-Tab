"""End-to-end dev evaluation of the frozen Kong-embedding string classifier (`kong_string_probe.pt`) on Kong detections.

Tests on the 12 Grade-A dev lessons + GuitarSet-04 (dev only):
  1. Standalone `kong_string_probe` argmax (zero HMM / BiGRU)
  2. `kong_string_probe` + HMM (r4_ab learned hand costs)
  3. `kong_string_probe` replacing `cnn4b` inside `playing_model_r4` (sweeping cnn_w in {0.0, 0.5, 1.0, 2.0})
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(GH / "gta-cloud/src/tutortab"))

import kong_e2e_sweep as K  # noqa: E402
import kong_ensemble_eval as KE  # noqa: E402
import kong_r4_eval as KR4  # noqa: E402
from cloud_ft import kong as KM  # noqa: E402

KONG_CKPT = HERE / "outputs/cloud_results/mix_v1_kong_s1/results/best_weights.pt"
PROBE_CKPT = GH / "gta-model/outputs/cache/kong_embed_lessons/kong_string_probe.pt"
EMB_CACHE = HERE / "outputs/cache/kong_embed_dev_full"


class Probe(nn.Module):
    def __init__(self, d_in=1024):
        super().__init__()
        self.pe = nn.Embedding(96, 32)
        self.net = nn.Sequential(
            nn.LayerNorm(d_in + 32),
            nn.Linear(d_in + 32, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 6),
        )

    def forward(self, x, midi, mask):
        h = torch.cat([x, self.pe(midi.clamp(0, 95))], dim=-1)
        lg = self.net(h)
        return lg.masked_fill(~mask, -1e9)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def extract_full_frame_embs(model, x: np.ndarray) -> np.ndarray:
    """Return (T, 1024) float16 embeddings for a full audio waveform (16 kHz mono)."""
    T_ = len(x) // KM.HOP + 1
    cf, of = int(10.0 * KM.FPS), int(1.0 * KM.FPS)
    step = cf - 2 * of
    starts = list(range(0, max(1, T_ - 2 * of), step)) or [0]
    n = (cf - 1) * KM.HOP
    f_buf, o_buf = [], []

    def hk_f(_m, inp):
        f_buf.append(inp[0].detach().cpu().numpy())

    def hk_o(_m, inp):
        o_buf.append(inp[0].detach().cpu().numpy())

    h1 = model.frame_model.fc.register_forward_pre_hook(hk_f)
    h2 = model.reg_onset_model.fc.register_forward_pre_hook(hk_o)
    full = np.zeros((T_, 1024), np.float16)
    try:
        clips = []
        for s in starts:
            a0 = (s - of) * KM.HOP
            seg = np.zeros(n, np.float32)
            lo, hi = max(0, a0), min(len(x), a0 + n)
            if hi > lo:
                seg[lo - a0: hi - a0] = x[lo:hi]
            clips.append((s, seg))
        with torch.no_grad():
            for i in range(0, len(clips), 4):
                grp = clips[i: i + 4]
                f_buf.clear(); o_buf.clear()
                _ = model(torch.from_numpy(np.stack([g[1] for g in grp])))
                emb = np.concatenate([f_buf[0], o_buf[0]], axis=-1)
                for j, (s, _) in enumerate(grp):
                    lo, hi = s, min(T_, s + step)
                    if hi > lo:
                        full[lo:hi] = emb[j][of: of + hi - lo].astype(np.float16)
    finally:
        h1.remove(); h2.remove()
    return full


def probe_probs(probe, full_emb: np.ndarray, notes: list[dict], te) -> list[list[float] | None]:
    if not notes:
        return []
    T_ = full_emb.shape[0]
    X = np.zeros((len(notes), full_emb.shape[1]), np.float32)
    midi = np.zeros(len(notes), np.int64)
    mask = np.zeros((len(notes), 6), bool)
    for k, n in enumerate(notes):
        c = int(round(float(n["t"]) * KM.FPS))
        a, b = max(0, c), min(T_, c + 6)
        if b > a:
            X[k] = full_emb[a:b].astype(np.float32).mean(axis=0)
        m = int(n["pitch"])
        midi[k] = m
        for s, _ in te.positions_for(m, "standard", 0, 22):
            mask[k, s - 1] = True
    with torch.no_grad():
        lg = probe(torch.from_numpy(X), torch.from_numpy(midi), torch.from_numpy(mask))
        pr = torch.softmax(lg, dim=1).numpy()
    out = []
    for k in range(len(notes)):
        out.append(pr[k].tolist() if mask[k].any() else None)
    return out


def score_fingered(ctx, it, pred_notes, raw_notes, det_key, te):
    d = ctx.TL.detect_scores([it], {it["id"]: raw_notes}, ref_fn=ctx.TL.ref_tab)[0]
    pt = te.make_tab(pred_notes, video_id=it["id"], source=det_key, full_spans=None, sparse=False)
    ref = ctx.TL.ref_tab(it, standard_pitch=True)
    r = te.evaluate(ref, pt, offset=0.0)
    r2 = te.evaluate(ref, pt, offset=0.0, tol=0.1)
    return {
        "det": det_key, "stem": "mix", "ref": "raw", "file": it["id"], "channel": ctx.channel(it),
        "recall_50ms": d["recall_50ms"], "precision_50ms": d["precision_50ms"],
        "recall_100ms": d["recall_100ms"], "precision_100ms": d["precision_100ms"],
        "e2e_recall": r["end_to_end"]["recall"], "e2e_precision": r["end_to_end"]["precision"],
        "e2e_recall_100": r2["end_to_end"]["recall"], "e2e_precision_100": r2["end_to_end"]["precision"],
    }


def main():
    torch.set_num_threads(6)
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    ctx = K.Ctx(GH / "gta-mix")
    from tutortab import tab_eval as te
    pool_r4 = KR4.make_r4_pool(ctx.E, GH / "gta-model/models/playing_model_r4")

    pck = torch.load(PROBE_CKPT, map_location="cpu", weights_only=False)
    probe = Probe(pck["d_in"])
    probe.load_state_dict(pck["state_dict"])
    probe.eval()

    # Extract full-frame embeddings once per dev item (cached as float16 .npy)
    need = [it for it in ctx.items if not (EMB_CACHE / f"{it['id']}.npy").exists()]
    if need:
        log(f"extracting full-frame Kong embeddings for {len(need)} dev items...")
        ck = torch.load(KONG_CKPT, map_location="cpu", weights_only=False)
        model = KM.KongNoteModel()
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        model.eval()
        t0 = time.time()
        for i, it in enumerate(need):
            key = ("gs_" if it["kind"] == "guitarset" else "yt_") + it["id"]
            f_aud = ctx.ld.CACHE / "audio" / f"{key}.npy"
            x = np.load(f_aud).astype(np.float32) if f_aud.exists() else ctx.ld.decode(Path(it["audio_src"]))
            emb = extract_full_frame_embs(model, x)
            np.save(EMB_CACHE / f"{it['id']}.npy", emb)
            if (i + 1) % 20 == 0:
                log(f"  {i + 1}/{len(need)} ({time.time() - t0:.0f}s)")
        del model
        log(f"dev embeddings ready ({time.time() - t0:.0f}s)")

    # Decode ens_all3 (0.175/0.99) notes once
    det_notes = {}
    for it in ctx.items:
        probs = KE.load_ensemble_probs(["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], it["id"])
        ns = KE.decode_capped(probs, 0.175, 0.99, None, ctx.windows(it))
        if it["kind"] == "screen":
            ns = ctx.TL.notes_in_windows(ns, ctx.TL.merged_windows(it["spans"], 3.0))
        det_notes[it["id"]] = ns

    from tutortab import fingering as fg
    from tutortab import fingering_nn as fnn

    results = {}
    for mode in ("probe_argmax", "probe_hmm_w1", "probe_hmm_w2", "r4_bigru_plus_probe_w0.0", "r4_bigru_plus_probe_w0.5", "r4_bigru_plus_probe_w1.0", "r4_bigru_plus_probe_w2.0"):
        rows = []
        for it in ctx.items:
            raw = det_notes[it["id"]]
            shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
            ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")}
                         for n in raw if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
            full_emb = np.load(EMB_CACHE / f"{it['id']}.npy", mmap_mode="r")
            pr = probe_probs(probe, full_emb, ns, te)
            for n, p in zip(ns, pr):
                n["cnn"] = p
            if mode == "probe_argmax":
                pred = []
                for n, p in zip(ns, pr):
                    pos = te.positions_for(int(n["pitch"]), "standard", 0, 22)
                    if not pos or p is None:
                        continue
                    s_best = int(np.argmax(p)) + 1
                    f_best = next((f for s, f in pos if s == s_best), pos[0][1])
                    pred.append(dict(n, string=s_best, fret=f_best))
            elif mode.startswith("probe_hmm_w"):
                w = float(mode.split("w")[1])
                extra = np.zeros((len(ns), 7), np.float64)
                for j, p in enumerate(pr):
                    if p is not None:
                        for s in range(6):
                            extra[j, s + 1] = -w * float(np.log(max(p[s], 1e-6)))
                out_pos = fg.decode(ns, pool_r4.costs, extra=extra) if ns else []
                pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
            else:
                w = float(mode.split("w")[1])
                old_w = pool_r4.cfg["cnn_weight"]
                pool_r4.cfg["cnn_weight"] = w
                try:
                    out_pos = pool_r4.decode(ns) if ns else []
                finally:
                    pool_r4.cfg["cnn_weight"] = old_w
                pred = [dict(n, string=pos[0], fret=pos[1]) for n, pos in zip(ns, out_pos) if pos is not None]
            rows.append(score_fingered(ctx, it, pred, raw, mode, te))
        s = ctx.summarize(rows)[mode]
        results[mode] = s
        log(f"{mode}: standing={s['standing']:.4f} det_A={s['det_mean_A']:.4f} gs_e2e={s['guitarset_e2e']:.4f} gs_det={s['guitarset_det']:.4f}")

    dst = HERE / "results" / "kong-embed-e2e.json"
    dst.write_text(json.dumps({"protocol": "dev-only ens_all3 (0.175/0.99) with kong_string_probe.pt", "results": results}, indent=1))
    log("->", dst)


if __name__ == "__main__":
    main()
