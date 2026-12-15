"""Prototype: frozen Kong acoustic embeddings (1024-d: frame_model + reg_onset_model pre-fc) for string classification.

Extracts embeddings on GuitarSet players 00-03 (train) and 04 (dev) on CPU (avoids MPS contention), trains a masked
MLP probe (1024 + pitch_emb -> 6 strings), and compares against cnn3 (0.5816) and cnn4b (0.5517) on GuitarSet 04.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(GH / "gta-cloud/src/tutortab"))

import train_playing_model as T  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from cloud_ft import kong as KM  # noqa: E402

CKPT = GH / "gta-cloud/outputs/cloud_results/mix_v1_kong_s1/results/best_weights.pt"
AUDIO_CACHE = GH / "gta-listen/outputs/cache/listening/audio"
CACHE = ROOT / "outputs/cache/kong_embed_gs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def extract_file_embs(model, x: np.ndarray, notes: list[dict], device: str = "cpu") -> np.ndarray:
    """Return (N, 1024) float16 embeddings for notes in one audio array (16 kHz mono)."""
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
    full = np.zeros((T_, 1024), np.float32)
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
            for i in range(0, len(clips), 8):
                grp = clips[i: i + 8]
                f_buf.clear(); o_buf.clear()
                _ = model(torch.from_numpy(np.stack([g[1] for g in grp])).to(device))
                emb = np.concatenate([f_buf[0], o_buf[0]], axis=-1)   # (B, cf, 1024)
                for j, (s, _) in enumerate(grp):
                    lo, hi = s, min(T_, s + step)
                    if hi > lo:
                        full[lo:hi] = emb[j][of: of + hi - lo]
    finally:
        h1.remove(); h2.remove()

    out = np.zeros((len(notes), 1024), np.float16)
    for k, note in enumerate(notes):
        c = int(round(note["t"] * KM.FPS))
        a, b = max(0, c), min(T_, c + 6)   # 0..50ms window around onset
        if b > a:
            out[k] = full[a:b].mean(axis=0).astype(np.float16)
    return out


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


def main():
    torch.set_num_threads(6)
    CACHE.mkdir(parents=True, exist_ok=True)
    data = T.load_data()
    files = sorted(f for f in data if f[:2] in ("00", "01", "02", "03", "04"))
    log(f"GuitarSet files (00-04): {len(files)}")

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = KM.KongNoteModel()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    model.eval()

    t0 = time.time()
    for i, fid in enumerate(files):
        out = CACHE / f"{fid}.npz"
        if out.exists():
            continue
        x = np.load(AUDIO_CACHE / f"gs_{fid}.npy").astype(np.float32)
        notes = data[fid]["true"]
        emb = extract_file_embs(model, x, notes)
        midi = np.array([int(n["pitch"]) for n in notes], np.int64)
        y = np.array([int(n["string"]) - 1 for n in notes], np.int64)
        mask = np.zeros((len(notes), 6), bool)
        for j, m in enumerate(midi):
            for s, _ in te.positions_for(int(m), "standard", 0, 22):
                mask[j, s - 1] = True
        np.savez_compressed(out, X=emb, midi=midi, y=y, mask=mask)
        if (i + 1) % 30 == 0:
            log(f"extracted {i + 1}/{len(files)} ({time.time() - t0:.0f}s)")
    log(f"extraction done ({time.time() - t0:.0f}s)")

    def load_split(players):
        Xs, Ms, Ks, Ys = [], [], [], []
        for fid in files:
            if fid[:2] not in players:
                continue
            z = np.load(CACHE / f"{fid}.npz")
            ok = (z["y"] >= 0) & z["mask"][np.arange(len(z["y"])), np.clip(z["y"], 0, 5)]
            Xs.append(z["X"][ok].astype(np.float32))
            Ms.append(z["midi"][ok])
            Ks.append(z["mask"][ok])
            Ys.append(z["y"][ok])
        return np.concatenate(Xs), np.concatenate(Ms), np.concatenate(Ks), np.concatenate(Ys)

    Xtr, Mtr, Ktr, Ytr = load_split(("00", "01", "02", "03"))
    Xdv, Mdv, Kdv, Ydv = load_split(("04",))
    # Multi-position subset (ambiguous notes only)
    amb_dv = Kdv.sum(axis=1) > 1
    log(f"train notes={len(Ytr)}, dev notes={len(Ydv)} (ambiguous={amb_dv.sum()})")

    res = {"train_notes": int(len(Ytr)), "dev_notes": int(len(Ydv)), "seeds": {}}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Probe(Xtr.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
        loss_fn = nn.CrossEntropyLoss()
        best_all = best_amb = 0.0
        for ep in range(20):
            net.train()
            perm = rng.permutation(len(Ytr))
            for i in range(0, len(perm), 256):
                b = perm[i: i + 256]
                opt.zero_grad()
                lg = net(torch.from_numpy(Xtr[b]), torch.from_numpy(Mtr[b]), torch.from_numpy(Ktr[b]))
                loss = loss_fn(lg, torch.from_numpy(Ytr[b]))
                loss.backward(); opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                p = net(torch.from_numpy(Xdv), torch.from_numpy(Mdv), torch.from_numpy(Kdv)).argmax(1).numpy()
            acc_all = float((p == Ydv).mean())
            acc_amb = float((p[amb_dv] == Ydv[amb_dv]).mean())
            if acc_all > best_all:
                best_all, best_amb = acc_all, acc_amb
        res["seeds"][seed] = {"gs04_all": round(best_all, 4), "gs04_amb": round(best_amb, 4)}
        log(f"seed {seed}: gs04_all={best_all:.4f} gs04_amb={best_amb:.4f}")

    res["mean_gs04_all"] = round(float(np.mean([v["gs04_all"] for v in res["seeds"].values()])), 4)
    res["mean_gs04_amb"] = round(float(np.mean([v["gs04_amb"] for v in res["seeds"].values()])), 4)
    res["baselines"] = {"cnn3_gs04": 0.5816, "cnn4b_gs04": 0.5517}
    dst = ROOT / "results" / "kong-embed-gs04-probe.json"
    dst.write_text(json.dumps(res, indent=1))
    log("DONE:", res["mean_gs04_all"], "vs cnn3 0.5816 / cnn4b 0.5517 ->", dst)


if __name__ == "__main__":
    main()
