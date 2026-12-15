"""Scale the frozen Kong acoustic-embedding string classifier to playing_model_r4 lessons + GuitarSet.

1. Extracts 1024-d Kong embeddings (frame_model + reg_onset_model pre-fc, 0..50ms window) for:
   - All r4 dev lessons (41-65 videos)
   - Up to --max-train r4 Grade-A+B train lessons (resumable per video, saved as float16 .npz)
   - GuitarSet 00-04 (reuses outputs/cache/kong_embed_gs/)
2. Trains a 3-seed masked MLP probe on GuitarSet 00-03 + train lessons and evaluates on:
   - r4 dev lessons (macro + pooled; compare vs cnn3 0.8377 / cnn4b 0.8746)
   - GuitarSet 04 (compare vs cnn3 0.5816 / cnn4b 0.5517)
3. Saves the best checkpoint to outputs/cache/kong_embed_lessons/kong_string_probe.pt.
"""
from __future__ import annotations

import argparse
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

import kong_embed_probe as KP  # noqa: E402
import playing_model_r4 as P4  # noqa: E402
import train_playing_model as T  # noqa: E402
from cloud_ft import kong as KM  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402

OUT_DIR = ROOT / "outputs/cache/kong_embed_lessons"
GS_DIR = ROOT / "outputs/cache/kong_embed_gs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def extract_lesson(model, vid: str, device: str = "cpu") -> Path | None:
    out = OUT_DIR / f"{vid}.npz"
    if out.exists():
        return out
    rec = P4.record(vid)
    notes = rec["true"]
    if not notes:
        return None
    ap = P4.P3.audio_of(vid)
    if ap is None:
        return None
    # Load 16 kHz mono via ffmpeg (only need up to max note time + 2s)
    import subprocess
    max_t = max(float(n["t"]) for n in notes) + 2.0
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(ap), "-t", f"{max_t:.2f}",
         "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    x = np.frombuffer(r.stdout, dtype=np.float32).copy()
    if len(x) < 1600:
        return None
    emb = KP.extract_file_embs(model, x, notes, device=device)
    midi = np.array([int(n["pitch"]) for n in notes], np.int64)
    y = np.array([int(n["string"]) - 1 for n in notes], np.int64)
    mask = np.zeros((len(notes), 6), bool)
    for j, m in enumerate(midi):
        for s, _ in te.positions_for(int(m), "standard", 0, 22):
            mask[j, s - 1] = True
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, X=emb, midi=midi, y=y, mask=mask)
    tmp.replace(out)
    return out


def load_npz_list(paths: list[Path], max_per_file: int | None = None, rng=None):
    Xs, Ms, Ks, Ys = [], [], [], []
    for p in paths:
        if not p.exists():
            continue
        z = np.load(p)
        y, K = z["y"], z["mask"]
        ok = (y >= 0) & K[np.arange(len(y)), np.clip(y, 0, 5)] if len(y) else np.zeros(0, bool)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        if max_per_file is not None and len(idx) > max_per_file:
            idx = rng.choice(idx, size=max_per_file, replace=False)
        Xs.append(z["X"][idx].astype(np.float32))
        Ms.append(z["midi"][idx])
        Ks.append(K[idx])
        Ys.append(y[idx])
    return np.concatenate(Xs), np.concatenate(Ms), np.concatenate(Ks), np.concatenate(Ys)


def eval_per_file(net, paths: list[Path]) -> tuple[float, float, int]:
    net.eval()
    per = []
    K = N = 0
    with torch.no_grad():
        for p in paths:
            if not p.exists():
                continue
            z = np.load(p)
            y, M, mask = z["y"], z["midi"], z["mask"]
            ok = (y >= 0) & mask[np.arange(len(y)), np.clip(y, 0, 5)] if len(y) else np.zeros(0, bool)
            if not ok.any():
                continue
            X = torch.from_numpy(z["X"][ok].astype(np.float32))
            lg = net(X, torch.from_numpy(M[ok]), torch.from_numpy(mask[ok]))
            pred = lg.argmax(1).numpy()
            k = int((pred == y[ok]).sum())
            n = int(ok.sum())
            per.append(k / n); K += k; N += n
    return round(float(np.mean(per)), 4), round(K / max(1, N), 4), N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_vids = [v["video_id"] for v in P4.lesson_ids("dev")]
    tr_all = [v["video_id"] for v in P4.lesson_ids("train", "AB")]
    rng = np.random.default_rng(42)
    tr_vids = sorted(rng.choice(tr_all, size=min(a.max_train, len(tr_all)), replace=False).tolist())
    log(f"dev lessons: {len(dev_vids)}, train lessons selected: {len(tr_vids)} (of {len(tr_all)})")

    ck = torch.load(KP.CKPT, map_location="cpu", weights_only=False)
    model = KM.KongNoteModel()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    model = model.to(a.device).eval()

    todo = dev_vids + tr_vids
    t0 = time.time()
    for i, vid in enumerate(todo):
        try:
            extract_lesson(model, vid, device=a.device)
        except Exception as e:
            log(f"skip {vid}: {e}")
        if (i + 1) % 20 == 0:
            log(f"extracted {i + 1}/{len(todo)} lessons ({time.time() - t0:.0f}s)")
    log(f"lesson extraction done ({time.time() - t0:.0f}s)")
    del model

    gs_data = T.load_data()
    gs_tr = [GS_DIR / f"{f}.npz" for f in sorted(gs_data) if f[:2] in ("00", "01", "02", "03")]
    gs_dv = [GS_DIR / f"{f}.npz" for f in sorted(gs_data) if f[:2] == "04"]
    les_tr = [OUT_DIR / f"{v}.npz" for v in tr_vids]
    les_dv = [OUT_DIR / f"{v}.npz" for v in dev_vids]

    Xtr, Mtr, Ktr, Ytr = load_npz_list(gs_tr + les_tr, max_per_file=400, rng=np.random.default_rng(0))
    log(f"training probe on {len(Ytr)} notes (GS 00-03 + {len(tr_vids)} lessons)")

    res = {"n_train_lessons": len(tr_vids), "n_train_notes": int(len(Ytr)), "seeds": {}}
    best_overall = -1.0
    best_state = None
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        prng = np.random.default_rng(seed)
        net = KP.Probe(Xtr.shape[1])
        counts = np.bincount(Ytr, minlength=6) + 1
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (6 * counts), dtype=torch.float32))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
        best = {"score": -1.0}
        for ep in range(20):
            net.train()
            perm = prng.permutation(len(Ytr))
            for i in range(0, len(perm), 256):
                b = perm[i: i + 256]
                opt.zero_grad()
                lg = net(torch.from_numpy(Xtr[b]), torch.from_numpy(Mtr[b]), torch.from_numpy(Ktr[b]))
                loss = loss_fn(lg, torch.from_numpy(Ytr[b]))
                loss.backward(); opt.step()
            sched.step()
            l_mac, l_pool, l_n = eval_per_file(net, les_dv)
            g_mac, g_pool, g_n = eval_per_file(net, gs_dv)
            sc = 0.5 * (l_mac + g_pool)
            if sc > best["score"]:
                best = {"score": round(sc, 4), "dev_lessons_macro": l_mac, "dev_lessons_pooled": l_pool,
                        "guitarset_04": g_pool, "epoch": ep + 1}
                if sc > best_overall:
                    best_overall = sc
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        res["seeds"][seed] = best
        log(f"seed {seed}: lessons_macro={best['dev_lessons_macro']} lessons_pooled={best['dev_lessons_pooled']} gs04={best['guitarset_04']}")

    res["mean_dev_lessons_macro"] = round(float(np.mean([v["dev_lessons_macro"] for v in res["seeds"].values()])), 4)
    res["mean_guitarset_04"] = round(float(np.mean([v["guitarset_04"] for v in res["seeds"].values()])), 4)
    res["baselines"] = {"cnn3": {"dev_lessons_macro": 0.8377, "guitarset_04": 0.5816},
                        "cnn4b": {"dev_lessons_macro": 0.8746, "guitarset_04": 0.5517}}
    torch.save({"state_dict": best_state, "d_in": int(Xtr.shape[1]), "res": res}, OUT_DIR / "kong_string_probe.pt")
    dst = ROOT / "results" / "kong-embed-lessons-probe.json"
    dst.write_text(json.dumps(res, indent=1))
    log("DONE:", res["mean_dev_lessons_macro"], "lessons /", res["mean_guitarset_04"], "GS04 ->", dst)


if __name__ == "__main__":
    main()
