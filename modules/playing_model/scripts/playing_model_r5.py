"""Playing model round 5 (dev only): 3-fold OOF Kong-embedding string probe + BiGRU + HMM -> models/playing_model_r5/.

Reuses the cached 1024-d Kong embeddings already extracted in:
  - outputs/cache/kong_embed_gs/<gs_id>.npz   (GuitarSet 00-04)
  - outputs/cache/kong_embed_lessons/<vid>.npz (r4 train 735 + dev 53 lessons)

Pipeline:
  1. Train 3 song-grouped OOF folds (0, 1, 2) + full (`all`) of `Probe` (1024-d + pitch_emb -> 6 strings)
  2. Write OOF probabilities for train lessons & GuitarSet, and `all` probabilities for dev lessons & GuitarSet-04
     to outputs/cache/pm_r5/probs/kong_probe/
  3. Train 3 BiGRU seeds (`r5_ab/d5`) on the r4_ab train set with `kong_probe` probabilities as the `cnn` feature
  4. Tune `(lambda, cnn_weight, w_trans)` on dev (same selection rule as r4: macro over AB dev lessons, GS04 floor)
  5. Export winning `r5_ab/d5` to `models/playing_model_r5/` (including `kong_string_probe.pt` and `hmm.json`).
"""
from __future__ import annotations

import json
import shutil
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

import kong_embed_lessons as KL  # noqa: E402
import kong_embed_probe as KP  # noqa: E402
import playing_model_r4 as P4  # noqa: E402
import train_playing_model as T  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402

SNAP5 = ROOT / "outputs/cache/pm_r5"
PR5 = SNAP5 / "probs/kong_probe"
CK5 = SNAP5 / "probe"
OUT5 = ROOT / "results/playing-model-r5.json"

P4.P3.NOTE_KEYS = ("t", "pitch", "dur", "cnn", "cnn21", "cnn3", "cnn4", "kong_probe")
T.VARIANTS["d5"] = dict(cnn=True, noise=None, bp=False, key="kong_probe")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fold_gs(fid: str) -> int:
    # 3 deterministic folds over GuitarSet 00-03 by player/take hash
    import hashlib
    return int(hashlib.md5(fid.encode()).hexdigest()[:8], 16) % 3


def train_probe_fold(fold_name: str, tr_paths: list[Path], dev_les: list[Path], dev_gs: list[Path], seed: int = 0) -> Path:
    out = CK5 / f"probe-{fold_name}.pt"
    if out.exists():
        log(f"probe-{fold_name} exists, skipping")
        return out
    CK5.mkdir(parents=True, exist_ok=True)
    Xtr, Mtr, Ktr, Ytr = KL.load_npz_list(tr_paths, max_per_file=400, rng=np.random.default_rng(seed))
    torch.manual_seed(seed)
    prng = np.random.default_rng(seed)
    net = KP.Probe(Xtr.shape[1])
    counts = np.bincount(Ytr, minlength=6) + 1
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (6 * counts), dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    best_sc, best_st = -1.0, None
    t0 = time.time()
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
        l_mac, _, _ = KL.eval_per_file(net, dev_les)
        _, g_pool, _ = KL.eval_per_file(net, dev_gs)
        sc = 0.5 * (l_mac + g_pool)
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    torch.save({"state_dict": best_st, "d_in": int(Xtr.shape[1]), "fold": fold_name, "best_score": round(best_sc, 4)}, out)
    log(f"probe-{fold_name}: best_score={best_sc:.4f} ({len(Ytr)} notes, {time.time() - t0:.0f}s)")
    return out


def infer_probe_probs(models: dict, fid: str, npz_path: Path, fold: str, true_notes: list[dict]):
    out = PR5 / f"{fid}.json"
    if out.exists():
        return
    pr = [None] * len(true_notes)
    if npz_path.exists():
        z = np.load(npz_path)
        X = torch.from_numpy(z["X"].astype(np.float32))
        M = torch.from_numpy(z["midi"])
        K = torch.from_numpy(z["mask"])
        with torch.no_grad():
            probs = torch.softmax(models[fold](X, M, K), dim=1).numpy()
        for j in range(min(len(true_notes), len(probs))):
            if K[j].any():
                pr[j] = [round(float(x), 5) for x in probs[j]]
    for j, n in enumerate(true_notes):
        if pr[j] is None:
            o = te.positions_for(n["pitch"], "standard", 0, 22)
            if len(o) == 1:
                pr[j] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
            elif o:
                u = round(1.0 / len(o), 5)
                pr[j] = [u if any(s == st for st, _ in o) else 0.0 for s in range(1, 7)]
    out.write_text(json.dumps({"n": len(true_notes), "fold": fold, "probs": pr}))


def attach_probe_probs(files: list[dict], key: str = "kong_probe") -> list[dict]:
    out = []
    for d in files:
        fid = d["file"]
        pf = PR5 / f"{fid}.json"
        pr = json.loads(pf.read_text())["probs"] if pf.exists() else [None] * len(d["true"])
        ns = []
        for n, p in zip(d["true"], pr):
            m = dict(n)
            m[key] = p
            ns.append(m)
        d2 = dict(d, true=ns)
        out.append(d2)
    return out


def main():
    torch.set_num_threads(6)
    SNAP5.mkdir(parents=True, exist_ok=True)
    PR5.mkdir(parents=True, exist_ok=True)

    gs_data = T.load_data()
    gs_tr_ids = sorted(f for f in gs_data if f[:2] in ("00", "01", "02", "03"))
    gs_dv_ids = sorted(f for f in gs_data if f[:2] == "04")
    les_tr_ids = [v["video_id"] for v in P4.lesson_ids("train", "AB")]
    les_dv_ids = [v["video_id"] for v in P4.lesson_ids("dev")]

    dev_les_paths = [KL.OUT_DIR / f"{v}.npz" for v in les_dv_ids]
    dev_gs_paths = [KL.GS_DIR / f"{f}.npz" for f in gs_dv_ids]

    # 1. Train 3 OOF folds + full probe
    for f in ("0", "1", "2", "all"):
        if f == "all":
            tr_p = [KL.GS_DIR / f"{x}.npz" for x in gs_tr_ids] + [KL.OUT_DIR / f"{v}.npz" for v in les_tr_ids]
        else:
            fi = int(f)
            tr_p = ([KL.GS_DIR / f"{x}.npz" for x in gs_tr_ids if fold_gs(x) != fi] +
                    [KL.OUT_DIR / f"{v}.npz" for v in les_tr_ids if P4.fold_lesson(v) != fi])
        train_probe_fold(f, tr_p, dev_les_paths, dev_gs_paths, seed=0)

    # 2. Infer OOF probs for train, `all` probs for dev
    models = {}
    for f in ("0", "1", "2", "all"):
        ck = torch.load(CK5 / f"probe-{f}.pt", map_location="cpu", weights_only=False)
        m = KP.Probe(ck["d_in"]); m.load_state_dict(ck["state_dict"]); m.eval()
        models[f] = m

    for fid in gs_tr_ids:
        infer_probe_probs(models, fid, KL.GS_DIR / f"{fid}.npz", str(fold_gs(fid)), gs_data[fid]["true"])
    for fid in gs_dv_ids:
        infer_probe_probs(models, fid, KL.GS_DIR / f"{fid}.npz", "all", gs_data[fid]["true"])
    for vid in les_tr_ids:
        infer_probe_probs(models, vid, KL.OUT_DIR / f"{vid}.npz", str(P4.fold_lesson(vid)), P4.record(vid)["true"])
    for vid in les_dv_ids:
        infer_probe_probs(models, vid, KL.OUT_DIR / f"{vid}.npz", "all", P4.record(vid)["true"])
    log(f"OOF probe inference done ({len(gs_tr_ids) + len(gs_dv_ids) + len(les_tr_ids) + len(les_dv_ids)} files)")

    # 3. Build train/dev file lists with `kong_probe` attached & train 3 BiGRU seeds (`r5_ab/d5`)
    tr_files = attach_probe_probs(P4.gs(T.SPLIT["train"], ()) + P4.lessons4("train", "AB", ()))
    for d in tr_files:
        d["_weight"] = 1.0
    dv_gs = attach_probe_probs(P4.gs(T.SPLIT["dev"], ()))
    dv_les = attach_probe_probs(P4.lessons4("dev", "AB", ()))

    for seed in (0, 1, 2):
        r = T.train_nn("d5", seed, None, None, "r5_ab", device="cpu", quiet=False,
                       train_files=tr_files, dev_files=dv_gs + dv_les)
        log(f"train r5_ab d5 s{seed}: best {r['best']} epochs {r['epochs_run']}")

    # 4. Tune (lambda, cnn_weight, w_trans) on dev using r4_ab HMM
    P4.P3.dev_score = P4.tuning_score
    P4.GS_FLOOR = 0.8088   # r3 GS04 (0.8188) - 0.01
    hmm = T.load_costs("r4_ab")
    devs = {"guitarset": dv_gs, "lessons": dv_les}
    seeds = [0, 1, 2]
    tu = P4.P3.tune_full("r5_ab", "d5", seeds, hmm, devs, "kong_probe")
    dec = P4.P3.full_decoder("r5_ab", "d5", seeds, hmm, tu["lambda"], tu["cnn_weight"], "kong_probe", tu["w_trans"])
    row = P4.evaluate(dec, devs)
    row["cfg"] = dict(tag="r5_ab", variant="d5", seeds=seeds, hmm="r4_ab", lam=tu["lambda"],
                      cnn_w=tu["cnn_weight"], w_trans=tu["w_trans"], key="kong_probe")
    row["tuning_interior"] = tu["interior"]
    OUT5.write_text(json.dumps({"r5_ab/d5": row, "r4_ab/d4_ref": {"macro": 0.9417, "pooled": 0.9329, "guitarset_04": 0.8207}}, indent=1))
    log("r5_ab/d5 DEV:", {k: row[k] for k in ("macro", "pooled", "guitarset_04", "feasible")}, row["cfg"])

    # 5. Export to models/playing_model_r5/
    dst = ROOT / "models/playing_model_r5"
    dst.mkdir(parents=True, exist_ok=True)
    cks = []
    for s in seeds:
        n = f"d5-r5-s{s}.pt"
        shutil.copy(T.CK / "r5_ab" / f"d5-s{s}" / "best.pt", dst / n)
        cks.append(n)
    hmm.w_trans = tu["w_trans"]
    (dst / "hmm.json").write_text(json.dumps(hmm.to_json()))
    shutil.copy(CK5 / "probe-all.pt", dst / "kong_string_probe.pt")
    conf = {
        "name": "r5_ab/d5", "variant": "d", "use_cnn": True, "audio_feature": "kong_string_probe",
        "lambda": tu["lambda"], "cnn_weight": tu["cnn_weight"], "w_trans": tu["w_trans"],
        "checkpoints": cks, "hmm": "hmm.json", "kong_probe_model": "kong_string_probe.pt",
        "dev": row["macro"], "dev_pooled": row["pooled"], "dev_guitarset_04": row["guitarset_04"],
        "created": time.strftime("%Y-%m-%d"), "round": 5,
    }
    (dst / "config.json").write_text(json.dumps(conf, indent=1))
    log("EXPORTED playing_model_r5 ->", dst)


if __name__ == "__main__":
    main()
