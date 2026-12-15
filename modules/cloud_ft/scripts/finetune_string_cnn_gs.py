"""Fine-tune the audio string CNN on GuitarSet train players (optional audio-feature step of the playing model).

    python scripts/finetune_string_cnn_gs.py features [--workers 8]   # CQT clips of every note, per file (resumable)
    python scripts/finetune_string_cnn_gs.py train                    # 5 fine-tunes (cross-fitted), resumable
    python scripts/finetune_string_cnn_gs.py probs                    # per-note probabilities -> cache

Start: gta-features/models/string_cnn.pt (trained on lesson silver labels). Labels: true strings of GuitarSet
players 00-03 only. Cross-fitting, so the sequence model never trains on in-sample CNN outputs: for each train
player p, a model fine-tuned on the other three train players gives p's probabilities; a model fine-tuned on all
four gives the probabilities of the dev (04) and test (05) players. Epoch selection on dev player 04.
Outputs (gitignored): outputs/cache/playing_model/cqt/<file>.npz, models/string_cnn_gs/<fold>.pt,
outputs/cache/playing_model/cnn_ft/<file>.json ({"true": [[6 probs] | None], "bp": [...]}).
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

GH = ROOT.parent
GS = GH / "gta-features/data/guitarset"
BASE = GH / "gta-features/models/string_cnn.pt"
DATA = ROOT / "outputs/cache/playing_model/data"
CQT = ROOT / "outputs/cache/playing_model/cqt"
PROBS = ROOT / "outputs/cache/playing_model/cnn_ft"
MOD = ROOT / "models/string_cnn_gs"
TRAIN, DEV, TEST = ["00", "01", "02", "03"], ["04"], ["05"]
HP = dict(lr=3e-4, epochs=8, batch=128, seed=0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _feat_job(f):
    import torch
    torch.set_num_threads(1)
    import train_string_model as tsm
    f = Path(f)
    out = CQT / f"{f.stem}.npz"
    if out.exists():
        return f.stem
    d = json.loads(f.read_text())
    audio = tsm.load_audio(GS / "audio_mono-mic" / f"{d['file']}_mic.wav")
    n_clip = int(tsm.CLIP_S * tsm.SR)
    arrs = {}
    for kind in ("true", "bp"):
        X = []
        for n in d[kind]:
            s0 = int((n["t"] - tsm.PRE_S) * tsm.SR)
            clip = audio[max(0, s0): max(0, s0) + n_clip]
            if len(clip) < n_clip:
                clip = np.pad(clip, (0, n_clip - len(clip)))
            X.append(tsm.features(clip.astype(np.float32)))
        arrs[kind] = np.stack(X).astype(np.float16) if X else np.zeros((0, 180, 44), np.float16)
    CQT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.rename(out)
    return f.stem


def cmd_features(a):
    files = sorted(DATA.glob("*.json"))
    todo = [str(f) for f in files if not (CQT / f"{f.stem}.npz").exists()]
    log(f"{len(todo)} files to do")
    with get_context("spawn").Pool(a.workers) as pool:
        for i, s in enumerate(pool.imap_unordered(_feat_job, todo), 1):
            if i % 20 == 0:
                log(f"{i}/{len(todo)}")
    log("features done")


def _sorted_notes(d, kind):
    return sorted(d[kind], key=lambda n: (n["t"], n["pitch"]))


def load_set(players, kind="true", labeled_only=True):
    """Clips, pitches, valid-string masks, labels (string index or -1) for files of these players.
    Note order = the order in the data cache file (the per-file arrays follow it)."""
    from tutortab.tab_eval import positions_for
    Xs, M, K, Y = [], [], [], []
    for f in sorted(DATA.glob("*.json")):
        if f.stem[:2] not in players:
            continue
        d = json.loads(f.read_text())
        X = np.load(CQT / f"{f.stem}.npz")[kind]
        for i, n in enumerate(d[kind]):
            o = positions_for(n["pitch"], "standard", 0, 22)
            if len(o) < 2:
                continue
            y = n["string"] - 1 if kind == "true" else -1
            if labeled_only and y < 0:
                continue
            Xs.append(X[i]); M.append(n["pitch"]); K.append([s in {q for q, _ in o} for s in range(1, 7)]); Y.append(y)
    return np.stack(Xs), np.array(M), np.array(K), np.array(Y)


def finetune(train_players, name):
    import torch
    import train_string_model as tsm
    out = MOD / f"{name}.pt"
    if out.exists():
        log(f"{name}: done")
        return
    MOD.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(HP["seed"])
    rng = np.random.default_rng(HP["seed"])
    X, M, K, Y = load_set(train_players)
    Xd, Md, Kd, Yd = load_set(DEV)
    ck = torch.load(BASE, map_location="cpu")
    model = tsm.make_model(ck["n_bins"])
    model.load_state_dict(ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, HP["epochs"])

    def dev_acc():
        model.eval()
        c = 0
        with torch.no_grad():
            for b in range(0, len(Yd), 512):
                lg = model(torch.tensor(Xd[b:b + 512], dtype=torch.float32), torch.tensor(Md[b:b + 512]),
                           torch.tensor(Kd[b:b + 512]))
                c += int((lg.argmax(1).numpy() == Yd[b:b + 512]).sum())
        return c / len(Yd)

    hist = [{"epoch": 0, "dev_acc": round(dev_acc(), 4)}]
    best = (hist[0]["dev_acc"], {k: v.clone() for k, v in model.state_dict().items()}, 0)
    log(f"{name}: train {len(Y)} clips, dev {len(Yd)}; dev acc before fine-tuning {hist[0]['dev_acc']}")
    for ep in range(HP["epochs"]):
        model.train()
        perm = rng.permutation(len(Y))
        tot = 0.0
        for b in range(0, len(perm), HP["batch"]):
            ix = perm[b:b + HP["batch"]]
            x = torch.tensor(X[ix], dtype=torch.float32)
            x = x * torch.empty(len(ix), 1, 1).uniform_(0.8, 1.2)   # gain jitter on the log-CQT
            lg = model(x, torch.tensor(M[ix]), torch.tensor(K[ix]))
            loss = torch.nn.functional.cross_entropy(lg, torch.tensor(Y[ix]))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(ix)
        sched.step()
        acc = dev_acc()
        hist.append({"epoch": ep + 1, "loss": round(tot / len(Y), 4), "dev_acc": round(acc, 4)})
        log(f"{name} ep {ep + 1}: {hist[-1]}")
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
    torch.save({"n_bins": ck["n_bins"], "state_dict": best[1], "history": hist, "best_epoch": best[2],
                "train_players": train_players, "base": str(BASE), "hp": HP}, out)
    log(f"{name}: best dev {best[0]:.4f} at epoch {best[2]}")


def cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    finetune(TRAIN, "all_train")
    for p in TRAIN:
        finetune([q for q in TRAIN if q != p], f"minus{p}")


def cmd_probs(a):
    import torch
    import train_string_model as tsm
    from tutortab.tab_eval import positions_for
    PROBS.mkdir(parents=True, exist_ok=True)
    models = {}
    for f in sorted(DATA.glob("*.json")):
        out = PROBS / f"{f.stem}.json"
        if out.exists():
            continue
        p = f.stem[:2]
        name = f"minus{p}" if p in TRAIN else "all_train"
        if name not in models:
            ck = torch.load(MOD / f"{name}.pt", map_location="cpu")
            m = tsm.make_model(ck["n_bins"]); m.load_state_dict(ck["state_dict"]); models[name] = m.eval()
        d = json.loads(f.read_text())
        Z = np.load(CQT / f"{f.stem}.npz")
        rec = {"model": name}
        for kind in ("true", "bp"):
            probs = []
            K = [[s in {q for q, _ in positions_for(n["pitch"], "standard", 0, 22)} for s in range(1, 7)] for n in d[kind]]
            with torch.no_grad():
                if d[kind]:
                    lg = models[name](torch.tensor(Z[kind], dtype=torch.float32),
                                      torch.tensor([n["pitch"] for n in d[kind]]), torch.tensor(K))
                    pr = torch.softmax(lg, 1).numpy()
            for i, n in enumerate(d[kind]):
                if not any(K[i]):
                    probs.append(None)
                elif sum(K[i]) == 1:
                    probs.append([1.0 if k else 0.0 for k in K[i]])
                else:
                    probs.append([round(float(x), 5) for x in pr[i]])
            rec[kind] = probs
        out.write_text(json.dumps(rec))
    log("probs done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("features"); p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("train"); p.add_argument("--threads", type=int, default=6)
    sub.add_parser("probs")
    a = ap.parse_args()
    {"features": cmd_features, "train": cmd_train, "probs": cmd_probs}[a.cmd](a)


if __name__ == "__main__":
    main()
