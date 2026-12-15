"""LOCAL (Antigravity / M4). Train the first string-assignment model on the silver labels.

Task: given ~0.5 s of audio starting at a note and the note's pitch, predict which string
(1 = high E ... 6 = low E) it was played on. The fret follows from string + pitch + tuning/capo.
Audio alone barely separates positions; the labels here come from what teachers SAID, confirmed
by the pitch check (see tutortab.ground / tutortab.silver).

- Train: data/silver/<system>.jsonl (silver lessons only; evaluation lessons excluded).
- Test:  held-out evaluation lessons (manifest split gold + ref), same verified/<=2-pitch filter.
- Validation: 10% of training SONGS (grouped, so no song is in both).
- Baselines: lowest-fret rule (what tab software does), most-common string per pitch, chance.
- Augmentation keeps labels valid: pitch shift by k semitones = same string, fret + k; gain, noise, EQ.

Usage: python scripts/train_string_model.py [--epochs 40] [--device auto] [--root .]
Writes models/string_cnn.pt and results/rq3-string.json (+ a short markdown report).
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SR = 22050
CLIP_S = 0.5
PRE_S = 0.05
OPEN = {
    "standard": {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40},
    "half_step_down": {1: 63, 2: 58, 3: 54, 4: 49, 5: 44, 6: 39},
}
MAX_FRET = 22


def load_audio(path: Path) -> np.ndarray:
    """Decode any format with ffmpeg to mono float32 at SR."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def valid_strings(midi: int, tuning: str, capo: int) -> list[int]:
    open_ = OPEN.get(tuning, OPEN["standard"])
    return [s for s in range(1, 7) if capo <= midi - open_[s] <= MAX_FRET]


def rows_from_grounding(root: Path, system: str, splits: set[str]) -> list[dict]:
    man = {r["video_id"]: r for r in csv.DictReader(open(root / "data/manifest.csv"))}
    rows = []
    for f in sorted((root / "outputs/grounding" / system).glob("*.jsonl")):
        m = man.get(f.stem, {})
        if m.get("split") not in splits:
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            g = e.get("grounded") or {}
            if e.get("verified") and e.get("fret") is not None and g.get("n_pitches", 99) <= 2:
                rows.append({"video_id": e["video_id"], "song_id": m.get("song_id", ""), "time": e["played_time"],
                             "midi": g["midi"], "string": g["string"], "fret": g["fret_abs"],
                             "hypothesis": g.get("hypothesis")})
    return rows


def features(clip: np.ndarray) -> np.ndarray:
    import librosa
    c = np.abs(librosa.cqt(clip, sr=SR, hop_length=256, fmin=librosa.note_to_hz("E2"), n_bins=180, bins_per_octave=36))
    return np.log1p(30 * c / (c.max() + 1e-9)).astype(np.float32)


def augment_clip(clip: np.ndarray, rng: random.Random) -> np.ndarray:
    x = clip * rng.uniform(0.5, 1.5)
    x = x + rng.uniform(0, 0.004) * np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(x)).astype(np.float32)
    if rng.random() < 0.5:   # gentle tilt EQ: first-order low/high emphasis
        a = rng.uniform(-0.6, 0.6)
        x = np.append(x[:1], x[1:] + a * x[:-1]).astype(np.float32)
    return x.astype(np.float32)


def build(rows: list[dict], audio_dir: Path, train: bool, shifts: list[int], seed: int):
    import librosa
    rng = random.Random(seed)
    by_vid = defaultdict(list)
    for r in rows:
        by_vid[r["video_id"]].append(r)
    X, midi, y, masks, meta = [], [], [], [], []
    n_clip = int(CLIP_S * SR)
    for vid, rs in by_vid.items():
        files = sorted(audio_dir.glob(f"{vid}.*"))
        if not files:
            print(f"  no audio for {vid}, skipped ({len(rs)} labels)")
            continue
        audio = load_audio(files[0])
        for r in rs:
            s0 = int((r["time"] - PRE_S) * SR)
            if s0 < 0 or s0 + n_clip > len(audio):
                continue
            clip = audio[s0:s0 + n_clip]
            capo, tuning = (r["hypothesis"] or [0, "standard"])
            variants = [(clip, r["midi"], r["fret"])]
            if train:
                for k in shifts:   # same string, fret + k
                    if 0 <= r["fret"] + k <= MAX_FRET and r["fret"] + k >= capo:
                        variants.append((librosa.effects.pitch_shift(clip, sr=SR, n_steps=k), r["midi"] + k, r["fret"] + k))
            for c, m, _ in variants:
                c = augment_clip(c, rng) if train else c
                vs = valid_strings(m, tuning, capo)
                if r["string"] not in vs:
                    continue
                X.append(features(c)); midi.append(m); y.append(r["string"] - 1)
                masks.append([s in vs for s in range(1, 7)]); meta.append({**r, "midi": m, "valid": vs, "capo": capo, "tuning": tuning})
    return np.stack(X), np.array(midi), np.array(y), np.array(masks), meta


def make_model(n_bins: int):
    import torch
    import torch.nn as nn

    class StringCNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d((2, 2)))
            self.conv = nn.Sequential(block(1, 16), block(16, 32), block(32, 48), nn.Dropout(0.2))
            self.pitch = nn.Embedding(128, 16)
            self.head = nn.Sequential(nn.Linear(48 * 2 + 16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6))

        def forward(self, x, midi, mask):
            h = self.conv(x.unsqueeze(1))                       # (B, 48, F', T')
            h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
            logits = self.head(torch.cat([h, self.pitch(midi)], dim=1))
            return logits.masked_fill(~mask, -1e9)
    return StringCNN()


def baselines(train_meta, test_meta):
    prior = defaultdict(Counter)
    for m in train_meta:
        prior[m["midi"]][m["string"]] += 1
    def lowest(m):
        open_ = OPEN.get(m["tuning"], OPEN["standard"])
        return min(m["valid"], key=lambda s: (m["midi"] - open_[s], -s))
    out = {}
    out["lowest_fret"] = np.mean([lowest(m) == m["string"] for m in test_meta])
    out["pitch_prior"] = np.mean([(max(prior[m["midi"]], key=prior[m["midi"]].get) if prior[m["midi"]] else lowest(m)) == m["string"]
                                  for m in test_meta])
    out["chance"] = np.mean([1 / len(m["valid"]) for m in test_meta])
    return {k: round(float(v), 3) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--system", default="fewshot")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shifts", default="-2,-1,1,2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch

    root = Path(a.root)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = (("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
           if a.device == "auto" else a.device)
    silver = [json.loads(l) for l in (root / f"data/silver/{a.system}.jsonl").read_text().splitlines() if l.strip()]
    test_rows = rows_from_grounding(root, a.system, {"gold", "ref"})
    songs = sorted({r["song_id"] for r in silver})
    random.Random(a.seed).shuffle(songs)
    val_songs = set(songs[: max(1, len(songs) // 10)])
    tr_rows = [r for r in silver if r["song_id"] not in val_songs]
    va_rows = [r for r in silver if r["song_id"] in val_songs]
    print(f"labels: train {len(tr_rows)} | val {len(va_rows)} ({len(val_songs)} songs) | test {len(test_rows)} (held-out lessons) | device {dev}")

    t0 = time.time()
    shifts = [int(k) for k in a.shifts.split(",") if k.strip()]
    Xtr, Mtr, Ytr, Ktr, meta_tr = build(tr_rows, root / "data/audio", True, shifts, a.seed)
    Xva, Mva, Yva, Kva, meta_va = build(va_rows, root / "data/audio", False, [], a.seed)
    Xte, Mte, Yte, Kte, meta_te = build(test_rows, root / "data/audio", False, [], a.seed)
    print(f"features: train {len(Ytr)} (with augmentation) | val {len(Yva)} | test {len(Yte)} | {time.time() - t0:.0f} s")

    T = lambda arr, dt=torch.float32: torch.tensor(arr, dtype=dt, device=dev)  # noqa: E731
    model = make_model(Xtr.shape[1]).to(dev)
    counts = np.bincount(Ytr, minlength=6) + 1
    loss_fn = torch.nn.CrossEntropyLoss(weight=T(counts.sum() / (6 * counts)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def evaluate(X, M, Y, K):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Y), 256):
                preds.append(model(T(X[i:i + 256]), T(M[i:i + 256], torch.long), T(K[i:i + 256], torch.bool)).argmax(1).cpu().numpy())
        p = np.concatenate(preds) if preds else np.array([])
        return float((p == Y).mean()) if len(Y) else float("nan"), p

    best, best_state, history = -1, None, []
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(len(Ytr))
        tot = 0.0
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(T(Xtr[b]), T(Mtr[b], torch.long), T(Ktr[b], torch.bool)), T(Ytr[b], torch.long))
            loss.backward(); opt.step(); tot += float(loss) * len(b)
        sched.step()
        va, _ = evaluate(Xva, Mva, Yva, Kva)
        history.append({"epoch": ep + 1, "loss": round(tot / len(perm), 4), "val_acc": round(va, 3)})
        if va > best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:3d} loss {tot / len(perm):.3f} val {va:.3f}", flush=True)

    model.load_state_dict(best_state)
    te, p = evaluate(Xte, Mte, Yte, Kte)
    base = baselines(meta_tr, meta_te)
    by_n = defaultdict(lambda: [0, 0])
    by_string = defaultdict(lambda: [0, 0])
    for m, yi, pi in zip(meta_te, Yte, p):
        by_n[len(m["valid"])][0] += int(yi == pi); by_n[len(m["valid"])][1] += 1
        by_string[int(yi) + 1][0] += int(yi == pi); by_string[int(yi) + 1][1] += 1
    res = {"task": "string assignment from audio + pitch", "system": a.system, "device": dev,
           "train_labels": len(tr_rows), "train_examples": int(len(Ytr)), "val_examples": int(len(Yva)), "test_examples": int(len(Yte)),
           "test_lessons": len({m["video_id"] for m in meta_te}), "best_val_acc": round(best, 3),
           "test_acc": round(te, 3), "baselines": base,
           "test_acc_by_valid_strings": {str(k): round(v[0] / v[1], 3) for k, v in sorted(by_n.items())},
           "test_n_by_valid_strings": {str(k): v[1] for k, v in sorted(by_n.items())},
           "test_acc_by_true_string": {str(k): round(v[0] / v[1], 3) for k, v in sorted(by_string.items())},
           "history": history, "seconds": round(time.time() - t0)}
    (root / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "n_bins": int(Xtr.shape[1]), "config": vars(a)}, root / "models/string_cnn.pt")
    (root / "results").mkdir(exist_ok=True)
    (root / "results/rq3-string.json").write_text(json.dumps(res, indent=2))
    md = [f"# RQ3: string assignment, first model ({time.strftime('%Y-%m-%d')})", "",
          f"Test = {res['test_examples']} notes from {res['test_lessons']} held-out lessons.", "",
          "| system | accuracy |", "|---|---|",
          f"| **CNN (audio + pitch)** | **{te:.1%}** |", f"| most-common string per pitch | {base['pitch_prior']:.1%} |",
          f"| lowest-fret rule | {base['lowest_fret']:.1%} |", f"| chance (uniform over playable strings) | {base['chance']:.1%} |"]
    (root / "docs/reports").mkdir(parents=True, exist_ok=True)
    (root / "docs/reports/rq3-string-model.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
