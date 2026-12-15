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

Extra label sources (RQ3 distillation, e.g. data/video_labels/*.jsonl from scripts/dense_video_labels.py):
  --extra 'data/video_labels/*.jsonl' [--extra-select keep|all] [--extra-min-conf 0.4] [--extra-weight 0.5]
  [--no-silver] --tag NAME  -> models/string_cnn-NAME.pt, results/rq3-string-NAME.json (with per-note test
  predictions). Extra rows must come from training lessons (split silver/fewshot; test lessons abort the run);
  rows from validation songs are dropped, and with silver, rows within 0.3 s of a silver label of the same
  pitch are dropped (silver wins). Extra rows get loss weight --extra-weight; augmentation as for silver but
  with a fixed per-lesson seed. --feature-cache DIR caches built features (identical arrays on reuse).
  Without these options the script behaves exactly as before.
"""
import argparse
import csv
import glob
import hashlib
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


FEATURE_VERSION = "cqt180-v1"


def cached_build(rows, audio_dir: Path, train: bool, shifts: list[int], seed: int, cache_dir, dtype=np.float32):
    """build() with an optional on-disk cache keyed on the rows and settings (same arrays on reuse)."""
    if not cache_dir:
        out = build(rows, audio_dir, train, shifts, seed)
        return (out[0].astype(dtype, copy=False),) + out[1:]
    key = hashlib.sha1(json.dumps([FEATURE_VERSION, rows, train, shifts, seed, str(audio_dir)], sort_keys=True,
                                  default=str).encode()).hexdigest()[:20]
    f = Path(cache_dir) / f"{key}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return z["X"].astype(dtype, copy=False), z["midi"], z["y"], z["masks"], json.loads(str(z["meta"]))
    out = build(rows, audio_dir, train, shifts, seed)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, X=out[0].astype(dtype, copy=False), midi=out[1], y=out[2], masks=out[3], meta=json.dumps(out[4]))
    tmp.replace(f)
    return (out[0].astype(dtype, copy=False),) + out[1:]


def _build_extra_lesson(job):
    rows, audio_dir, shifts, cache_dir = job
    vid = rows[0]["video_id"]
    seed = int(hashlib.md5(f"extra:{vid}".encode()).hexdigest()[:8], 16)
    try:
        return cached_build(rows, Path(audio_dir), True, shifts, seed, cache_dir, np.float16)
    except ValueError:   # no usable clip in this lesson
        return None


def load_extra(root: Path, a, silver: list[dict], val_songs: set) -> tuple[list[dict], dict]:
    man = {r["video_id"]: r for r in csv.DictReader(open(root / "data/manifest.csv"))}
    files = sorted({f for g in a.extra for f in glob.glob(str(root / g) if not Path(g).is_absolute() else g)})
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tutortab.tab_io import is_video_file
    files = [f for f in files if is_video_file(f)]   # ids may start with "_"; helper files are skipped
    if a.only_ids:
        files = [f for f in files if Path(f).name.split(".")[0] in a.only_ids]
    sil_by = defaultdict(list)
    for r in silver:
        sil_by[r["video_id"]].append(r)
    rows, stats = [], Counter()
    for f in files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            m = man.get(e["video_id"], {})
            if m.get("split") in {"gold", "ref"} or m.get("split") not in {"silver", "fewshot"}:
                raise SystemExit(f"extra label from a non-training lesson {e['video_id']} (split {m.get('split')!r}) in {f}")
            stats["read"] += 1
            if e.get("string") is None or (a.extra_select == "keep" and not e.get("keep")) \
                    or float(e.get("confidence", 1.0)) < a.extra_min_conf:
                continue
            stats["selected"] += 1
            if m.get("song_id", "") in val_songs:
                stats["dropped_val_song"] += 1
                continue
            if not a.no_silver and any(s["midi"] == e["midi"] and abs(s["time"] - e["time"]) <= 0.3 for s in sil_by[e["video_id"]]):
                stats["dropped_overlap_silver"] += 1
                continue
            rows.append({"video_id": e["video_id"], "song_id": m.get("song_id", ""), "time": e["time"], "midi": e["midi"],
                         "string": e["string"], "fret": e["fret"], "hypothesis": [0, "standard"], "source": "extra"})
    stats["used"] = len(rows)
    stats["lessons"] = len({r["video_id"] for r in rows})
    stats["files"] = len(files)
    return rows, dict(stats)


def build_extra(rows, audio_dir: Path, shifts, cache_dir, workers: int):
    from multiprocessing import get_context
    by = defaultdict(list)
    for r in rows:
        by[r["video_id"]].append(r)
    jobs = [(rs, str(audio_dir), shifts, cache_dir) for _, rs in sorted(by.items())]
    with get_context("spawn").Pool(workers) as pool:
        parts = [p for p in pool.imap(_build_extra_lesson, jobs) if p is not None]
    if not parts:
        return None
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]), [m for p in parts for m in p[4]])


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
    ap.add_argument("--audio-dir", help="audio folder (default <root>/data/audio)")
    ap.add_argument("--extra", action="append", default=[], help="glob of extra label jsonl files (repeatable)")
    ap.add_argument("--extra-select", choices=["keep", "all"], default="keep")
    ap.add_argument("--extra-min-conf", type=float, default=0.0)
    ap.add_argument("--extra-weight", type=float, default=1.0, help="loss weight of extra-label examples")
    ap.add_argument("--no-silver", action="store_true", help="train on extra labels only (validation stays silver)")
    ap.add_argument("--tag", help="write models/string_cnn-TAG.pt and results/rq3-string-TAG.json instead")
    ap.add_argument("--feature-cache", help="cache built features in this folder")
    ap.add_argument("--workers", type=int, default=6, help="processes for building extra-label features")
    ap.add_argument("--only-ids", help="JSON file with a list of video ids (or {'ids': [...]}): train on silver/extra "
                                       "labels of these lessons only (e.g. the split v2.1 train side)")
    ap.add_argument("--out-dir", help="write models/ and results/ under this folder instead of --root")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = torch default)")
    a = ap.parse_args()
    if a.only_ids:
        j = json.loads(Path(a.only_ids).read_text())
        a.only_ids = set(j["ids"] if isinstance(j, dict) else j)
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)

    root = Path(a.root)
    out_root = Path(a.out_dir) if a.out_dir else root
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = (("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
           if a.device == "auto" else a.device)
    silver = [json.loads(l) for l in (root / f"data/silver/{a.system}.jsonl").read_text().splitlines() if l.strip()]
    if a.only_ids:
        n0 = len(silver)
        silver = [r for r in silver if r["video_id"] in a.only_ids]
        print(f"--only-ids: {len(silver)}/{n0} silver labels kept ({len({r['video_id'] for r in silver})} lessons)")
    test_rows = rows_from_grounding(root, a.system, {"gold", "ref"})
    songs = sorted({r["song_id"] for r in silver})
    random.Random(a.seed).shuffle(songs)
    val_songs = set(songs[: max(1, len(songs) // 10)])
    tr_rows = [r for r in silver if r["song_id"] not in val_songs]
    va_rows = [r for r in silver if r["song_id"] in val_songs]
    print(f"labels: train {len(tr_rows)} | val {len(va_rows)} ({len(val_songs)} songs) | test {len(test_rows)} (held-out lessons) | device {dev}")
    test_lessons = {r["video_id"] for r in test_rows}
    assert not test_lessons & {r["video_id"] for r in silver}, "test lesson in silver training labels"
    extra_rows, extra_stats = (load_extra(root, a, silver, val_songs) if a.extra else ([], {}))
    if a.extra:
        assert not test_lessons & {r["video_id"] for r in extra_rows}
        print(f"extra labels: {extra_stats}")

    t0 = time.time()
    audio_dir = Path(a.audio_dir) if a.audio_dir else root / "data/audio"
    shifts = [int(k) for k in a.shifts.split(",") if k.strip()]
    fc = a.feature_cache
    if a.no_silver:
        if not extra_rows:
            raise SystemExit("--no-silver needs extra labels")
        Xtr = Mtr = Ytr = Ktr = None
        meta_tr = []
    else:
        Xtr, Mtr, Ytr, Ktr, meta_tr = cached_build(tr_rows, audio_dir, True, shifts, a.seed, fc)
    Wtr = None if Ytr is None else np.ones(len(Ytr), np.float32)
    n_silver_examples = 0 if Ytr is None else int(len(Ytr))
    if extra_rows:
        ex = build_extra(extra_rows, audio_dir, shifts, fc, a.workers)
        if ex is None:
            raise SystemExit("no usable extra-label clips")
        if Ytr is None:
            Xtr, Mtr, Ytr, Ktr, meta_tr = ex
            Wtr = np.full(len(Ytr), a.extra_weight, np.float32)
        else:
            Xtr = np.concatenate([Xtr.astype(np.float16), ex[0]])
            Mtr, Ytr, Ktr = (np.concatenate([u, v]) for u, v in ((Mtr, ex[1]), (Ytr, ex[2]), (Ktr, ex[3])))
            meta_tr = meta_tr + ex[4]
            Wtr = np.concatenate([Wtr, np.full(len(ex[2]), a.extra_weight, np.float32)])
        del ex
    Xva, Mva, Yva, Kva, meta_va = cached_build(va_rows, audio_dir, False, [], a.seed, fc)
    Xte, Mte, Yte, Kte, meta_te = cached_build(test_rows, audio_dir, False, [], a.seed, fc)
    print(f"features: train {len(Ytr)} (with augmentation; silver {n_silver_examples}) | val {len(Yva)} | test {len(Yte)} | {time.time() - t0:.0f} s")

    T = lambda arr, dt=torch.float32: torch.tensor(arr, dtype=dt, device=dev)  # noqa: E731
    model = make_model(Xtr.shape[1]).to(dev)
    counts = np.bincount(Ytr, minlength=6) + 1
    loss_fn = torch.nn.CrossEntropyLoss(weight=T(counts.sum() / (6 * counts)))
    weighted = Wtr is not None and not np.all(Wtr == 1.0)
    if weighted:   # per-example weights; equals the default loss when every weight is 1
        cw = T(counts.sum() / (6 * counts))
        ce = torch.nn.CrossEntropyLoss(weight=cw, reduction="none")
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
            if weighted:
                yb, wb = T(Ytr[b], torch.long), T(Wtr[b])
                lo = ce(model(T(Xtr[b]), T(Mtr[b], torch.long), T(Ktr[b], torch.bool)), yb)
                loss = (lo * wb).sum() / (cw[yb] * wb).sum()
            else:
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
    (out_root / "models").mkdir(exist_ok=True)
    (out_root / "results").mkdir(exist_ok=True)
    if a.tag:
        src = Counter("extra" if m.get("source") == "extra" else "silver" for m in meta_tr)
        res.update({"tag": a.tag, "config": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()}, "extra_label_stats": extra_stats,
                    "train_labels_by_source": {"silver": 0 if a.no_silver else len(tr_rows), "extra": len(extra_rows)},
                    "train_examples_by_source": dict(src),
                    "test_predictions": [{"video_id": m["video_id"], "time": m["time"], "midi": int(m["midi"]),
                                          "string": int(yi) + 1, "pred": int(pi) + 1, "n_valid": len(m["valid"])}
                                         for m, yi, pi in zip(meta_te, Yte, p)]})
        torch.save({"state_dict": best_state, "n_bins": int(Xtr.shape[1]), "config": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()}}, out_root / f"models/string_cnn-{a.tag}.pt")
        (out_root / f"results/rq3-string-{a.tag}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k not in ("history", "test_predictions")}, indent=2))
        return
    torch.save({"state_dict": best_state, "n_bins": int(Xtr.shape[1]), "config": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()}}, out_root / "models/string_cnn.pt")
    (out_root / "results/rq3-string.json").write_text(json.dumps(res, indent=2))
    md = [f"# RQ3: string assignment, first model ({time.strftime('%Y-%m-%d')})", "",
          f"Test = {res['test_examples']} notes from {res['test_lessons']} held-out lessons.", "",
          "| system | accuracy |", "|---|---|",
          f"| **CNN (audio + pitch)** | **{te:.1%}** |", f"| most-common string per pitch | {base['pitch_prior']:.1%} |",
          f"| lowest-fret rule | {base['lowest_fret']:.1%} |", f"| chance (uniform over playable strings) | {base['chance']:.1%} |"]
    (out_root / "docs/reports").mkdir(parents=True, exist_ok=True)
    (out_root / "docs/reports/rq3-string-model.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
