"""RQ3 head-to-head: audio string CNN vs. video position labeler on the SAME held-out notes.

The test set is exactly the one `scripts/train_string_model.py` scored (57.5% on 266 notes):
verified fewshot events with <=2 candidate pitches in the gold + ref lessons, label = grounded
string, clips that run off the audio file's edges dropped. For each note the video task offers one
position per playable string (the same `valid` set the CNN was masked to), with the fret counted
from the nut as the viewer sees it (fret = midi - open string under the lesson's capo/tuning
hypothesis; strings whose fret would sit below a capo are not playable and not offered).

  python scripts/rq3_video_vs_audio.py export   # results/rq3-test-notes.jsonl (+ CNN accuracy)
  python scripts/rq3_video_vs_audio.py build    # data/video_pilot/{tasks_v5,key_v5}.jsonl, frames_v5/, parts_v5/
  python scripts/rq3_video_vs_audio.py score    # predictions_v5/*.jsonl -> results/rq3-video-vs-audio.json

Options: --root (repo, default this worktree), --audio-dir (default ../gta-features/data/audio),
--model (default ../gta-features/models/string_cnn.pt), --device (default cpu).
Labelers use data/video_pilot/labeler_brief.md (same as v3); answers may also be "N" or "X".
"""
import argparse
import collections
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_string_model as tsm  # noqa: E402

ROOT = HERE.parent
P_REL = Path("data/video_pilot")
LETTERS = "ABCDEF"
PART_SIZE = 21
FRAME_OFFSETS = (("a", 0.15), ("b", 0.6))


# ---------------------------------------------------------------- export
def export(a) -> None:
    import torch

    root = Path(a.root)
    rows = tsm.rows_from_grounding(root, "fewshot", {"gold", "ref"})
    # attach event ids (same loop order and filter as rows_from_grounding)
    ids = []
    man = {r["video_id"]: r for r in tsm.csv.DictReader(open(root / "data/manifest.csv"))}
    for f in sorted((root / "outputs/grounding/fewshot").glob("*.jsonl")):
        if man.get(f.stem, {}).get("split") not in {"gold", "ref"}:
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            g = e.get("grounded") or {}
            if e.get("verified") and e.get("fret") is not None and g.get("n_pitches", 99) <= 2:
                ids.append((e["event_id"], e["played_time"], g.get("why", "")))
    assert len(ids) == len(rows) and all(abs(i[1] - r["time"]) < 1e-9 for i, r in zip(ids, rows))
    for (eid, _, why), r in zip(ids, rows):
        r["event_id"] = eid
        r["candidate_why"] = why

    X, M, Y, K, meta = tsm.build(rows, Path(a.audio_dir), False, [], 0)
    print(f"test rows {len(rows)} -> clips {len(Y)} (dropped {len(rows) - len(Y)} near file edges / invalid string)")

    ck = torch.load(a.model, map_location="cpu")
    model = tsm.make_model(ck["n_bins"])
    model.load_state_dict(ck["state_dict"])
    model.to(a.device).eval()
    T = lambda arr, dt=torch.float32: torch.tensor(arr, dtype=dt, device=a.device)  # noqa: E731
    probs = []
    with torch.no_grad():
        for i in range(0, len(Y), 256):
            lg = model(T(X[i:i + 256]), T(M[i:i + 256], torch.long), T(K[i:i + 256], torch.bool))
            probs.append(torch.softmax(lg, 1).cpu().numpy())
    pr = np.concatenate(probs)
    pred = pr.argmax(1)
    acc = float((pred == Y).mean())

    out = root / "results/rq3-test-notes.jsonl"
    with open(out, "w") as f:
        for m, p, pi in zip(meta, pr, pred):
            f.write(json.dumps({"video_id": m["video_id"], "event_id": m["event_id"], "song_id": m["song_id"],
                                "time": m["time"], "midi": int(m["midi"]), "string": int(m["string"]), "fret": int(m["fret"]),
                                "capo": int(m["capo"]), "tuning": m["tuning"], "candidate_why": m["candidate_why"],
                                "valid": [int(s) for s in m["valid"]], "cnn_pred": int(pi) + 1,
                                "cnn_probs": {str(s): round(float(p[s - 1]), 4) for s in m["valid"]}}) + "\n")
    ref = json.loads((root / "results/rq3-string.json").read_text())
    print(f"CNN accuracy {acc:.3f} on {len(Y)} notes (results/rq3-string.json: {ref['test_acc']} on {ref['test_examples']})")
    print("per lesson:", dict(collections.Counter(m["video_id"] for m in meta)))
    print("capo/tuning hypotheses:", dict(collections.Counter((m["capo"], m["tuning"]) for m in meta)))
    print(f"wrote {out.relative_to(root)}")


# ---------------------------------------------------------------- build
def options_for(note: dict) -> list[tuple[int, int]]:
    """(string, fret from the nut) for each valid string, in string order."""
    open_ = tsm.OPEN.get(note["tuning"], tsm.OPEN["standard"])
    return [(s, note["midi"] - open_[s]) for s in sorted(note["valid"])]


def lowest_fret_string(note: dict) -> int:
    """Same rule as train_string_model.baselines(): lowest fret, ties to the thicker string."""
    open_ = tsm.OPEN.get(note["tuning"], tsm.OPEN["standard"])
    return min(note["valid"], key=lambda s: (note["midi"] - open_[s], -s))


def grab(video: Path, t: float, path: Path) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                    "-frames:v", "1", "-q:v", "2", str(path)], check=True)


def build(a) -> None:
    root = Path(a.root)
    P = root / P_REL
    notes = [json.loads(l) for l in open(root / "results/rq3-test-notes.jsonl")]
    have = [n for n in notes if (root / f"data/video/{n['video_id']}.mp4").exists()]
    skipped = collections.Counter(n["video_id"] for n in notes if n not in have)
    print(f"notes {len(notes)}; with video {len(have)}; skipped (no video file) {sum(skipped.values())} {dict(skipped)}")
    inconsistent = 0
    for n in have:
        opts = options_for(n)
        if (n["string"], n["fret"]) not in opts:
            inconsistent += 1
    if inconsistent:
        sys.exit(f"{inconsistent} notes whose true (string, fret) is not among their options: check capo/tuning handling")

    rng = random.Random(5)
    order = list(have)
    rng.shuffle(order)
    (P / "frames_v5").mkdir(parents=True, exist_ok=True)
    tasks = []
    with open(P / "tasks_v5.jsonl", "w") as ft, open(P / "key_v5.jsonl", "w") as fk:
        for i, n in enumerate(order, 1):
            tid = f"x{i:04d}"
            imgs = []
            for tag, dt in FRAME_OFFSETS:
                path = P / "frames_v5" / f"{tid}_{tag}.jpg"
                if not path.exists():
                    grab(root / f"data/video/{n['video_id']}.mp4", n["time"] + dt, path)
                imgs.append(str(path.relative_to(root)))
            opts = options_for(n)
            strings = [s for s, _ in opts]
            task = {"task_id": tid, "images": imgs,
                    "options": {LETTERS[j]: {"string": s, "fret": f} for j, (s, f) in enumerate(opts)}}
            tasks.append(task)
            ft.write(json.dumps(task) + "\n")
            fk.write(json.dumps({"task_id": tid, **n, "n_options": len(opts),
                                 "answer": LETTERS[strings.index(n["string"])],
                                 "cnn_letter": LETTERS[strings.index(n["cnn_pred"])],
                                 "lowest_fret": LETTERS[strings.index(lowest_fret_string(n))],
                                 "frame_times": [round(n["time"] + dt, 3) for _, dt in FRAME_OFFSETS]}) + "\n")
    parts = P / "parts_v5"
    parts.mkdir(exist_ok=True)
    for old in parts.glob("p*.jsonl"):
        old.unlink()
    n_parts = 0
    for k in range(0, len(tasks), PART_SIZE):
        with open(parts / f"p{n_parts:02d}.jsonl", "w") as f:
            for t in tasks[k:k + PART_SIZE]:
                f.write(json.dumps(t) + "\n")
        n_parts += 1
    print(f"tasks {len(tasks)}; per lesson {dict(collections.Counter(n['video_id'] for n in have))}")
    print(f"options per task {dict(sorted(collections.Counter(len(n['valid']) for n in have).items()))}; parts {n_parts} x <= {PART_SIZE}")


# ---------------------------------------------------------------- score
def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def stat(k: int, n: int) -> dict:
    return {"k": k, "n": n, "acc": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p (binomial test on discordant pairs, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def score(a) -> None:
    root = Path(a.root)
    P = root / P_REL
    key = {r["task_id"]: r for r in map(json.loads, open(P / "key_v5.jsonl"))}
    pred = {}
    files = sorted((P / "predictions_v5").glob("*.jsonl"))
    for pf in files:
        for line in pf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["task_id"] in key:
                    pred[r["task_id"]] = r
    ks = [k for tid, k in sorted(key.items()) if tid in pred]
    if not ks:
        sys.exit("no predictions found in data/video_pilot/predictions_v5/")
    n = len(ks)
    vid_ok = {k["task_id"]: pred[k["task_id"]].get("choice") == k["answer"] for k in ks}
    cnn_ok = {k["task_id"]: k["cnn_letter"] == k["answer"] for k in ks}
    low_ok = sum(k["lowest_fret"] == k["answer"] for k in ks)
    chance = sum(1 / k["n_options"] for k in ks) / n

    both = sum(vid_ok[t] and cnn_ok[t] for t in vid_ok)
    only_v = sum(vid_ok[t] and not cnn_ok[t] for t in vid_ok)
    only_c = sum(cnn_ok[t] and not vid_ok[t] for t in vid_ok)
    neither = n - both - only_v - only_c

    def fused(k):
        p = pred[k["task_id"]]
        if p.get("choice") in LETTERS[:k["n_options"]] and float(p.get("confidence", 0)) >= 0.5:
            return p["choice"]
        return k["cnn_letter"]
    fus = sum(fused(k) == k["answer"] for k in ks)
    n_video_used = sum(pred[k["task_id"]].get("choice") in LETTERS[:k["n_options"]]
                       and float(pred[k["task_id"]].get("confidence", 0)) >= 0.5 for k in ks)

    def breakdown(field):
        g = collections.defaultdict(list)
        for k in ks:
            g[field(k)].append(k)
        return {str(v): {"video": stat(sum(vid_ok[k["task_id"]] for k in grp), len(grp)),
                         "cnn": stat(sum(cnn_ok[k["task_id"]] for k in grp), len(grp))}
                for v, grp in sorted(g.items())}

    res = {"n_tasks": len(key), "n_with_prediction": n, "prediction_files": [str(f.relative_to(root)) for f in files],
           "choices": dict(collections.Counter(pred[k["task_id"]].get("choice") for k in ks)),
           "video": stat(sum(vid_ok.values()), n), "cnn": stat(sum(cnn_ok.values()), n),
           "lowest_fret_rule": stat(low_ok, n), "chance": round(chance, 3),
           "paired": {"both_right": both, "only_video": only_v, "only_cnn": only_c, "both_wrong": neither,
                      "mcnemar_exact_p": round(mcnemar_exact(only_v, only_c), 6)},
           "by_valid_strings": breakdown(lambda k: k["n_options"]),
           "by_true_string": breakdown(lambda k: k["string"]),
           "by_video": breakdown(lambda k: k["video_id"]),
           "fusion_video_if_conf_ge_0.5": {**stat(fus, n), "n_video_used": n_video_used}}
    out = root / "results/rq3-video-vs-audio.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"notes with a video prediction: {n} of {len(key)}")
    for name in ("video", "cnn", "lowest_fret_rule"):
        s = res[name]
        print(f"  {name:17s} {s['acc']:.3f}  ({s['k']}/{s['n']}, 95% CI {s['ci95'][0]}-{s['ci95'][1]})")
    print(f"  {'chance':17s} {chance:.3f}")
    f = res["fusion_video_if_conf_ge_0.5"]
    print(f"  {'fusion':17s} {f['acc']:.3f}  ({f['k']}/{f['n']}, CI {f['ci95'][0]}-{f['ci95'][1]}; video used on {n_video_used})")
    pp = res["paired"]
    print(f"paired: both right {both} | only video {only_v} | only CNN {only_c} | both wrong {neither} | McNemar exact p = {pp['mcnemar_exact_p']}")
    for title, field in (("by number of valid strings", "by_valid_strings"), ("by true string", "by_true_string")):
        print(title + ":")
        for v, d in res[field].items():
            print(f"  {v:>3s}: video {d['video']['acc']:.3f}  cnn {d['cnn']['acc']:.3f}  (n {d['video']['n']})")
    print(f"wrote {out.relative_to(root)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "build", "score"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--audio-dir", default=str(ROOT.parent / "gta-features/data/audio"))
    ap.add_argument("--model", default=str(ROOT.parent / "gta-features/models/string_cnn.pt"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    {"export": export, "build": build, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
