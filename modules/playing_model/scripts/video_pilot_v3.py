"""Video grounding v3: given the pitch that audio heard, can video frames say WHERE it is played?

Task = one explicit reference event whose stated pitch has an onset in the RQ2 window. Options are
every playable position of that pitch in standard tuning (2-5 positions, about 5 frets apart on
neighbouring strings), listed by string, so the option list depends only on the pitch.
Frames: two 720p frames just after the onset. Control tasks reuse a task's options with frames from
another moment of the same lesson where a clearly different position is played.

  python scripts/video_pilot_v3.py build     # tasks_v3.jsonl, key_v3.jsonl, frames_v3/
  python scripts/video_pilot_v3.py score     # predictions_v3/*.jsonl -> results/video-grounding.json
"""
import csv, json, pathlib, random, subprocess, sys, collections

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data/video_pilot"
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
MAX_FRET = 19
LETTERS = "ABCDEF"


def positions(midi):
    return [(s, midi - OPEN[s]) for s in range(1, 7) if 0 <= midi - OPEN[s] <= MAX_FRET]


def grab(video, t, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(ROOT / f"data/video/{video}.mp4"),
                    "-frames:v", "1", "-q:v", "2", str(path)], check=True)


def build():
    rng = random.Random(3)
    real = []
    for rf in sorted((ROOT / "annotations/reference").glob("*.jsonl")):
        v = rf.stem
        if not (ROOT / f"data/video/{v}.mp4").exists():
            continue
        notes = [(float(r["start_time_s"]), int(r["pitch_midi"])) for r in csv.DictReader(open(ROOT / f"data/notes/{v}.csv"))]
        used = []
        for e in map(json.loads, open(rf)):
            ctx = e.get("context") or {}
            if e.get("string") is None or e.get("fret") is None or (e.get("reference") or {}).get("kind") != "explicit":
                continue
            if ctx.get("capo") or ctx.get("tuning") not in (None, "standard"):
                continue
            midi = OPEN[e["string"]] + e["fret"]
            opts = positions(midi)
            if len(opts) < 2 or (e["string"], e["fret"]) not in opts:
                continue
            hits = sorted(t for t, m in notes if m == midi and e["utterance_start"] - 2 <= t <= e["utterance_end"] + 4)
            if not hits:
                continue
            t = hits[0]
            if any(abs(t - u) < 1.0 and p == (e["string"], e["fret"]) for u, p in used):
                continue
            used.append((t, (e["string"], e["fret"])))
            real.append({"video_id": v, "event_id": e["event_id"], "string": e["string"], "fret": e["fret"], "midi": midi, "t": t, "kind": "real"})
    by_video = collections.defaultdict(list)
    for r in real:
        by_video[r["video_id"]].append(r)
    control = []
    for r in real:
        if rng.random() < 0.3:
            pool = [o for o in by_video[r["video_id"]] if abs(o["fret"] - r["fret"]) >= 3 and abs(o["t"] - r["t"]) > 10
                    and (o["string"], o["fret"]) not in positions(r["midi"])]
            if pool:
                o = rng.choice(pool)
                control.append({**r, "t": o["t"], "kind": "control", "shown": [o["string"], o["fret"]]})
    allt = real + control
    rng.shuffle(allt)
    (P / "frames_v3").mkdir(parents=True, exist_ok=True)
    with open(P / "tasks_v3.jsonl", "w") as ft, open(P / "key_v3.jsonl", "w") as fk:
        for i, r in enumerate(allt, 1):
            tid = f"u{i:04d}"
            imgs = []
            for tag, dt in (("a", 0.15), ("b", 0.6)):
                path = P / "frames_v3" / f"{tid}_{tag}.jpg"
                if not path.exists():
                    grab(r["video_id"], r["t"] + dt, path)
                imgs.append(str(path.relative_to(ROOT)))
            opts = positions(r["midi"])
            options = {LETTERS[j]: {"string": s, "fret": f} for j, (s, f) in enumerate(opts)}
            ft.write(json.dumps({"task_id": tid, "images": imgs, "options": options}) + "\n")
            fk.write(json.dumps({"task_id": tid, **r, "n_options": len(opts), "answer": LETTERS[opts.index((r["string"], r["fret"]))],
                                 "lowest_fret": LETTERS[min(range(len(opts)), key=lambda j: opts[j][1])]}) + "\n")
    print(len(real), "real,", len(control), "control;", dict(collections.Counter(r["video_id"] for r in real)))


def score():
    key = {r["task_id"]: r for r in map(json.loads, open(P / "key_v3.jsonl"))}
    out = {}
    for pf in sorted((P / "predictions_v3").glob("*.jsonl")):
        pred = {r["task_id"]: r for r in map(json.loads, open(pf))}
        res = {}
        for kind in ("real", "control"):
            ks = [k for k in key.values() if k["kind"] == kind and k["task_id"] in pred]
            if not ks:
                continue
            n = len(ks)
            acc = sum(pred[k["task_id"]]["choice"] == k["answer"] for k in ks) / n
            row = {"n": n, "video_acc": round(acc, 3), "chance": round(sum(1 / k["n_options"] for k in ks) / n, 3),
                   "lowest_fret_rule": round(sum(k["lowest_fret"] == k["answer"] for k in ks) / n, 3)}
            hi = [k for k in ks if pred[k["task_id"]].get("confidence", 0) >= 0.6]
            if hi:
                row["conf>=0.6"] = {"n": len(hi), "acc": round(sum(pred[k["task_id"]]["choice"] == k["answer"] for k in hi) / len(hi), 3)}
            if kind == "real":
                row["by_video"] = {v: [sum(pred[k["task_id"]]["choice"] == k["answer"] for k in ks if k["video_id"] == v),
                                       sum(k["video_id"] == v for k in ks)] for v in sorted({k["video_id"] for k in ks})}
            else:
                row["picked_shown_region"] = None
            res[kind] = row
        out[pf.stem] = res
        print(pf.stem, json.dumps(res, indent=1))
    json.dump(out, open(ROOT / "results/video-grounding.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
