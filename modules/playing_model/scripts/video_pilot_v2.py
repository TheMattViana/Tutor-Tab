"""Video pilot v2: full-resolution frames at the audio-grounded onset of the mention.

For each v1 task, find the first Basic Pitch onset of the reference event's top-prior pitch inside
[utterance_start - 2, utterance_end + 4] (the RQ2 window) and save two 720p frames just after it.
Tasks with no onset are skipped. Reuses v1 task ids and options (data/video_pilot/tasks.jsonl).
"""
import csv, json, pathlib, random, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data/video_pilot"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
rng = random.Random(1)

key = [json.loads(l) for l in open(P / "key.jsonl")]
tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(P / "tasks.jsonl")}
ref, notes = {}, {}
out = []
for k in key:
    v = k["video_id"]
    if v not in ref:
        ref[v] = {json.loads(l)["event_id"]: json.loads(l) for l in open(ROOT / f"annotations/reference/{v}.jsonl")}
        notes[v] = [(float(r["start_time_s"]), int(r["pitch_midi"])) for r in csv.DictReader(open(ROOT / f"data/notes/{v}.csv"))]
    e = ref[v][k["event_id"]]
    if k["fret"] == 0 or not e.get("candidates"):
        continue
    midi = e["candidates"][0]["midi"]
    hits = sorted(t for t, m in notes[v] if m == midi and e["utterance_start"] - 2 <= t <= e["utterance_end"] + 4)
    if hits:
        out.append((k, hits[0]))
rng.shuffle(out)
out = out[:N]
(P / "frames_v2").mkdir(exist_ok=True)
with open(P / "tasks_v2.jsonl", "w") as f:
    for k, t in sorted(out, key=lambda x: x[0]["task_id"]):
        imgs = []
        for tag, dt in (("a", 0.15), ("b", 0.6)):
            path = P / "frames_v2" / f"{k['task_id']}_{tag}.jpg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t + dt:.2f}", "-i", str(ROOT / f"data/video/{k['video_id']}.mp4"),
                            "-frames:v", "1", "-q:v", "2", str(path)], check=True)
            imgs.append(str(path.relative_to(ROOT)))
        f.write(json.dumps({"task_id": k["task_id"], "images": imgs, "options": tasks[k["task_id"]]["options"]}) + "\n")
print(len(out), "v2 tasks")
