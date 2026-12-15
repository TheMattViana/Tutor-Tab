"""Video grounding v7: tasks from silver few-shot rows (standard-tuning hypothesis) of 10 new lessons.

  python scripts/video_pilot_v7.py build   # tasks_v7.jsonl, key_v7.jsonl, frames_v7/
"""
import collections, json, pathlib, random, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from video_pilot_v3 import positions, grab, LETTERS, ROOT, P

IDS = ["lZ-IrqzCEw4", "3LwnO7LvOcY", "B-77UWlEnVk", "UcGDD2ozuxU", "ehmaUxA6GTY",
       "xA-1b3RVchY", "NfNivadHJvs", "MGRJ8PfMPw4", "urQvvgkPYuc", "ugDae9vbOZI"]
MAX_PER = 40


def build():
    rng = random.Random(7)
    rows = collections.defaultdict(list)
    for r in map(json.loads, open(ROOT / "data/silver/fewshot.jsonl")):
        if r["video_id"] in IDS and r.get("hypothesis") == [0, "standard"]:
            rows[r["video_id"]].append(r)
    picked, skipped = [], []
    for v in IDS:
        if not (ROOT / f"data/video/{v}.mp4").exists():
            skipped.append(v)
            continue
        kept = []
        for r in sorted(rows[v], key=lambda r: r["time"]):
            opts = positions(r["midi"])
            if len(opts) < 2 or (r["string"], r["fret"]) not in opts:
                continue
            if any(abs(r["time"] - k["time"]) < 1.0 for k in kept):
                continue
            kept.append(r)
        if len(kept) > MAX_PER:
            kept = rng.sample(kept, MAX_PER)
        picked += kept
    rng.shuffle(picked)
    (P / "frames_v7").mkdir(parents=True, exist_ok=True)
    with open(P / "tasks_v7.jsonl", "w") as ft, open(P / "key_v7.jsonl", "w") as fk:
        for i, r in enumerate(picked, 1):
            tid = f"s{i:04d}"
            imgs = []
            for tag, dt in (("a", 0.15), ("b", 0.6)):
                path = P / "frames_v7" / f"{tid}_{tag}.jpg"
                if not path.exists():
                    grab(r["video_id"], r["time"] + dt, path)
                imgs.append(str(path.relative_to(ROOT)))
            opts = positions(r["midi"])
            ft.write(json.dumps({"task_id": tid, "images": imgs,
                                 "options": {LETTERS[j]: {"string": s, "fret": f} for j, (s, f) in enumerate(opts)}}) + "\n")
            fk.write(json.dumps({"task_id": tid, "video_id": r["video_id"], "time": r["time"], "midi": r["midi"],
                                 "string": r["string"], "fret": r["fret"], "n_options": len(opts),
                                 "answer": LETTERS[opts.index((r["string"], r["fret"]))],
                                 "lowest_fret": LETTERS[min(range(len(opts)), key=lambda j: opts[j][1])]}) + "\n")
    print(len(picked), "tasks;", dict(collections.Counter(r["video_id"] for r in picked)), "skipped (no video):", skipped)


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
