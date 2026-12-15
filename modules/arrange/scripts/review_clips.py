"""Cut short review clips for human yes/no spot-checks of fingering claims.

Samples real rows from data/video_pilot/key_v3.jsonl (seeded, stratified by video),
cuts t-2.0 .. t+2.5 s of video with the lesson audio muxed in, and writes
data/review/clips/<n>.mp4 plus data/review/clips.json for app/review/index.html.

    python3 scripts/review_clips.py            # 200 clips, seed 13
    python3 scripts/review_clips.py --n 200 --seed 13 --force
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "data/video_pilot/key_v3.jsonl"
TASKS = ROOT / "data/video_pilot/tasks_v3.jsonl"
PREDS = ROOT / "data/video_pilot/predictions_v3/sonnet.jsonl"
REF_DIR = ROOT / "annotations/reference"
VIDEO_DIR = ROOT / "data/video"
AUDIO_DIR = ROOT.parent / "gta-features/data/audio"
OUT_DIR = ROOT / "data/review"
FFMPEG = "/opt/homebrew/bin/ffmpeg"

PRE, POST = 2.0, 2.5
STRING_NAMES = {1: "high E", 2: "B", 3: "G", 4: "D", 5: "A", 6: "low E"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def allocate(counts: dict[str, int], n: int, min_per: int = 2) -> dict[str, int]:
    """Proportional allocation (largest remainder) with a per-video floor."""
    total = sum(counts.values())
    n = min(n, total)
    alloc = {v: min(c, min_per) for v, c in counts.items()}
    while sum(alloc.values()) < n:
        # give the next slot to the video furthest below its proportional share
        best = max(
            (v for v in counts if alloc[v] < counts[v]),
            key=lambda v: (counts[v] * n / total - alloc[v], counts[v], v),
        )
        alloc[best] += 1
    while sum(alloc.values()) > n:  # only if floors overshoot
        best = max((v for v in alloc if alloc[v] > min_per), key=lambda v: alloc[v])
        alloc[best] -= 1
    return alloc


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_vid[r["video_id"]].append(r)
    alloc = allocate({v: len(rs) for v, rs in by_vid.items()}, n)
    rng = random.Random(seed)
    picked = []
    for v in sorted(by_vid):
        rs = sorted(by_vid[v], key=lambda r: r["task_id"])
        picked += rng.sample(rs, alloc[v])
    rng.shuffle(picked)  # mix videos in review order
    return picked


def find_audio(video_id: str) -> Path | None:
    for ext in ("m4a", "webm", "opus", "mp3"):
        p = AUDIO_DIR / f"{video_id}.{ext}"
        if p.exists():
            return p
    return None


def cut(video: Path, audio: Path | None, start: float, out: Path) -> None:
    dur = PRE + POST
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video)]
    if audio is not None:
        cmd += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += [
        "-vf", "scale=-2:'min(480,ih)'", "-r", "30",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]
    cmd += ["-c:a", "aac", "-b:a", "96k", "-ac", "2"] if audio is not None else ["-an"]
    cmd += [str(out)]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--force", action="store_true", help="re-cut clips that already exist")
    args = ap.parse_args()

    real = [r for r in read_jsonl(KEY) if r["kind"] == "real"]
    tasks = {t["task_id"]: t for t in read_jsonl(TASKS)}
    preds = {p["task_id"]: p for p in read_jsonl(PREDS)}
    refs: dict[str, dict] = {}
    for f in REF_DIR.glob("*.jsonl"):
        for e in read_jsonl(f):
            refs[e["event_id"]] = e

    picked = sample_rows(real, args.n, args.seed)
    clip_dir = OUT_DIR / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    out_rows, total_bytes, silent = [], 0, set()
    for i, r in enumerate(picked, 1):
        vid = r["video_id"]
        audio = find_audio(vid)
        if audio is None:
            silent.add(vid)
        start = max(0.0, r["t"] - PRE)
        onset = r["t"] - start
        clip = clip_dir / f"{i:03d}.mp4"
        if args.force or not clip.exists():
            cut(VIDEO_DIR / f"{vid}.mp4", audio, start, clip)
        total_bytes += clip.stat().st_size

        ev = refs.get(r["event_id"], {})
        pred = preds.get(r["task_id"])
        opt = tasks.get(r["task_id"], {}).get("options", {}).get(pred["choice"]) if pred else None
        out_rows.append({
            "n": i,
            "clip": f"clips/{clip.name}",
            "task_id": r["task_id"],
            "video_id": vid,
            "event_id": r["event_id"],
            "string": r["string"],
            "fret": r["fret"],
            "string_name": STRING_NAMES[r["string"]],
            "midi": r["midi"],
            "t": round(r["t"], 3),
            "text": ev.get("text", ""),
            "utterance_start": ev.get("utterance_start"),
            "utterance_end": ev.get("utterance_end"),
            "onset_s": round(onset, 3),
            "silent": audio is None,
            "model": {
                "choice": pred["choice"] if pred else None,
                "string": opt["string"] if opt else None,
                "fret": opt["fret"] if opt else None,
            },
        })
        print(f"[{i}/{len(picked)}] {clip.name} {vid} s{r['string']} f{r['fret']}", flush=True)

    meta = {
        "seed": args.seed, "n": len(out_rows), "pre_s": PRE, "post_s": POST,
        "source": "data/video_pilot/key_v3.jsonl (kind=real)",
        "silent_videos": sorted(silent), "clips": out_rows,
    }
    (OUT_DIR / "clips.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(out_rows)} clips, {total_bytes / 1e6:.1f} MB, silent videos: {sorted(silent) or 'none'}")


if __name__ == "__main__":
    main()
