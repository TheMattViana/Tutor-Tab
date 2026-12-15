#!/usr/bin/env python3
"""Build the video-grounding pilot: select events, extract frames, write tasks + key."""
import json, random, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "annotations" / "reference"
VID = ROOT / "data" / "video"
OUT = ROOT / "data" / "video_pilot"
FR = OUT / "frames"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
MAX_PER, MAX_OPEN, NFR, WIDTH = 15, 3, 4, 1568
rng = random.Random(0)


def select():
    sel = []
    for f in sorted(REF.glob("*.jsonl")):
        vid = f.stem
        if not (VID / f"{vid}.mp4").exists():
            print("skip (no video):", vid, file=sys.stderr)
            continue
        evs, seen = [], set()
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("string") is None or e.get("fret") is None:
                continue
            if (e.get("reference") or {}).get("kind") != "explicit":
                continue
            k = (e["utterance_start"], e["utterance_end"], e["string"], e["fret"])
            if k in seen:
                continue
            seen.add(k)
            evs.append(e)
        fretted = [e for e in evs if e["fret"] >= 1]
        opens = [e for e in evs if e["fret"] == 0]
        rng.shuffle(fretted)
        rng.shuffle(opens)
        pick = fretted[:MAX_PER]
        pick += opens[:min(MAX_OPEN, MAX_PER - len(pick))]
        sel += pick
    return sel


def make_options(s, f):
    opts = [("true", s, f)]
    d = rng.choice([x for x in (-1, 1) if 1 <= s + x <= 6])
    opts.append(("adj_string", s + d, f))
    fd = rng.choice([x for x in (-1, 1) if f + x >= 0])
    opts.append(("fret1", s, f + fd))
    # 2x2 grid {s, s+d} x {f, f+fd}: symmetric, so the answer cannot be inferred from the options alone
    opts.append(("both", s + d, f + fd))
    assert len({(a, b) for _, a, b in opts}) == 4, (s, f, opts)
    rng.shuffle(opts)
    return opts


def frames(e, path):
    t0, t1 = e["utterance_start"], e["utterance_end"] + 2.0
    ts = [t0 + (t1 - t0) * i / (NFR - 1) for i in range(NFR)]
    tmp = []
    for i, t in enumerate(ts):
        p = FR / f"_tmp_{path.stem}_{i}.jpg"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", f"{max(t,0):.3f}", "-i",
                        str(VID / f"{e['video_id']}.mp4"), "-frames:v", "1",
                        "-vf", f"scale={WIDTH//2}:-2", "-q:v", "2", str(p)], check=True)
        tmp.append(p)
    subprocess.run([FFMPEG, "-v", "error", "-y", *sum([["-i", str(p)] for p in tmp], []),
                    "-filter_complex", "xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0",
                    "-q:v", "3", str(path)], check=True)
    for p in tmp:
        p.unlink()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FR.mkdir(parents=True, exist_ok=True)
    sel = select()
    rng.shuffle(sel)
    tasks, keys = [], []
    for i, e in enumerate(sel, 1):
        tid = f"t{i:04d}"
        img = FR / f"{tid}.jpg"
        frames(e, img)
        opts = make_options(e["string"], e["fret"])
        L = "ABCD"
        tasks.append({"task_id": tid, "image": str(img.relative_to(ROOT)),
                      "options": {L[j]: {"string": o[1], "fret": o[2]} for j, o in enumerate(opts)}})
        keys.append({"task_id": tid, "video_id": e["video_id"], "event_id": e["event_id"],
                     "answer": L[[o[0] for o in opts].index("true")],
                     "string": e["string"], "fret": e["fret"],
                     "option_types": {L[j]: o[0] for j, o in enumerate(opts)}})
    (OUT / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (OUT / "key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in keys))
    print(len(tasks), "tasks")


if __name__ == "__main__":
    main()
