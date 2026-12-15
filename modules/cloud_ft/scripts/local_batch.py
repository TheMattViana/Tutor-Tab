"""LOCAL ONLY (Antigravity / laptop). Process every manifest row with status=todo.

For each row: download audio + captions, run WhisperX + Basic Pitch, compute chroma, verify the
outputs, then set status to `features` (or `failed`, with the error in `notes`). Writes a batch
report to docs/reports/. Makes no selection decisions: it only processes rows the human approved.

Usage: python scripts/local_batch.py [--whisper-model MODEL] [--limit N]
(model default comes from scripts/local_features.sh: whisper-large-v3-turbo via MLX on Apple Silicon)
"""
import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifest.csv"


def run(cmd: list[str], env_extra: dict | None = None) -> None:
    import os
    env = {**os.environ, **(env_extra or {})}
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout).strip().splitlines()[-3:]
        raise RuntimeError(f"{' '.join(cmd[:2])} failed: {' | '.join(tail)}")


def check_outputs(vid: str) -> None:
    tj = ROOT / f"data/transcripts/whisperx/{vid}.json"
    d = json.loads(tj.read_text())
    words = [w for s in d.get("segments", []) for w in s.get("words", []) if "start" in w]
    if not words:
        raise RuntimeError("WhisperX transcript has no word timestamps")
    notes = ROOT / f"data/notes/{vid}.csv"
    if not notes.exists() or len(notes.read_text().splitlines()) < 2:
        raise RuntimeError("Basic Pitch notes CSV missing or empty")
    if not (ROOT / f"data/chroma/{vid}.npz").exists():
        raise RuntimeError("chroma .npz missing")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper-model", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(MANIFEST, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    todo = [r for r in rows if r["status"] == "todo"]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} rows with status=todo")
    log = []

    for i, r in enumerate(todo, 1):
        vid = r["video_id"]
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {vid} {r['title'][:60]}", flush=True)
        try:
            out = subprocess.run(["bash", "scripts/local_download.sh", vid], cwd=ROOT,
                                 capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError("download failed: " + " | ".join((out.stderr or out.stdout).strip().splitlines()[-3:]))
            dur = out.stdout.strip().splitlines()[-1]
            r["duration_s"] = str(round(float(dur)))
            r["status"] = "downloaded"
            run(["bash", "scripts/local_features.sh", vid], {"WHISPER_MODEL": args.whisper_model} if args.whisper_model else None)
            check_outputs(vid)
            r["status"] = "features"
            result = "ok"
        except Exception as e:  # noqa: BLE001
            r["status"] = "failed"
            r["notes"] = (r["notes"] + " | " if r["notes"] else "") + f"FAILED {dt.date.today()}: {e}"[:300]
            result = f"FAILED: {e}"
        mins = (time.time() - t0) / 60
        log.append((vid, r["kind"], r["song_id"], result, mins))
        print(f"    {result} ({mins:.1f} min)", flush=True)
        # save progress after every video so a crash loses nothing
        with open(MANIFEST, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        time.sleep(5)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    rep = ROOT / f"docs/reports/batch-{stamp}.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    ok = sum(1 for x in log if x[3] == "ok")
    lines = [f"# Features batch {stamp}", "", f"{ok}/{len(log)} ok, whisper model {args.whisper_model or 'script default'}", "",
             "| video_id | kind | song_id | result | minutes |", "|---|---|---|---|---|"]
    lines += [f"| {v} | {k} | {s} | {res} | {m:.1f} |" for v, k, s, res, m in log]
    rep.write_text("\n".join(lines) + "\n")
    print(f"\nSUMMARY: {ok}/{len(log)} ok. Report: {rep.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
