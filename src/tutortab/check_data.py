"""Sanity-check the manifest and committed data. Run: python -m tutortab.check_data"""
import csv
import json
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["video_id", "url", "kind", "song_id", "title", "channel", "category", "split", "duration_s", "status", "notes"]
KINDS = {"tutorial", "original"}
SONG_COLUMNS = ["song_id", "artist", "title", "category", "tab_url", "tab_file", "status", "notes"]
CATEGORIES = {"open_chord", "riff_solo", "jazz_bossa"}
SPLITS = {"gold", "ref", "silver", "fewshot"}
STATUSES = {"proposed", "todo", "downloaded", "features", "prelabeled", "gold_done", "failed"}


def main() -> int:
    errors = []
    with open(ROOT / "data/manifest.csv", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            errors.append(f"manifest columns {reader.fieldnames} != {COLUMNS}")
        rows = list(reader)
    for r in rows:
        vid = r["video_id"]
        if r["kind"] not in KINDS:
            errors.append(f"{vid}: bad kind {r['kind']}")
        if r["kind"] == "original" and r["split"]:
            errors.append(f"{vid}: original recordings take no split")
        if r["category"] and r["category"] not in CATEGORIES:
            errors.append(f"{vid}: bad category {r['category']}")
        if r["split"] and r["split"] not in SPLITS:
            errors.append(f"{vid}: bad split {r['split']}")
        if r["status"] not in STATUSES:
            errors.append(f"{vid}: bad status {r['status']}")
        if r["status"] in {"features", "prelabeled", "gold_done"}:
            for p in (f"data/transcripts/whisperx/{vid}.json", f"data/notes/{vid}.csv"):
                if not (ROOT / p).exists():
                    errors.append(f"{vid}: status {r['status']} but missing {p}")

    with open(ROOT / "data/songs.csv", newline="") as f:
        sreader = csv.DictReader(f)
        if sreader.fieldnames != SONG_COLUMNS:
            errors.append(f"songs columns {sreader.fieldnames} != {SONG_COLUMNS}")
        song_ids = {r["song_id"] for r in sreader}
    for r in rows:
        if r["song_id"] and r["song_id"] not in song_ids:
            errors.append(f"{r['video_id']}: song_id {r['song_id']} not in songs.csv")

    schema = json.loads((ROOT / "schema/event.schema.json").read_text())
    for path in list((ROOT / "annotations").rglob("*.jsonl")) + list((ROOT / "outputs").rglob("*.jsonl")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                jsonschema.validate(json.loads(line), schema)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{path.relative_to(ROOT)}:{i}: {str(e).splitlines()[0]}")

    # audio is fine on disk (data/audio/ is gitignored); flag only files git could commit
    import subprocess
    res = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True)
    audio = [f for f in res.stdout.splitlines()
             if f.rsplit(".", 1)[-1].lower() in {"wav", "mp3", "m4a", "webm", "mp4", "opus", "flac", "ogg"}]
    if audio:
        errors.append(f"audio files tracked or committable (must stay gitignored): {audio[:5]}")

    print(f"{len(rows)} manifest rows checked")
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
