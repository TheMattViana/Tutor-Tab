"""Write app/audio_map.json: record chart id -> YouTube id of the original recording it was timed on.

The practice player uses the map to ask the local server (scripts/serve_app.py) for that recording.
Only ids go in the map, never audio.

A chart is mapped only when all of these hold:
  * the chart names its recording (`recording`, written by `python -m tutortab.charts`, which times
    the chart on data/chroma/<recording>.npz, i.e. on that file from t=0);
  * data/manifest.csv has that video as a `kind=original` row for the same song_id, status not failed;
  * data/songs.csv knows the song_id;
  * the chart's duration matches the manifest's duration_s within MAX_DURATION_GAP_S (a re-cut or
    a different version of the song would not).
Anything else is skipped and printed with the reason.

Usage: python scripts/export_audio_map.py [--check-audio ../gta-features/data/audio]
(stdlib only; --check-audio also reports charts whose recording is missing on this machine)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_DURATION_GAP_S = 3.0


def build_map(charts_dir: Path, manifest: Path, songs: Path) -> tuple[dict, list[tuple[str, str]]]:
    originals: dict[str, list[dict]] = {}
    for r in csv.DictReader(open(manifest, newline="")):
        if r["kind"] == "original":
            originals.setdefault(r["song_id"], []).append(r)
    known_songs = {r["song_id"] for r in csv.DictReader(open(songs, newline=""))}
    mapped, skipped = {}, []
    for f in sorted(charts_dir.glob("*.json")):
        if f.name == "index.json":
            continue
        chart = json.load(open(f))
        sid, rec = chart.get("song_id", f.stem), chart.get("recording")
        if not rec:
            skipped.append((sid, "chart does not name its recording"))
            continue
        if sid not in known_songs:
            skipped.append((sid, "song_id not in data/songs.csv"))
            continue
        rows = [r for r in originals.get(sid, []) if r["video_id"] == rec]
        if not rows:
            skipped.append((sid, f"recording {rec} is not a manifest original for this song"))
            continue
        row = rows[0]
        if row["status"] == "failed":
            skipped.append((sid, f"manifest row {rec} has status failed"))
            continue
        try:
            gap = abs(float(chart["duration"]) - float(row["duration_s"]))
        except (KeyError, ValueError):
            skipped.append((sid, "no duration to compare"))
            continue
        if gap > MAX_DURATION_GAP_S:
            skipped.append((sid, f"chart duration {chart['duration']} s vs manifest {row['duration_s']} s"))
            continue
        mapped[sid] = rec
    return mapped, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--charts", default=str(ROOT / "app/charts"))
    ap.add_argument("--manifest", default=str(ROOT / "data/manifest.csv"))
    ap.add_argument("--songs", default=str(ROOT / "data/songs.csv"))
    ap.add_argument("--out", default=str(ROOT / "app/audio_map.json"))
    ap.add_argument("--check-audio", default=None, help="audio dir to report missing local files")
    a = ap.parse_args(argv)
    mapped, skipped = build_map(Path(a.charts), Path(a.manifest), Path(a.songs))
    out = {
        "_about": "Record chart id -> YouTube id of the original recording the chart is timed on "
                  "(chart t=0 is file t=0). Built by scripts/export_audio_map.py. Ids only, no audio.",
        "charts": dict(sorted(mapped.items())),
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}: {len(mapped)} charts mapped, {len(skipped)} skipped")
    for sid, why in skipped:
        print(f"  skipped {sid}: {why}")
    if a.check_audio:
        missing = [s for s, v in mapped.items() if not glob.glob(str(Path(a.check_audio) / f"{glob.escape(v)}.*"))]
        for s in missing:
            print(f"  no local audio for {s} ({mapped[s]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
