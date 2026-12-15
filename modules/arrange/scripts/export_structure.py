"""Export song structure maps for the songs that have a record-timed chart.

For each app/charts/<song_id>.json, runs tutortab.structure.structure() on the original recording's
beat-synced chroma (data/chroma/<recording>.npz), with the phrase grid starting at the chart's first
downbeat (bar_offset), and writes data/structure/<song_id>.json as a list of
{start, end, section, layer} rows (seconds on the record; layer "rhythm").

Labels are the structure model's letters (A, B, C ... = sections that sound alike). The first row
starts at 0 so the pickup belongs to it; fragments shorter than two bars are merged into the
previous row.

    PYTHONPATH=src python scripts/export_structure.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tutortab.structure import structure  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def export(chart: dict, chroma_path: str) -> list[dict]:
    z = np.load(chroma_path)
    beats = list(chart["beat_times"])
    off = int(chart.get("bar_offset") or 0)
    secs = structure(z["chroma"][:, 1 + off:])

    def t(k: int) -> float:  # time of beat k of the downbeat-aligned grid
        i = off + k
        if i < len(beats):
            return float(beats[i])
        return float(chart.get("duration") or beats[-1])

    rows = []
    for s in secs:
        if rows and s.end_beat - s.start_beat < 8:
            rows[-1]["end"] = round(t(s.end_beat), 3)
            continue
        rows.append({"start": round(t(s.start_beat), 3), "end": round(t(s.end_beat), 3),
                     "section": s.label, "layer": "rhythm"})
    if rows:
        rows[0]["start"] = 0.0
        rows[-1]["end"] = round(max(rows[-1]["end"], float(chart.get("duration") or 0)), 3)
    return rows


def main() -> None:
    out_dir = os.path.join(ROOT, "data", "structure")
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(ROOT, "app", "charts", "*.json"))):
        if f.endswith("index.json"):
            continue
        chart = json.load(open(f))
        cp = os.path.join(ROOT, "data", "chroma", f"{chart['recording']}.npz")
        if not os.path.exists(cp):
            print("no chroma:", chart["song_id"])
            continue
        rows = export(chart, cp)
        with open(os.path.join(out_dir, f"{chart['song_id']}.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
        n += 1
        print(f"{chart['song_id']}: {len(rows)} sections, {len({r['section'] for r in rows})} kinds")
    print(f"wrote {n} structure maps to data/structure/")


if __name__ == "__main__":
    main()
