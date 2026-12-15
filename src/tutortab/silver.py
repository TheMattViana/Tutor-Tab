"""Export the silver training set: audio-verified, string-specific fingering labels.

Skips the evaluation lessons (gold, ref). Keeps grounded events that (a) the pitch check verified and (b) had at most MAX_PITCHES distinct
candidate pitches (the chance control shows the check is reliable only there). Each row is one
note: when it sounds, which pitch, and the string/fret the teacher said (capo/tuning resolved).

python -m tutortab.silver [system]  ->  data/silver/<system>.jsonl + results/silver-<system>.json
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_PITCHES = 2


def main() -> None:
    system = sys.argv[1] if len(sys.argv) > 1 else "fewshot"
    man = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}
    rows, by_split, by_cat, strings = [], Counter(), Counter(), Counter()
    for f in sorted((ROOT / "outputs/grounding" / system).glob("*.jsonl")):
        m = man.get(f.stem, {})
        if m.get("split") in ("gold", "ref"):   # evaluation lessons never go into training
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            g = e.get("grounded") or {}
            if not e.get("verified") or e.get("fret") is None or g.get("n_pitches", 99) > MAX_PITCHES:
                continue
            rows.append({"video_id": e["video_id"], "song_id": m.get("song_id", ""), "kind": m.get("kind", ""),
                         "time": e["played_time"], "midi": g["midi"], "string": g["string"], "fret": g["fret_abs"],
                         "said": e["text"], "finger": e.get("finger"), "technique": e.get("technique"),
                         "hypothesis": g.get("hypothesis"), "source": e["source"]})
            by_split[m.get("split") or m.get("kind", "?")] += 1
            by_cat[m.get("category", "?")] += 1
            strings[g["string"]] += 1
    out = ROOT / "data/silver" / f"{system}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"system": system, "labels": len(rows), "videos": len({r["video_id"] for r in rows}),
               "songs": len({r["song_id"] for r in rows}), "by_split": dict(by_split), "by_category": dict(by_cat),
               "by_string": {str(k): v for k, v in sorted(strings.items())}, "max_candidate_pitches": MAX_PITCHES}
    (ROOT / "results" / f"silver-{system}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
