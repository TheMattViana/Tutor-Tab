"""Lesson tabs: the notes a teacher names in a lesson, confirmed by the audio, as tab phrases.

Uses grounded events that the pitch check verified and that pin down the string (<= 2 candidate
pitches). Notes closer than PHRASE_GAP_S belong to one phrase; phrases with >= MIN_NOTES notes are
kept, in lesson order, with the moment they start (for a "watch this part" link).

These are the positions the teacher SAYS and PLAYS, not a full transcription: unspoken notes are
missing. The app labels them that way.

python -m tutortab.lesson_tabs [system]  ->  app/lesson_tabs.json
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHRASE_GAP_S = 6.0
MIN_NOTES = 4
TECH = {"hammer-on": "h", "pull-off": "p", "slide": "/", "bend": "b", "vibrato": "~"}


def main() -> None:
    system = sys.argv[1] if len(sys.argv) > 1 else "fewshot"
    man = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}
    songs = {r["song_id"]: r for r in csv.DictReader(open(ROOT / "data/songs.csv"))}
    by_vid = defaultdict(list)
    for f in sorted((ROOT / "outputs/grounding" / system).glob("*.jsonl")):
        m = man.get(f.stem, {})
        if m.get("kind") != "tutorial":
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            g = e.get("grounded") or {}
            if e.get("verified") and e.get("fret") is not None and g.get("n_pitches", 99) <= 2:
                by_vid[f.stem].append({"t": round(e["played_time"], 2), "s": g["string"], "f": g["fret_abs"],
                                       "x": TECH.get(e.get("technique") or "", "")})
    out = defaultdict(list)
    for vid, notes in by_vid.items():
        notes.sort(key=lambda n: n["t"])
        phrases, cur = [], [notes[0]]
        for a, b in zip(notes, notes[1:]):
            if b["t"] - a["t"] > PHRASE_GAP_S:
                phrases.append(cur)
                cur = []
            if not cur or (b["s"], b["f"]) != (cur[-1]["s"], cur[-1]["f"]) or b["t"] - cur[-1]["t"] > 1.0:
                cur.append(b)            # drop immediate repeats of the same note
        phrases.append(cur)
        phrases = [p for p in phrases if len(p) >= MIN_NOTES]
        if not phrases:
            continue
        m = man[vid]
        out[m["song_id"]].append({"lesson": vid, "channel": m["channel"], "title": m["title"],
                                  "phrases": [{"t0": p[0]["t"], "notes": p} for p in phrases]})
    result = {}
    for sid, lessons in out.items():
        info = songs.get(sid, {})
        lessons.sort(key=lambda l: -sum(len(p["notes"]) for p in l["phrases"]))
        result[sid] = {"title": info.get("title", sid), "artist": info.get("artist", ""), "lessons": lessons}
    (ROOT / "app/lesson_tabs.json").write_text(json.dumps(result, separators=(",", ":")))
    n_ph = sum(len(l["phrases"]) for v in result.values() for l in v["lessons"])
    print(f"{len(result)} songs, {sum(len(v['lessons']) for v in result.values())} lessons, {n_ph} phrases")


if __name__ == "__main__":
    main()
