"""Practice progressions for songs that only have lessons (no original recording yet).

Teachers name chords in the order they teach them, and they repeat the song's progression many
times. From each lesson's chord mentions (in time order, repeats collapsed) we find the chord cycle
that covers the most of the lesson (length 2-8, seen at least twice), plus a second, different
cycle (often the chorus or bridge). Rotations are treated as the same cycle; each is rotated to
start where it first appears in the lesson.

python -m tutortab.progressions  ->  app/progressions.json
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .ground import chord_pitch_classes

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = ("fewshot", "rules")   # rules only where a lesson has no LLM extraction (no API use)


def ok_chord(name: str) -> bool:
    base = name.split("/")[0]
    return bool(chord_pitch_classes(base)) or (len(base) >= 2 and base[0] in "ABCDEFG" and base.endswith(("5", "m", "7", "9", "6", "11", "sus4", "sus2", "add9")))


def lesson_sequence(vid: str) -> list[str]:
    for system in SYSTEMS:
        p = ROOT / f"outputs/extractions/{system}/{vid}.jsonl"
        if p.exists():
            ev = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            names = [e["chord"]["name"] for e in sorted(ev, key=lambda e: e["utterance_start"]) if e.get("chord")]
            out = []
            for n in names:
                if ok_chord(n) and (not out or out[-1] != n):
                    out.append(n)
            return out
    return []


def canonical(cycle: tuple[str, ...]) -> tuple[str, ...]:
    return min(cycle[i:] + cycle[:i] for i in range(len(cycle)))


def find_cycles(seq: list[str], k: int = 2) -> list[dict]:
    found = []
    for L in range(2, 9):
        grams = Counter(tuple(seq[i:i + L]) for i in range(len(seq) - L + 1))
        for g, n in grams.items():
            # a looping progression can't begin and end the same way: if a prefix equals a suffix
            # (G A Bm7 D/F# G A Bm7, D Gm6 D), the real cycle is shorter and this one wraps around
            wraps = any(g[:q] == g[-q:] for q in range(1, L))
            if n >= 2 and len(set(g)) >= 2 and not wraps:
                # longer cycles explain a song better than a two-chord back-and-forth
                found.append((n * L ** 1.5, -L, g, n))
    found.sort(reverse=True)
    out, seen = [], set()
    for cover, _, g, n in found:
        c = canonical(g)
        # skip rotations of an accepted cycle and cycles that are just a repeat of a shorter accepted one
        if c in seen or any(len(g) % len(o["chords"]) == 0 and canonical(tuple(o["chords"]) * (len(g) // len(o["chords"]))) == c for o in out):
            continue
        # a second cycle that is just a piece of an accepted one adds nothing
        if any(" " + " ".join(g) + " " in " " + " ".join(o["chords"] * 2) + " " for o in out):
            continue
        seen.add(c)
        first = min(i for i in range(len(seq) - len(g) + 1) if canonical(tuple(seq[i:i + len(g)])) == c)
        out.append({"chords": list(seq[first:first + len(g)]), "repeats": n, "coverage": round(n * len(g) / max(len(seq), 1), 2)})
        if len(out) == k:
            break
    return out


def main() -> None:
    man = list(csv.DictReader(open(ROOT / "data/manifest.csv")))
    songs = {r["song_id"]: r for r in csv.DictReader(open(ROOT / "data/songs.csv"))}
    timed = {p.stem for p in (ROOT / "app/charts").glob("*.json") if p.stem != "index"}
    by_song = defaultdict(list)
    for r in man:
        if r["kind"] == "tutorial" and r["status"] == "features" and r["song_id"]:
            by_song[r["song_id"]].append(r)
    out = {}
    for sid, lessons in sorted(by_song.items()):
        best = None
        for r in lessons:
            seq = lesson_sequence(r["video_id"])
            if len(seq) < 6:
                continue
            cyc = find_cycles(seq)
            if cyc and (best is None or cyc[0]["coverage"] * cyc[0]["repeats"] > best[1][0]["coverage"] * best[1][0]["repeats"]):
                best = (r, cyc)
        if not best:
            continue
        r, cyc = best
        info = songs.get(sid, {})
        out[sid] = {"title": info.get("title") or r["title"], "artist": info.get("artist", ""),
                    "lesson": r["video_id"], "lesson_title": r["title"], "lesson_channel": r["channel"],
                    "has_record_chart": sid in timed, "progressions": cyc}
    (ROOT / "app/progressions.json").write_text(json.dumps(out, indent=1))
    lesson_only = [s for s, v in out.items() if not v["has_record_chart"]]
    print(f"{len(out)} songs with a lesson progression ({len(lesson_only)} without a record chart)")
    for sid in ["let-it-be-the-beatles", "wonderwall-oasis", "hey-there-delilah-plain-white-t-s", "knockin-on-heaven-s-door-bob-dylan",
                "wish-you-were-here-pink-floyd", "wonderful-tonight-eric-clapton", "horse-with-no-name-america"]:
        if sid in out:
            print(f"  {sid}: " + " | ".join(" ".join(p["chords"]) + f" (x{p['repeats']})" for p in out[sid]["progressions"]))


if __name__ == "__main__":
    main()
