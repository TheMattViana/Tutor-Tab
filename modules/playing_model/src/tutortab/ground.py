"""RQ2 grounding: place each extracted event at the moment it is played, using pitch evidence.

Teachers play a note while (or right after) naming it: for named string+fret mentions the stated
pitch starts within [start - 2 s, end + 4 s] 87% of the time, versus ~22% for a pitch 1-2
semitones off (measured on clapton-w1, rules extractions). So a candidate verifies when its pitch
has an onset in that tight window; the best candidate is the one whose onset is closest/strongest,
weighted by its prior. A local-enrichment test was tried first and rejected: teachers repeat the
same riff for minutes, so the right pitch is common in the background too.

Events with many distinct candidate pitches (e.g. a fret with no string named) verify by chance
more easily; `grounded.n_pitches` records this so silver filtering can require few candidates.

Capo/tuning: one hypothesis per lesson (capo 0-7 x standard / half-step down), chosen to explain
the most events, with a small penalty for leaving capo 0 / standard. Each event then uses only
candidates consistent with that hypothesis (or with a capo/tuning the teacher stated).

Chords: most of the chord's pitch classes must sound together within 2 s, and each enriched.
`verified` is calibrated against a chance control in `tutortab.ground_control`.

Usage: python -m tutortab.ground <system>   (reads outputs/extractions/<system>/, writes outputs/grounding/<system>/)
"""
import csv
import json
import math
import re
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# window around the utterance where the teacher may play the note (seconds)
BEFORE = 2.0    # teachers sometimes play first, then name it
AFTER = 4.0     # usually they play while / right after naming it

TAU_AFTER = 4.0
TAU_BEFORE = 1.5
MIN_VELOCITY = 20
CHORD_MIN_SHARE = 0.67


@dataclass
class Note:
    onset: float
    offset: float
    midi: int
    velocity: int


def load_notes(path: Path) -> list[Note]:
    """Basic Pitch CSV: start,end,pitch,velocity,pitch_bend... (bend columns vary in length)."""
    notes = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                notes.append(Note(float(row[0]), float(row[1]), int(float(row[2])), int(float(row[3]))))
            except (ValueError, IndexError):
                continue
    notes.sort(key=lambda n: n.onset)
    return notes


class NoteIndex:
    def __init__(self, notes: list[Note]):
        self.notes = [n for n in notes if n.velocity >= MIN_VELOCITY]
        self.onsets = [n.onset for n in self.notes]

    def window(self, t0: float, t1: float) -> list[Note]:
        return self.notes[bisect_left(self.onsets, t0): bisect_right(self.onsets, t1)]


def time_weight(onset: float, u_start: float, u_end: float) -> float:
    if onset >= u_end:
        return math.exp(-(onset - u_end) / TAU_AFTER)
    if onset >= u_start:
        return 1.0
    return math.exp(-(u_start - onset) / TAU_BEFORE)


def strength(n: Note) -> float:
    return min(n.velocity, 100) / 100 * min(n.offset - n.onset, 0.5) / 0.5


def _hyp_of(c: dict) -> tuple[int, str] | None:
    m = re.search(r"; (\w+); capo (\d+)", c.get("why", ""))
    return (int(m.group(2)), m.group(1)) if m else None


def ground_note_event(e: dict, idx: NoteIndex, hyp: tuple[int, str] | None = None) -> dict:
    u0, u1 = e["utterance_start"], e["utterance_end"]
    cands = e.get("candidates") or []
    ctx = e.get("context") or {}
    if hyp and ctx.get("capo") is None and ctx.get("tuning") is None:
        kept = [c for c in cands if _hyp_of(c) in (None, hyp)]
        cands = kept or cands
    window = idx.window(u0 - BEFORE, u1 + AFTER)
    best = None
    for c in cands:
        for n in window:
            if n.midi != c["midi"]:
                continue
            s = c["prior"] * strength(n) * time_weight(n.onset, u0, u1)
            if best is None or s > best[0]:
                best = (s, c, n)
    n_pitches = len({c["midi"] for c in cands})
    if best:
        s, c, n = best
        e["played_time"] = round(n.onset, 3)
        e["verified"] = True
        e["grounded"] = {"string": c["string"], "fret_abs": c["fret_abs"], "midi": c["midi"], "score": round(s, 4),
                         "n_pitches": n_pitches, "why": c.get("why", ""), "hypothesis": list(hyp) if hyp else None}
    else:
        e["verified"] = False if cands else None
        e["grounded"] = {"n_pitches": n_pitches} if cands else None
    return e


HYPOTHESES = [(c, t) for t in ("standard", "half_step_down") for c in range(8)]


def choose_hypothesis(events: list[dict], idx: NoteIndex) -> tuple[int, str]:
    """Lesson-level capo/tuning: the hypothesis under which the most events verify."""
    pos = [e for e in events if e.get("fret") is not None and e.get("candidates")]
    if not pos:
        return (0, "standard")
    def n_ok(h):
        return sum(bool(ground_note_event(dict(e), idx, h)["verified"]) for e in pos)
    scores = {h: n_ok(h) - (0.05 * len(pos) if h != (0, "standard") else 0) for h in HYPOTHESES}
    return max(scores, key=scores.get)


# ---- chords ----------------------------------------------------------------------------------
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_QUAL = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
         "dim": [0, 3, 6], "aug": [0, 4, 8], "sus2": [0, 2, 7], "sus4": [0, 5, 7], "add9": [0, 4, 7, 2],
         "9": [0, 4, 7, 10, 2], "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9]}


def chord_pitch_classes(name: str) -> set[int] | None:
    m = re.fullmatch(r"([A-G])([#b]?)(.*?)(?:/[A-G][#b]?)?", name.strip())
    if not m:
        return None
    root = (_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    qual = m.group(3).replace(" ", "")
    ivs = _QUAL.get(qual)
    if ivs is None:
        return None
    return {(root + i) % 12 for i in ivs}


def ground_chord_event(e: dict, idx: NoteIndex, capo: int | None) -> dict:
    pcs = chord_pitch_classes(e["chord"]["name"])
    if not pcs:
        e["verified"], e["grounded"] = None, None
        return e
    u0, u1 = e["utterance_start"], e["utterance_end"]
    window = idx.window(u0 - BEFORE, u1 + AFTER)
    shifts = [0] if not capo else [capo, 0]
  # chord names are often said capo-relative ("shape")
    best = None
    # slide a 2 s frame through the window; a chord = most of its pitch classes sounding together
    for i, n in enumerate(window):
        frame = [m for m in window[i:] if m.onset - n.onset <= 2.0]
        present = {m.midi % 12 for m in frame}
        for sh in shifts:
            want = {(p + sh) % 12 for p in pcs}
            share = len(want & present) / len(want)
            s = share * time_weight(n.onset, u0, u1)
            if share >= CHORD_MIN_SHARE and (best is None or s > best[0]):
                best = (s, n.onset, share, sh)
    if best:
        s, t, share, sh = best
        e["played_time"] = round(t, 3)
        e["verified"] = True
        e["grounded"] = {"chord_share": round(share, 2), "transpose": sh, "score": round(s, 4)}
    else:
        e["verified"], e["grounded"] = False, None
    return e


def ground_events(events: list[dict], notes: list[Note], hypothesis: tuple[int, str] | None = None) -> list[dict]:
    idx = NoteIndex(notes)
    hyp = hypothesis or choose_hypothesis(events, idx)
    out = []
    for e in events:
        e = dict(e)
        if e.get("fret") is not None:
            out.append(ground_note_event(e, idx, hyp))
        elif e.get("chord"):
            capo = (e.get("context") or {}).get("capo")
            out.append(ground_chord_event(e, idx, capo if capo is not None else hyp[0]))
        else:
            e["verified"], e["grounded"] = None, None
            out.append(e)
    return out


def main() -> None:
    system = sys.argv[1]
    src = ROOT / "outputs/extractions" / system
    dst = ROOT / "outputs/grounding" / system
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.jsonl")):
        notes_path = ROOT / "data/notes" / f"{p.stem}.csv"
        if not notes_path.exists():
            print(f"{p.stem}: no notes, skipped")
            continue
        events = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        g = ground_events(events, load_notes(notes_path))
        (dst / p.name).write_text("".join(json.dumps(e) + "\n" for e in g))
        checked = [e for e in g if e["verified"] is not None]
        print(f"{p.stem}: {sum(e['verified'] for e in checked)}/{len(checked)} verified ({len(g)} events)")


if __name__ == "__main__":
    main()
