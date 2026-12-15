"""Chord vocabulary shared by the chord model, its baselines, the evaluation and the arrangement stage.

A chord is (root pitch class 0-11, quality, bass pitch class or None); "no chord" is root None (N).
Qualities (QUALITIES) are the model's output classes. Names on screen (GuitarZero2Hero: "G/B", "Cadd9",
"D#dim7", "Em/A", "DM7", "Bb5"), GuitarSet JAMS labels ("D#:maj", "G#:7/1") and mir_eval strings are
parsed into this form; extensions the model does not output are folded into the nearest class
(add9 -> maj, 9 -> 7, m9 -> min7, maj9 -> maj7, 7sus4 -> sus4, m7b5 -> hdim7).
"""
from __future__ import annotations

import re

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = ["maj", "min", "7", "maj7", "min7", "sus2", "sus4", "dim", "aug", "5", "dim7", "hdim7", "maj6", "min6"]
Q_INDEX = {q: i for i, q in enumerate(QUALITIES)}
INTERVALS = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
             "sus2": (0, 2, 7), "sus4": (0, 5, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7),
             "dim7": (0, 3, 6, 9), "hdim7": (0, 3, 6, 10), "maj6": (0, 4, 7, 9), "min6": (0, 3, 7, 9)}
# display suffix for a sounding/shape name
SUFFIX = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "sus2": "sus2", "sus4": "sus4", "dim": "dim",
          "aug": "aug", "5": "5", "dim7": "dim7", "hdim7": "m7b5", "maj6": "6", "min6": "m6"}
DEGREE = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
DEGREE_PC = {v: k for k, v in DEGREE.items()}
DEGREE_PC.update({"#4": 6, "#5": 8, "9": 2, "b9": 1, "#9": 3, "11": 5, "#11": 6, "13": 9, "b13": 8, "bb7": 9})

# on-screen / lead-sheet suffix -> quality (longest first when matching)
_SUFFIX_Q = {
    "": "maj", "maj": "maj", "M": "maj", "add9": "maj", "add2": "maj", "add11": "maj", "(add9)": "maj",
    "m": "min", "min": "min", "-": "min", "madd9": "min", "m(add9)": "min", "madd11": "min",
    "7": "7", "9": "7", "11": "7", "13": "7", "7b9": "7", "7#9": "7",
    "maj7": "maj7", "M7": "maj7", "Maj7": "maj7", "maj9": "maj7", "M9": "maj7", "Δ": "maj7", "Δ7": "maj7",
    "m7": "min7", "min7": "min7", "m9": "min7", "m11": "min7", "-7": "min7",
    "sus2": "sus2", "sus": "sus4", "sus4": "sus4", "7sus4": "sus4", "7sus2": "sus2", "sus2sus4": "sus4",
    "dim": "dim", "o": "dim", "°": "dim", "dim7": "dim7", "o7": "dim7", "°7": "dim7",
    "aug": "aug", "+": "aug", "5": "5", "m7b5": "hdim7", "ø": "hdim7", "ø7": "hdim7", "hdim7": "hdim7",
    "6": "maj6", "69": "maj6", "6/9": "maj6", "m6": "min6", "min6": "min6",
}
_NAME_RE = re.compile(r"^\s*([A-G])([#b]?)(.*?)(?:/([A-G])([#b]?))?\s*$")


def pc_of(letter: str, acc: str = "") -> int:
    return (NOTE_PC[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)) % 12


def parse_name(name: str):
    """'G/B' -> (7, 'maj', 11); 'Cadd9' -> (0, 'maj', None); 'N.C.'/'N' -> (None, None, None).
    Returns None when the name cannot be read."""
    if name is None:
        return None
    s = str(name).strip()
    if s.upper() in ("N", "N.C.", "NC", "N.C", "X", ""):
        return (None, None, None)
    m = _NAME_RE.match(s)
    if not m:
        return None
    root = pc_of(m.group(1), m.group(2))
    suf = m.group(3)
    q = _SUFFIX_Q.get(suf)
    if q is None:
        q = _SUFFIX_Q.get(suf.replace("(", "").replace(")", ""))
    if q is None:
        return None
    bass = pc_of(m.group(4), m.group(5)) if m.group(4) else None
    if bass == root:
        bass = None
    return (root, q, bass)


_MIREVAL_Q = {"maj": "maj", "min": "min", "7": "7", "maj7": "maj7", "min7": "min7", "sus2": "sus2", "sus4": "sus4",
              "dim": "dim", "aug": "aug", "5": "5", "1": "5", "dim7": "dim7", "hdim7": "hdim7", "maj6": "maj6",
              "min6": "min6", "9": "7", "maj9": "maj7", "min9": "min7", "11": "7", "13": "7", "min11": "min7",
              "maj13": "maj7", "min13": "min7", "minmaj7": "min", "b9": "7", "#9": "7", "#11": "7", "b13": "7", "": "maj"}


def parse_harte(label: str):
    """Harte / mir_eval label ('D#:maj', 'G#:7/1', 'A:min7/b7', 'N') -> (root, quality, bass)."""
    s = str(label).strip()
    if s in ("N", "X", ""):
        return (None, None, None)
    m = re.match(r"^([A-G])([#b]*)(?::([^/(]*))?(?:\(([^)]*)\))?(?:/(.+))?$", s)
    if not m:
        return None
    acc = m.group(2)
    root = (NOTE_PC[m.group(1)] + acc.count("#") - acc.count("b")) % 12
    qs = m.group(3)
    if qs is None:
        qs = "maj"
    q = _MIREVAL_Q.get(qs)
    if q is None:
        return None
    bass = None
    if m.group(5):
        d = m.group(5).replace("*", "")
        if d in DEGREE_PC:
            bass = (root + DEGREE_PC[d]) % 12
    if bass == root:
        bass = None
    return (root, q, bass)


def to_harte(ch) -> str:
    """(root, quality, bass) -> mir_eval string ('G:maj/3', 'N')."""
    if ch is None or ch[0] is None:
        return "N"
    r, q, b = ch
    s = f"{PC_NAMES[r]}:{q}"
    if b is not None and b != r:
        s += "/" + DEGREE[(b - r) % 12]
    return s


def display(ch, flats_ok=True) -> str:
    """(root, quality, bass) -> 'G/B', 'Am7', 'N.C.'."""
    if ch is None or ch[0] is None:
        return "N.C."
    r, q, b = ch
    s = PC_NAMES[r] + SUFFIX[q]
    if b is not None and b != r:
        s += "/" + PC_NAMES[b]
    return s


def transpose(ch, k: int):
    if ch is None or ch[0] is None:
        return ch
    r, q, b = ch
    return ((r + k) % 12, q, None if b is None else (b + k) % 12)


def pcs(ch) -> set[int]:
    if ch is None or ch[0] is None:
        return set()
    r, q, b = ch
    s = {(r + i) % 12 for i in INTERVALS[q]}
    if b is not None:
        s.add(b)
    return s


def majmin_class(q: str) -> str | None:
    """mir_eval 'majmin' reduction of a quality (None = excluded from that metric)."""
    if q in ("maj", "7", "maj7", "maj6"):
        return "maj"
    if q in ("min", "min7", "min6"):
        return "min"
    return None
