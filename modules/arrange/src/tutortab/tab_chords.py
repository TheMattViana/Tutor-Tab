"""Chord labels from on-screen tab that scrolls over the actual recording (play-along tab channels).

Fixed rule, per beat [b_i, b_i+1): the tab notes whose onset falls in the beat (an arpeggio across the beat counts the
same as a strum). With >= 3 notes and their pitch-class set P, a chord c of the vocabulary (12 roots x
chord_vocab.QUALITIES) is valid when every note is a chord tone (P is a subset of c's tones), the root sounds and
at least min(3, |tones|) tones sound (2 for a power chord). The label is the valid chord with the fewest tones
(most specific explanation), ties broken by the root being the lowest note, then the vocabulary order. Lowest note
not the root -> slash bass. Anything else: unlabelled. No per-song input.

Pitch = standard-tuning open string + fret, then one global transposition per video chosen by beat-chroma template
fit in -3..+3 semitones (down-tuned recordings, capo the tab omits); the margin is recorded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import chord_data as cd
from . import chord_vocab as cv

OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
VOCAB = [(r, q) for q in cv.QUALITIES for r in range(12)]


def tab_notes(path: Path) -> list[tuple[float, int]]:
    """(time, midi pitch) of every read tab note; audio-matched time when the reader has one."""
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") != "tab_note" or r.get("fret") is None or r.get("string") not in OPEN:
            continue
        t = r.get("t_audio", r.get("t"))
        if t is None:
            continue
        out.append((float(t), OPEN[r["string"]] + int(r["fret"])))
    return sorted(out)


def chord_of(pitches: list[int]):
    """The rule above for one beat; None when unlabelled."""
    if len(pitches) < 3:
        return None
    P = {p % 12 for p in pitches}
    low = min(pitches) % 12
    best = None
    for r, q in VOCAB:
        tones = cv.pcs((r, q, None))
        need = 2 if q == "5" else min(3, len(tones))
        if r not in P or not P <= tones or len(P & tones) < need:
            continue
        key = (len(tones), r != low, cv.QUALITIES.index(q))
        if best is None or key < best[0]:
            best = (key, (r, q))
    if best is None:
        return None
    r, q = best[1]
    return (r, q, low if low != r else None)


def beat_labels(notes: list[tuple[float, int]], beats: list[float], shift: int = 0) -> list:
    edges = list(beats) + [beats[-1] + (beats[-1] - beats[-2] if len(beats) > 1 else 0.5)]
    out = []
    j = 0
    for i in range(len(beats)):
        a, b = edges[i], edges[i + 1]
        while j < len(notes) and notes[j][0] < a:
            j += 1
        k = j
        ps = []
        while k < len(notes) and notes[k][0] < b:
            ps.append(notes[k][1] + shift)
            k += 1
        out.append(chord_of(ps))
    return out


def choose_shift(notes, beats, C, duration, shifts=range(-3, 4)) -> dict:
    """Global transposition by mean beat-chroma fit of the labelled beats' templates."""
    from .weak_align import beat_chroma
    B = beat_chroma(C, beats, duration)
    scores = {}
    for s in shifts:
        labs = beat_labels(notes, beats, s)
        fits = [float(B[i] @ cd.template(c)) for i, c in enumerate(labs) if c is not None]
        scores[s] = float(np.mean(fits)) if fits else 0.0
    order = sorted(scores, key=lambda s: -scores[s])
    return {"shift": order[0], "scores": {k: round(v, 4) for k, v in scores.items()},
            "margin": round(scores[order[0]] - scores[order[1]], 4), "fit": round(scores[order[0]], 4)}


def spans_from_beats(labs: list, beats: list[float], duration: float) -> list[tuple[float, float, tuple]]:
    edges = list(beats) + [duration]
    out = []
    for i, c in enumerate(labs):
        if c is None:
            continue
        a, b = float(edges[i]), float(edges[i + 1])
        if out and out[-1][2] == c and abs(out[-1][1] - a) < 1e-6:
            out[-1] = (out[-1][0], b, c)
        else:
            out.append((a, b, c))
    return out
