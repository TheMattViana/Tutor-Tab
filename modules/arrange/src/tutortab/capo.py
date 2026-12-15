"""Capo from note evidence (round 5), one decision per recording; capo 0 unless a capo c > 0 clearly explains the
notes better. Evidence for capo c (standard tuning, notes as the pipeline gives them: MIDI pitch + the playing
model's string/fret, placed as if there were no capo):
  low(c)    share of notes below the lowest pitch a capo at c allows (E2 + c): impossible with that capo
  below(c)  share of fretted notes the playing model puts below fret c (it prefers low positions, so capo
            playing shows up at frets >= c)
  open(c)   share of notes on the open-string pitches of capo c (open strings ring a lot in capo playing)
score(c) = w_open open(c) - w_low low(c) - w_below below(c); the best c > 0 is kept only if it beats capo 0 by
`margin`. Parameters chosen by scripts/capo_evidence.py (dev)."""
from __future__ import annotations

import numpy as np

OPEN = (40, 45, 50, 55, 59, 64)
MAX_CAPO = 7
DEFAULT = {"w_low": 20.0, "w_below": 1.0, "w_open": 1.0, "margin": 0.1}


def capo_features(notes: list[dict], max_capo: int = MAX_CAPO) -> dict:
    p = np.array([n["pitch"] for n in notes if n.get("pitch") is not None], float)
    fr = np.array([n["fret"] for n in notes if n.get("fret") is not None and n["fret"] > 0], float)
    out = {"n": int(len(p)), "low": [], "below": [], "open": []}
    for c in range(max_capo + 1):
        out["low"].append(float((p < OPEN[0] + c).mean()) if len(p) else 0.0)
        out["below"].append(float((fr < c).mean()) if len(fr) else 0.0)
        out["open"].append(float(np.isin(p, [o + c for o in OPEN]).mean()) if len(p) else 0.0)
    return out


def scores(f: dict, prm: dict) -> list[float]:
    return [prm["w_open"] * f["open"][c] - prm["w_low"] * f["low"][c] - prm["w_below"] * f["below"][c]
            for c in range(len(f["open"]))]


def choose(f: dict | None, prm: dict | None = None) -> int:
    prm = {**DEFAULT, **(prm or {})}
    if not f or f.get("n", 0) < 20:
        return 0
    s = scores(f, prm)
    c = int(np.argmax(s[1:])) + 1
    return c if s[c] - s[0] > prm["margin"] else 0
