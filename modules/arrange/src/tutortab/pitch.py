"""Turn an event + context into candidate pitches, one per plausible reading of the speech.

The grounding step checks each candidate against the audio and keeps the best-supported one.
Priors are rough starting weights; they should be re-estimated from the gold set.
"""
from itertools import product

# open-string MIDI, index 1..6 (1 = high E)
TUNINGS = {
    "standard":        {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40},
    "half_step_down":  {1: 63, 2: 58, 3: 54, 4: 49, 5: 44, 6: 39},
    "whole_step_down": {1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 38},
    "drop_d":          {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 38},
    "open_g":          {1: 62, 2: 59, 3: 55, 4: 50, 5: 43, 6: 38},
    "open_d":          {1: 62, 2: 57, 3: 54, 4: 50, 5: 45, 6: 38},
    "open_e":          {1: 64, 2: 59, 3: 56, 4: 52, 5: 47, 6: 40},
    "dadgad":          {1: 62, 2: 57, 3: 55, 4: 50, 5: 45, 6: 38},
}
UNKNOWN_TUNING = [("standard", 0.8), ("half_step_down", 0.2)]
UNKNOWN_CAPO = [(0, 0.6)] + [(c, 0.4 / 7) for c in range(1, 8)]


def _strings(event: dict) -> list[tuple[int, float, str]]:
    s = event.get("string")
    form = event.get("string_form")
    if s is None:
        if form == "bare_e":
            return [(1, 0.5, "bare E = high"), (6, 0.5, "bare E = low")]
        return [(n, 1 / 6, "string unknown") for n in range(1, 7)]
    if form == "ordinal":
        return [(s, 0.85, "ordinal standard"), (7 - s, 0.15, "ordinal reversed")]
    if form == "top_bottom":
        return [(s, 0.5, "top/bottom as said"), (7 - s, 0.5, "top/bottom flipped")]
    return [(s, 1.0, "named")]


def candidates(event: dict, context: dict) -> list[dict]:
    """[{string, fret_abs, midi, prior, why}] sorted by prior (desc). Empty if no fret."""
    fret = event.get("fret")
    if fret is None:
        return []
    tunings = [(context["tuning"], 1.0)] if context.get("tuning") else UNKNOWN_TUNING
    capos = [(context["capo"], 1.0)] if context.get("capo") is not None else UNKNOWN_CAPO
    out = []
    for (string, ps, why_s), (tun, pt), (capo, pc) in product(_strings(event), tunings, capos):
        open_midi = TUNINGS[tun][string]
        frames = [("absolute", fret, 1.0)] if capo == 0 else [
            ("capo-relative", capo + fret, 0.7),
            *([("absolute", fret, 0.3)] if fret >= capo else []),
        ]
        if fret == 0 and capo > 0:  # "open" with a capo = the capo'd string
            frames = [("capo-relative", capo, 1.0)]
        for frame, fret_abs, pf in frames:
            if fret_abs > 24:
                continue
            out.append({"string": string, "fret_abs": fret_abs, "midi": open_midi + fret_abs,
                        "prior": round(ps * pt * pc * pf, 4),
                        "why": f"{why_s}; {tun}; capo {capo} {frame}"})
    # merge identical (string, fret_abs, midi) readings
    merged: dict[tuple, dict] = {}
    for c in out:
        k = (c["string"], c["fret_abs"], c["midi"])
        if k in merged:
            merged[k]["prior"] = round(merged[k]["prior"] + c["prior"], 4)
        else:
            merged[k] = c
    return sorted(merged.values(), key=lambda c: -c["prior"])
