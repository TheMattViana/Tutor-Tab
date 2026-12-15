"""End-to-end tab evaluation: a reference tab vs. a predicted tab for the same audio.

Pure functions, standard library only (no numpy), so the harness runs anywhere.

A *tab* is a dict (JSON-serialisable; files are `<id>.tab.json`):

    {"video_id": str, "source": str,
     "notes":  [{"t": onset_s, "pitch": midi, "string": 1..6 | None, "fret": int | None, "dur": s | None}],
     "chords": [{"t": s, "t_end": s, "name": "Am7"}]           # optional
     "full_spans": [[t0, t1], ...] | None,                       # where EVERY played note is labeled
     "sparse": bool,                                             # True: only some notes are labeled
     "pitch_from_detector": bool,                                # True: ref onsets/pitches came from Basic Pitch
     "meta": {...}}

String 1 = high E, standard tuning E2 A2 D3 G3 B3 E4; fret counted from the nut.

Metrics (see `evaluate`):
- note detection: one-to-one matching of same-pitch notes within a tolerance (default 50 ms,
  also 100 ms), after a per-file constant offset is estimated and applied to the reference.
  Precision only inside the reference's `full_spans`; recall over all reference notes.
- position: among pitch-matched notes, exact (string, fret), same string, fret within +-2.
- end to end: reference notes matched one-to-one by a predicted note with the same pitch,
  string and fret within the tolerance (recall = headline), and the precision counterpart.
- chords: time-weighted root and root+quality accuracy over the reference chord time.
- playability: stats of one tab on its own (`playability`).

Every proportion is reported as {"k", "n", "p", "ci95"} (Wilson interval), and every block says
what it was computed over.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict

OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
TUNINGS = {
    "standard": OPEN_MIDI,
    "half_step_down": {s: m - 1 for s, m in OPEN_MIDI.items()},
}
MAX_FRET = 24

# playability constants
SIMUL_S = 0.05      # onsets this close count as struck together (a chord / strum)
WINDOW_S = 0.15     # "sounding together or within 150 ms"
SHIFT_FRETS = 2     # a hand-position change larger than this is a shift
BIG_SHIFT_FRETS = 4 # a shift larger than this within WINDOW_S is a "hard jump"
PAUSE_S = 2.0       # gaps longer than this are not playing time


# --------------------------------------------------------------------------- basics
def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval for k successes out of n."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def prop(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "p": (round(k / n, 4) if n else None), "ci95": wilson(k, n)}


def pitch_of(string: int, fret: int, tuning: str = "standard", capo: int = 0) -> int:
    """MIDI pitch of a position. `fret` is counted from the nut; `capo` is not added (frets are absolute)."""
    return TUNINGS.get(tuning, OPEN_MIDI)[string] + fret


def positions_for(pitch: int, tuning: str = "standard", capo: int = 0, max_fret: int = MAX_FRET) -> list[tuple[int, int]]:
    """All (string, fret) that sound `pitch`, frets from the nut, at or above the capo."""
    open_ = TUNINGS.get(tuning, OPEN_MIDI)
    return [(s, pitch - open_[s]) for s in range(1, 7) if capo <= pitch - open_[s] <= max_fret]


def make_tab(notes, chords=None, *, video_id="", source="", full_spans=None, sparse=None,
             pitch_from_detector=False, meta=None) -> dict:
    ns = sorted((dict(n) for n in notes), key=lambda n: (n["t"], n["pitch"]))
    if sparse is None:
        sparse = full_spans is None
    return {"video_id": video_id, "source": source, "notes": ns, "chords": list(chords or []),
            "full_spans": [list(s) for s in full_spans] if full_spans is not None else None,
            "sparse": bool(sparse), "pitch_from_detector": bool(pitch_from_detector), "meta": dict(meta or {})}


def in_spans(t: float, spans) -> bool:
    return any(a <= t <= b for a, b in spans)


def runs_to_spans(times: list[float], max_gap: float, pad: float = 0.1) -> list[list[float]]:
    """Group sorted times into runs whose consecutive gaps are <= max_gap; return padded [t0, t1] spans."""
    ts = sorted(times)
    spans = []
    for t in ts:
        if spans and t - spans[-1][1] <= max_gap:
            spans[-1][1] = t
        else:
            spans.append([t, t])
    return [[round(a - pad, 4), round(b + pad, 4)] for a, b in spans]


# --------------------------------------------------------------------------- matching
def match_notes(ref: list[dict], pred: list[dict], tol: float, offset: float = 0.0,
                key=lambda n: n["pitch"]) -> list[tuple[int, int]]:
    """One-to-one matching of reference to predicted notes with equal `key` and |t_ref + offset - t_pred| <= tol.

    Within each key, a left-to-right sweep matches each reference note to the earliest unmatched
    predicted note inside its window; for intervals of equal width on a line this gives the maximum
    number of matched pairs. Returns (ref_index, pred_index) pairs.
    """
    by_r, by_p = defaultdict(list), defaultdict(list)
    for i, n in enumerate(ref):
        by_r[key(n)].append((n["t"] + offset, i))
    for j, n in enumerate(pred):
        by_p[key(n)].append((n["t"], j))
    pairs = []
    for k, rs in by_r.items():
        ps = sorted(by_p.get(k, []))
        if not ps:
            continue
        rs.sort()
        pt = [p[0] for p in ps]
        used = [False] * len(ps)
        start = 0
        for t, i in rs:
            while start < len(ps) and (used[start] or pt[start] < t - tol):
                start += 1
            j = start
            while j < len(ps) and pt[j] <= t + tol:
                if not used[j] and pt[j] >= t - tol:
                    used[j] = True
                    pairs.append((i, ps[j][1]))
                    break
                j += 1
    return sorted(pairs)


def estimate_offset(ref: list[dict], pred: list[dict], max_offset: float = 1.0, step: float = 0.01,
                    tol: float = 0.05) -> dict:
    """Constant offset d (seconds) such that ref t + d lines up with pred t, from same-pitch onset pairs.

    Histogram all same-pitch differences (pred - ref) within +-max_offset in `step` bins, take the
    window of width 2*tol holding the most differences (ties: smallest |d|), then refine with the
    median of the differences inside that window. Reports the matched count at 0 and at d.
    """
    by_p = defaultdict(list)
    for n in pred:
        by_p[n["pitch"]].append(n["t"])
    for v in by_p.values():
        v.sort()
    diffs = []
    for n in ref:
        ts = by_p.get(n["pitch"])
        if not ts:
            continue
        lo, hi = bisect_left(ts, n["t"] - max_offset), bisect_right(ts, n["t"] + max_offset)
        diffs.extend(ts[k] - n["t"] for k in range(lo, hi))
    if not diffs:
        return {"offset_s": 0.0, "n_diffs": 0, "matched_at_0": 0, "matched_at_offset": 0}
    diffs.sort()
    nb = int(round(max_offset / step))
    best = None
    for b in range(-nb, nb + 1):
        c = b * step
        cnt = bisect_right(diffs, c + tol) - bisect_left(diffs, c - tol)
        cand = (cnt, -abs(c), c)
        if best is None or cand > best:
            best = cand
    c = best[2]
    inside = diffs[bisect_left(diffs, c - tol): bisect_right(diffs, c + tol)]
    d = inside[len(inside) // 2] if len(inside) % 2 else 0.5 * (inside[len(inside) // 2 - 1] + inside[len(inside) // 2])
    m0 = len(match_notes(ref, pred, tol, 0.0))
    md = len(match_notes(ref, pred, tol, d))
    if md < m0:   # never worse than no offset
        d, md = 0.0, m0
    return {"offset_s": round(d, 4), "n_diffs": len(diffs), "matched_at_0": m0, "matched_at_offset": md}


# --------------------------------------------------------------------------- note-level metrics
def note_detection(ref_tab: dict, pred_tab: dict, offset: float, tols=(0.05, 0.1)) -> dict:
    """Pitch + onset matching. Recall over all reference notes; precision only inside full spans."""
    ref, pred = ref_tab["notes"], pred_tab["notes"]
    spans = ref_tab.get("full_spans")
    out = {"computed_over": {}, "by_tol": {}}
    if ref_tab.get("pitch_from_detector"):
        out["warning"] = ("reference onsets/pitches were taken from the note detector itself; note detection "
                          "against this reference is circular and is not a measure of the detector")
    if spans:
        ref_in = [n for n in ref if in_spans(n["t"], spans)]
        # predicted notes are in audio time; spans are in reference time
        pred_in = [n for n in pred if in_spans(n["t"] - offset, spans)]
        span_s = sum(b - a for a, b in spans)
        out["computed_over"]["precision"] = (f"{len(pred_in)} predicted notes inside {len(spans)} fully labeled "
                                             f"reference spans ({span_s:.1f} s)")
    else:
        ref_in, pred_in = None, None
        out["computed_over"]["precision"] = ("not computed: the reference is sparse (only some played notes "
                                             "are labeled), so unmatched predictions cannot be called false")
    out["computed_over"]["recall"] = f"all {len(ref)} reference notes"
    for tol in tols:
        pairs = match_notes(ref, pred, tol, offset)
        blk = {"recall": prop(len(pairs), len(ref))}
        if spans:
            pin = match_notes(ref_in, pred_in, tol, offset)
            p = prop(len(pin), len(pred_in))
            r_in = prop(len(pin), len(ref_in))
            blk["precision"] = p
            blk["recall_in_spans"] = r_in
            blk["f1_in_spans"] = (round(2 * p["p"] * r_in["p"] / (p["p"] + r_in["p"]), 4)
                                  if p["p"] and r_in["p"] else (0.0 if p["n"] and r_in["n"] else None))
        else:
            blk["precision"] = None
            blk["f1_in_spans"] = None
        blk["octave_errors"] = octave_errors(ref, pred, pairs, tol, offset)
        out["by_tol"][f"{int(round(tol * 1000))}ms"] = blk
    return out


def octave_errors(ref, pred, pairs, tol, offset) -> dict:
    """Unmatched reference notes that have an unmatched predicted note exactly 12 semitones away (one-to-one)."""
    mr = {i for i, _ in pairs}
    mp = {j for _, j in pairs}
    ur = [i for i in range(len(ref)) if i not in mr]
    up = [j for j in range(len(pred)) if j not in mp]
    r_sub = [ref[i] for i in ur]
    p_up = [dict(pred[j], pitch=pred[j]["pitch"] - 12) for j in up]     # pred an octave too high
    p_dn = [dict(pred[j], pitch=pred[j]["pitch"] + 12) for j in up]     # pred an octave too low
    hi = match_notes(r_sub, p_up, tol, offset)
    used_r = {i for i, _ in hi}
    used_p = {j for _, j in hi}
    rest_r = [k for k in range(len(r_sub)) if k not in used_r]
    rest_p = [k for k in range(len(p_dn)) if k not in used_p]
    lo = match_notes([r_sub[k] for k in rest_r], [p_dn[k] for k in rest_p], tol, offset)
    return {"count": len(hi) + len(lo), "pred_octave_high": len(hi), "pred_octave_low": len(lo),
            "share_of_ref": prop(len(hi) + len(lo), len(ref))["p"]}


def position_accuracy(ref: list[dict], pred: list[dict], pairs) -> dict:
    """Among matched pairs where both notes carry a position: exact, same string, fret within +-2."""
    both = [(ref[i], pred[j]) for i, j in pairs
            if ref[i].get("string") is not None and ref[i].get("fret") is not None
            and pred[j].get("string") is not None and pred[j].get("fret") is not None]
    n = len(both)
    exact = sum(r["string"] == p["string"] and r["fret"] == p["fret"] for r, p in both)
    same_s = sum(r["string"] == p["string"] for r, p in both)
    near = sum(abs(r["fret"] - p["fret"]) <= 2 for r, p in both)
    return {"computed_over": f"{n} pitch-matched notes with a position in both tabs (of {len(pairs)} matched)",
            "exact": prop(exact, n), "same_string": prop(same_s, n), "fret_within_2": prop(near, n)}


def end_to_end(ref_tab: dict, pred_tab: dict, offset: float, tol: float = 0.05) -> dict:
    """Reference notes found in the prediction with right onset (+-tol), pitch, string and fret."""
    ref = [n for n in ref_tab["notes"] if n.get("string") is not None and n.get("fret") is not None]
    pred = [n for n in pred_tab["notes"] if n.get("string") is not None and n.get("fret") is not None]
    key = lambda n: (n["pitch"], n["string"], n["fret"])  # noqa: E731
    pairs = match_notes(ref, pred, tol, offset, key=key)
    out = {"tol_ms": int(round(tol * 1000)),
           "computed_over": {"recall": f"{len(ref)} reference notes with a position"},
           "recall": prop(len(pairs), len(ref))}
    spans = ref_tab.get("full_spans")
    if spans:
        r_in = [n for n in ref if in_spans(n["t"], spans)]
        p_in = [n for n in pred if in_spans(n["t"] - offset, spans)]
        pin = match_notes(r_in, p_in, tol, offset, key=key)
        out["precision"] = prop(len(pin), len(p_in))
        out["computed_over"]["precision"] = f"{len(p_in)} predicted notes inside fully labeled spans"
    else:
        out["precision"] = None
        out["computed_over"]["precision"] = "not computed: sparse reference"
    return out


# --------------------------------------------------------------------------- chords
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_QUALITY = [  # (regex on the text after the root, class); first match wins
    (r"^(maj7|maj9|M7|M9|Δ7?|ma7)", "maj7"),
    (r"^(m7b5|ø)", "hdim7"),
    (r"^(dim7|°7|o7)", "dim7"),
    (r"^(dim|°|o)(?!\w)", "dim"),
    (r"^(m7|min7|-7)", "min7"),
    (r"^(m|min|-)(?!aj)", "min"),
    (r"^(aug|\+)", "aug"),
    (r"^sus2", "sus2"),
    (r"^sus4?", "sus4"),
    (r"^5$", "5"),
    (r"^(7|9|11|13)", "7"),
    (r"^(6|add9|add2|maj|M)?$", "maj"),
    (r"^(6|add9|add2|2)", "maj"),
]


def parse_chord(name: str | None) -> tuple[int, str] | None:
    """(root pitch class, quality class) of a chord name; None for no-chord / unparsable. Bass notes ignored."""
    if not name:
        return None
    s = name.strip()
    if s.upper() in {"N", "NC", "N.C.", "X"}:
        return None
    if ":" in s:   # Harte syntax (JAMS / GuitarSet): "G:maj", "A:min7", "Bb:hdim7"
        r, q = s.split(":", 1)
        q = q.split("/")[0].split("(")[0]
        harte = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "hdim7": "m7b5", "dim": "dim",
                 "dim7": "dim7", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "5": "5", "maj6": "6", "min6": "m6",
                 "9": "9", "maj9": "maj9", "min9": "m7", "1": "5"}
        s = r + harte.get(q, "?" + q)
    m = re.match(r"^([A-Ga-g])([#b♯♭]?)(.*)$", s)
    if not m:
        return None
    root = (_PC[m.group(1).upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[m.group(2)]) % 12
    rest = m.group(3).split("/")[0].strip().replace("(", "").replace(")", "")
    for rx, q in _QUALITY:
        if re.match(rx, rest):
            return root, q
    return root, "other"


def _chord_at(chords, t):
    for c in chords:
        if c["t"] <= t < c["t_end"]:
            return c
    return None


def chord_accuracy(ref_chords: list[dict], pred_chords: list[dict], offset: float = 0.0) -> dict | None:
    """Time-weighted accuracy over reference chord time (time with no predicted chord counts as wrong)."""
    if not ref_chords or not pred_chords:
        return None
    ref = [dict(c, t=c["t"] + offset, t_end=c["t_end"] + offset) for c in ref_chords if c.get("t_end") is not None]
    bounds = sorted({b for c in ref for b in (c["t"], c["t_end"])} |
                    {b for c in pred_chords for b in (c["t"], c["t_end"])})
    tot = root_ok = full_ok = 0.0
    skipped = 0.0
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        rc = _chord_at(ref, mid)
        if rc is None:
            continue
        rp = parse_chord(rc.get("name"))
        if rp is None:
            skipped += b - a
            continue
        pc = _chord_at(pred_chords, mid)
        pp = parse_chord(pc.get("name")) if pc else None
        tot += b - a
        if pp and pp[0] == rp[0]:
            root_ok += b - a
            if pp[1] == rp[1]:
                full_ok += b - a
    return {"computed_over": f"{tot:.1f} s of reference chord time ({skipped:.1f} s of unparsable/no-chord reference skipped)",
            "seconds": round(tot, 2),
            "root": round(root_ok / tot, 4) if tot else None,
            "root_quality": round(full_ok / tot, 4) if tot else None}


# --------------------------------------------------------------------------- playability
def _clusters(notes: list[dict], gap: float) -> list[list[dict]]:
    """Chain notes (sorted by t) into clusters whose consecutive onsets are <= gap apart."""
    out = []
    for n in notes:
        if out and n["t"] - out[-1][-1]["t"] <= gap:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _pct(xs: list[float], q: float):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(math.ceil(q * len(xs))) - 1))
    return xs[k]


def playability(tab: dict) -> dict:
    """Physical plausibility of one tab, no reference needed.

    - fret span: for each note, the notes struck within the next 150 ms plus notes still sounding
      (if durations are known); span = max - min fret among fretted (fret > 0) notes. Max, median, p95,
      share of notes whose window spans > 4 frets.
    - hand position: notes struck within 50 ms form one event; its position = lowest fretted fret
      (all-open events keep the previous position). A shift = position change > 2 frets.
      Shifts per second of playing time (inter-event gaps capped at 2 s) and per 100 notes.
    - hard jumps: share of fretted notes in an event that starts <= 150 ms after the previous event
      and whose position differs from it by > 4 frets.
    - impossible: share of notes that share a string with another note struck within 50 ms
      (every note after the first on that string counts).
    """
    ns = sorted((n for n in tab["notes"] if n.get("string") is not None and n.get("fret") is not None),
                key=lambda n: (n["t"], n["string"]))
    N = len(ns)
    out = {"computed_over": f"{N} notes with a position", "n_notes": N}
    if N == 0:
        return out
    ts = [n["t"] for n in ns]
    spans = []
    for i, n in enumerate(ns):
        hi = bisect_right(ts, n["t"] + WINDOW_S)
        group = ns[i:hi]
        group += [m for m in ns[:i] if m.get("dur") and m["t"] + m["dur"] > n["t"]]
        fr = [m["fret"] for m in group if m["fret"] > 0]
        spans.append(max(fr) - min(fr) if fr else 0)
    out["fret_span"] = {"max": max(spans), "median": _pct(spans, 0.5), "p95": _pct(spans, 0.95),
                        "share_gt4": prop(sum(s > BIG_SHIFT_FRETS for s in spans), N)}

    events = _clusters(ns, SIMUL_S)
    impossible = 0
    for ev in events:
        seen = defaultdict(int)
        for n in ev:
            seen[n["string"]] += 1
        impossible += sum(c - 1 for c in seen.values() if c > 1)
    out["impossible_same_string"] = prop(impossible, N)

    pos_prev = None
    t_prev = None
    shifts = 0
    play_time = 0.0
    hard_notes = 0
    fretted = sum(n["fret"] > 0 for n in ns)
    for ev in events:
        t0 = ev[0]["t"]
        fr = [n["fret"] for n in ev if n["fret"] > 0]
        if t_prev is not None:
            play_time += min(t0 - t_prev, PAUSE_S)
        pos = min(fr) if fr else None
        if pos is not None and pos_prev is not None:
            d = abs(pos - pos_prev[0])
            if d > SHIFT_FRETS:
                shifts += 1
            if d > BIG_SHIFT_FRETS and t0 - pos_prev[1] <= WINDOW_S:
                hard_notes += len(fr)
        if pos is not None:
            pos_prev = (pos, ev[-1]["t"])
        t_prev = ev[-1]["t"]
    out["position_shifts"] = {"count": shifts, "events": len(events), "playing_time_s": round(play_time, 2),
                              "per_second": round(shifts / play_time, 4) if play_time > 0 else None,
                              "per_100_notes": round(100 * shifts / N, 2)}
    out["hard_jump_notes"] = prop(hard_notes, fretted)
    out["fretted_notes"] = fretted
    return out


# --------------------------------------------------------------------------- whole evaluation
def evaluate(ref_tab: dict, pred_tab: dict, *, offset: float | str = "auto", max_offset: float = 1.0,
             tol: float = 0.05, tols=(0.05, 0.1)) -> dict:
    """All reference-based metrics for one file, plus playability of both tabs."""
    if offset == "auto":
        est = estimate_offset(ref_tab["notes"], pred_tab["notes"], max_offset=max_offset, tol=tol)
        off = est["offset_s"]
    else:
        off = float(offset)
        est = {"offset_s": off, "fixed": True}
    ref, pred = ref_tab["notes"], pred_tab["notes"]
    pairs = match_notes(ref, pred, tol, off)
    res = {
        "video_id": ref_tab.get("video_id") or pred_tab.get("video_id"),
        "reference": {"source": ref_tab.get("source"), "n_notes": len(ref), "sparse": ref_tab.get("sparse"),
                      "full_spans": len(ref_tab["full_spans"]) if ref_tab.get("full_spans") else 0,
                      "pitch_from_detector": ref_tab.get("pitch_from_detector", False)},
        "prediction": {"source": pred_tab.get("source"), "n_notes": len(pred)},
        "offset": est,
        "note_detection": note_detection(ref_tab, pred_tab, off, tols),
        "position": position_accuracy(ref, pred, pairs),
        "end_to_end": end_to_end(ref_tab, pred_tab, off, tol),
        "chords": chord_accuracy(ref_tab.get("chords") or [], pred_tab.get("chords") or [], off),
        "playability": {"prediction": playability(pred_tab), "reference": playability(ref_tab)},
    }
    if res["chords"] is None:
        res["chords"] = {"computed_over": "not computed: chord spans missing in "
                         + ("both tabs" if not ref_tab.get("chords") and not pred_tab.get("chords")
                            else "the reference" if not ref_tab.get("chords") else "the prediction")}
    return res


def pool(results: list[dict]) -> dict:
    """Pool counts over files (micro averages) for the main proportions."""
    def acc(path):
        k = n = 0
        for r in results:
            x = r
            for p in path:
                x = x.get(p) if isinstance(x, dict) else None
                if x is None:
                    break
            if isinstance(x, dict) and "k" in x:
                k += x["k"]; n += x["n"]
        return prop(k, n) if n else None
    out = {"files": len(results)}
    for name, path in {
        "recall_50ms": ("note_detection", "by_tol", "50ms", "recall"),
        "precision_50ms": ("note_detection", "by_tol", "50ms", "precision"),
        "recall_100ms": ("note_detection", "by_tol", "100ms", "recall"),
        "precision_100ms": ("note_detection", "by_tol", "100ms", "precision"),
        "position_exact": ("position", "exact"),
        "position_same_string": ("position", "same_string"),
        "position_fret_within_2": ("position", "fret_within_2"),
        "e2e_recall": ("end_to_end", "recall"),
        "e2e_precision": ("end_to_end", "precision"),
        "pred_impossible_same_string": ("playability", "prediction", "impossible_same_string"),
        "pred_hard_jump_notes": ("playability", "prediction", "hard_jump_notes"),
        "pred_span_gt4": ("playability", "prediction", "fret_span", "share_gt4"),
        "ref_impossible_same_string": ("playability", "reference", "impossible_same_string"),
        "ref_hard_jump_notes": ("playability", "reference", "hard_jump_notes"),
        "ref_span_gt4": ("playability", "reference", "fret_span", "share_gt4"),
    }.items():
        out[name] = acc(path)
    oct_ = sum(r["note_detection"]["by_tol"]["50ms"]["octave_errors"]["count"] for r in results)
    out["octave_errors_50ms"] = oct_
    for side in ("prediction", "reference"):
        sh = [r["playability"][side].get("position_shifts") for r in results]
        sh = [s for s in sh if s]
        tsec = sum(s["playing_time_s"] for s in sh)
        out[f"{side[:4]}_shifts_per_second"] = round(sum(s["count"] for s in sh) / tsec, 4) if tsec else None
        mx = [r["playability"][side].get("fret_span", {}).get("max") for r in results]
        mx = [m for m in mx if m is not None]
        out[f"{side[:4]}_max_fret_span"] = max(mx) if mx else None
    return out
