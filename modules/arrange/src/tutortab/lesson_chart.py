"""Lesson-keyed chord charts: the lessons say how the song is played, the record says when.

A *lesson key* (``data/lesson_keys/<song_id>.json``, read from the tutorials' transcripts, each item
with video id + timestamp) gives the song form (sections in order, how many cycles each may take),
per-beat chord patterns for each section type, the chord shapes the teachers teach, and the riffs /
licks as tab. This module anchors that key to the original recording:

1. ``track_beats``: one beat grid for the whole record (dynamic programming over a beat activation
   with a strong tempo-continuity prior, so a solo intro played on the swung off-beats cannot pull
   the grid off the beat).
2. ``decode_form``: a beat-synchronous HMM whose states walk the song form; emissions are chord
   templates (from the taught shapes) against treble + bass chroma per beat, plus a downbeat
   activation on bar-start positions. The path gives every chord its record beats and every bar
   line its record time; the section name comes with it.
3. ``align_events``: taught note sequences against the record's transcribed notes (local alignment,
   exact pitch), so tab notes get record times; unmatched notes are flagged, not presented as fact.

Only numpy here (pure logic, tested in tests/test_lesson_chart.py); audio I/O and the beat network
live in scripts/lesson_chart.py.
"""
from __future__ import annotations

import numpy as np

NOTE = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
OPEN_BY_STRING = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}   # string 1 = high E
OPEN_LOW_TO_HIGH = [40, 45, 50, 55, 59, 64]                  # frets lists are low E -> high E


def tab_pitch(string: int, fret: int) -> int:
    return OPEN_BY_STRING[string] + fret


def shape_pitches(frets) -> list[int]:
    """MIDI pitches of a shape (frets low E -> high E, None = not played)."""
    return [o + f for o, f in zip(OPEN_LOW_TO_HIGH, frets) if f is not None]


def root_pc(name: str) -> int:
    acc = name[1:2] if name[1:2] in ("#", "b") else ""
    return (NOTE.index(name[0]) + (1 if acc == "#" else -1 if acc == "b" else 0)) % 12


QUALITY = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
           "5": (0, 7), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "dim": (0, 3, 6), "6": (0, 4, 7, 9)}


def name_pcs(name: str) -> list[int]:
    base = name.split("/")[0]
    q = base[2:] if base[1:2] in ("#", "b") else base[1:]
    r = root_pc(base)
    return [(r + i) % 12 for i in QUALITY.get(q, QUALITY["m" if q.startswith("m") else ""])]


def chord_templates(name: str, frets=None) -> tuple[np.ndarray, int]:
    """(treble template, bass pitch class). With a taught shape the template weights each pitch
    class by how many strings sound it; the bass is the shape's lowest note (else the root)."""
    t = np.zeros(12)
    if frets is not None and any(f is not None for f in frets):
        ps = shape_pitches(frets)
        for p in ps:
            t[p % 12] += 1.0
        bass = min(ps) % 12
    else:
        for pc in name_pcs(name):
            t[pc] += 1.0
        bass = root_pc(name)
    t[root_pc(name)] += 0.5
    return t / np.linalg.norm(t), bass


# ---------------------------------------------------------------------------------------------
# beats
def track_beats(act: np.ndarray, fps: float, period_s, alpha: float = 400.0, tol: float = 0.3) -> np.ndarray:
    """Ellis-style DP beat tracker: maximize sum(act at beats) - alpha * sum(log(ioi / period)^2).
    ``act``: non-negative activation per frame. ``period_s``: expected beat period, a number or one
    value per frame (local tempo). A large alpha keeps the phase continuous through stretches where
    the activation sits on off-beats (a swung solo intro). Returns beat times (s)."""
    n = len(act)
    per = np.broadcast_to(np.asarray(period_s, float) * fps, (n,)).astype(float)
    pmin, pmax = per.min(), per.max()
    taus = np.arange(max(1, int(np.floor(pmin * (1 - tol)))), int(np.ceil(pmax * (1 + tol))) + 1)
    score = act.astype(float).copy()
    back = -np.ones(n, dtype=int)
    for t in range(n):
        prev = t - taus
        ok = prev >= 0
        if not ok.any():
            continue
        pen = alpha * np.log(taus[ok] / per[t]) ** 2
        cand = score[prev[ok]] - pen
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] = act[t] + cand[j]
            back[t] = prev[ok][j]
    hi = int(np.ceil(pmax))
    t = int(np.argmax(score[max(0, n - hi):])) + max(0, n - hi)
    path = [t]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    return np.array(path[::-1]) / fps


def onset_metrics(beats, onsets, win: float = 0.07) -> dict:
    """Beat grid against detected onsets: F-measure (each onset/beat used once, +-win), fraction of
    beats with an onset within win (precision), and the median signed residual onset - beat (s)."""
    b = np.asarray(beats, float)
    o = np.asarray(onsets, float)
    if not len(b) or not len(o):
        return {"f": 0.0, "precision": 0.0, "recall": 0.0, "residual": 0.0, "n": int(len(b))}
    used = np.zeros(len(o), bool)
    hits = 0
    for x in b:
        d = np.abs(o - x)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= win:
            used[j] = True
            hits += 1
    prec, rec = hits / len(b), hits / len(o)
    near = np.array([o[np.abs(o - x).argmin()] - x for x in b])
    close = near[np.abs(near) <= win]
    return {"f": 0.0 if hits == 0 else 2 * prec * rec / (prec + rec), "precision": prec, "recall": rec,
            "residual": float(np.median(close)) if len(close) else 0.0, "n": int(len(b))}


def phase_histogram(beats, onsets, bins: int = 12) -> np.ndarray:
    """Where onsets fall inside the beat interval (0 = on the beat), normalized counts. A swung
    grid that is on the beat shows peaks at 0 and ~2/3; one shifted onto the off-beats shows 0 and 1/3."""
    b = np.asarray(beats, float)
    h = np.zeros(bins)
    for x in onsets:
        i = np.searchsorted(b, x, side="right") - 1
        if 0 <= i < len(b) - 1:
            ph = (x - b[i]) / (b[i + 1] - b[i])
            h[min(bins - 1, int(ph * bins))] += 1
    return h / max(1.0, h.sum())


def swing_offbeat_score(beats, onsets) -> float:
    """Share of onsets at the swung 8th (phase 0.55-0.85: the "and", including pushes just before
    the beat) minus share at 1/3 (0.25-0.42), where the true beats land when a grid sits on the
    swung off-beats. Positive: grid on the beat; negative: grid on the off-beats."""
    b = np.asarray(beats, float)
    good = bad = 0
    for x in onsets:
        i = np.searchsorted(b, x, side="right") - 1
        if 0 <= i < len(b) - 1:
            ph = (x - b[i]) / (b[i + 1] - b[i])
            good += 0.55 <= ph < 0.85
            bad += 0.25 <= ph < 0.42
    tot = max(1, good + bad)
    return (good - bad) / tot


# ---------------------------------------------------------------------------------------------
# form decoding
def unroll_form(form: list[dict], patterns: dict) -> list[dict]:
    """States for the beat HMM, walking the song form in order.

    Form item: {section, pattern, min=1, max=1, last=None}. The pattern repeats ``min..max`` times;
    with ``last`` the final repetition uses that pattern instead (e.g. a riff whose last cycle leads
    into the verse). Patterns: {"beats": [label per beat], "bar_starts": [beat idx]} or
    {"holds": [label, ...]} (each held for any number >= 1 of beats, in order). A label may list
    alternatives "D5|C5"; the decoder takes the better one per beat.
    State: {chord, item, cycle, pos, down, next}."""
    states: list[dict] = []
    entries: list[list[int]] = []
    exits: list[list[int]] = []

    def add_cycle(pat: dict, k: int, c: int) -> tuple[int, int]:
        beats = pat["beats"]
        bars = set(pat.get("bar_starts", range(0, len(beats), 4)))
        first = len(states)
        for j, ch in enumerate(beats):
            states.append({"chord": ch, "item": k, "cycle": c, "pos": j, "down": j in bars, "next": []})
            if j:
                states[-2]["next"].append(len(states) - 1)
        return first, len(states) - 1

    for k, item in enumerate(form):
        pat = patterns[item["pattern"]]
        ent: list[int] = []
        ext: list[int] = []
        if "holds" in pat:
            prev = None
            for j, ch in enumerate(pat["holds"]):
                i = len(states)
                states.append({"chord": ch, "item": k, "cycle": 0, "pos": j, "down": j == 0, "next": [i], "hold": True})
                if prev is None:
                    ent.append(i)
                else:
                    states[prev]["next"].append(i)
                prev = i
            ext.append(prev)
        else:
            lo, hi = item.get("min", 1), item.get("max", 1)
            last = patterns[item["last"]] if item.get("last") else None
            n_main = hi - 1 if last else hi
            cycles = [add_cycle(pat, k, c) for c in range(n_main)]
            tail = add_cycle(last, k, n_main) if last else None
            if cycles:
                ent.append(cycles[0][0])
            if tail and lo <= 1:
                ent.append(tail[0])
            for c, (f, l) in enumerate(cycles):
                done = c + 1                                   # main cycles played so far
                if c + 1 < len(cycles):
                    states[l]["next"].append(cycles[c + 1][0])
                if tail:
                    if done + 1 >= lo:
                        states[l]["next"].append(tail[0])
                elif done >= lo:
                    ext.append(l)
            if tail:
                ext.append(tail[1])
        entries.append(ent)
        exits.append(ext)
    for k in range(len(form) - 1):
        for s_ in exits[k]:
            states[s_]["next"].extend(entries[k + 1])
    states_exits = exits[-1]
    for s_ in states:
        s_["next"] = list(dict.fromkeys(s_["next"]))
    states[0].setdefault("form_start", True)
    return states


def form_bounds(states: list[dict], n_items: int) -> tuple[list[int], list[int]]:
    """Start states (entries of item 0) and final states (states of the last item)."""
    start = [i for i, s in enumerate(states) if s["item"] == 0 and s["pos"] == 0 and s["cycle"] == 0]
    final = [i for i, s in enumerate(states) if s["item"] == n_items - 1]
    return start, final


def viterbi_states(emis: np.ndarray, states: list[dict], start: list[int], stretch_pen: float = 2.0,
                   final: list[int] | None = None) -> list[int]:
    """emis: (n_states, n_beats) scores. Transitions follow states[i]["next"]; a pattern state may
    also last one beat longer (a held or extra beat) at ``stretch_pen``. Returns the state per beat."""
    S, T = emis.shape
    NEG = -1e18
    preds: list[list[tuple[int, float]]] = [[] for _ in range(S)]
    for i, s in enumerate(states):
        for j in s["next"]:
            preds[j].append((i, 0.0))
        if i not in s["next"]:
            preds[i].append((i, stretch_pen))
    acc = np.full(S, NEG)
    acc[start] = emis[start, 0]
    back = np.zeros((T, S), dtype=np.int32)
    for t in range(1, T):
        new = np.full(S, NEG)
        for j in range(S):
            best, bi = NEG, 0
            for i, pen in preds[j]:
                v = acc[i] - pen
                if v > best:
                    best, bi = v, i
            new[j] = best
            back[t, j] = bi
        acc = new + emis[:, t]
    if final:
        keep = np.full(S, NEG)
        keep[final] = 0.0
        acc = acc + keep
    path = [int(np.argmax(acc))]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


def beat_emissions(treble: np.ndarray, bass: np.ndarray, energy: np.ndarray, labels: list[str],
                   shapes: dict, bass_w: float = 0.8, silence_floor: float = 0.25) -> np.ndarray:
    """Score each label per beat: cosine(treble chroma, template) + bass_w * bass share of the
    template's bass note. "N" (no chord) scores high only when the beat is quiet."""
    tn = treble / np.maximum(np.linalg.norm(treble, axis=0, keepdims=True), 1e-9)
    bn = bass / np.maximum(bass.sum(0, keepdims=True), 1e-9)
    e = energy / max(1e-9, float(np.median(energy)))
    out = np.zeros((len(labels), treble.shape[1]))
    for i, lab in enumerate(labels):
        if "|" in lab:
            continue
        if lab == "N":
            out[i] = 1.2 * np.clip(1.0 - e / silence_floor, 0, 1) + 0.35
            continue
        tpl, b = chord_templates(lab, (shapes.get(lab) or {}).get("frets"))
        out[i] = tpl @ tn + bass_w * bn[b]
        out[i][e < 0.5 * silence_floor] -= 0.6
    for i, lab in enumerate(labels):            # alternatives: the better one per beat
        if "|" in lab:
            alts = [labels.index(a) for a in lab.split("|")]
            out[i] = out[alts].max(0)
    return out


def resolve_label(lab: str, scores_by_label: dict, beat: int) -> str:
    """The alternative of "A|B" that scores best at this beat."""
    if "|" not in lab:
        return lab
    return max(lab.split("|"), key=lambda a: scores_by_label[a][beat])


def changes_on_bar(beat_chords: list[str], bar_start_beats: list[int]) -> float:
    """Share of chord changes (between consecutive beats) that land on a bar line."""
    bars = set(bar_start_beats)
    ch = [i for i in range(1, len(beat_chords)) if beat_chords[i] != beat_chords[i - 1]]
    return sum(i in bars for i in ch) / len(ch) if ch else 1.0


def bar_fit(emis_by_label: dict, beat_chords: list[str], bar_start_beats: list[int], n_beats: int) -> list[dict]:
    """Per bar: mean score of the charted chords, the best alternative label's mean, and margin."""
    out = []
    edges = list(bar_start_beats) + [n_beats]
    labels = [l for l in emis_by_label if l != "N"]
    for a, b in zip(edges[:-1], edges[1:]):
        idx = range(a, b)
        got = [emis_by_label[beat_chords[i]][i] for i in idx if beat_chords[i] in emis_by_label]
        best = [max(emis_by_label[l][i] for l in labels) for i in idx]
        g = float(np.mean(got)) if got else 0.0
        out.append({"fit": g, "best": float(np.mean(best)) if best else 0.0, "margin": g - (float(np.mean(best)) if best else 0.0)})
    return out


# ---------------------------------------------------------------------------------------------
# riff / lick alignment
def align_events(taught: list[list[int]], rec_t, rec_p, max_gap_s: float = 1.6,
                 match: float = 2.0, skip_taught: float = 1.0, skip_rec: float = 0.08,
                 free_gap_s: float = 0.4, gap_cost: float = 1.5, phrase_starts=(), phrase_gap_s: float = 10.0) -> list[int | None]:
    """Align taught events (each a list of acceptable MIDI pitches, e.g. a double stop) to record
    notes sorted by onset: all taught events in order, any stretch of the record, exact pitch only.
    Skipping a taught event costs ``skip_taught``, skipping record notes between two matches costs
    ``skip_rec`` each (accompaniment), time between consecutive matches beyond ``free_gap_s`` costs
    ``gap_cost`` per second (keeps a fast phrase together) and more than ``max_gap_s`` is not allowed. Returns, per taught event, the matched record note index or None."""
    rec_t = np.asarray(rec_t, float)
    rec_p = np.asarray(rec_p, int)
    n, m = len(taught), len(rec_t)
    NEG = -1e18
    # state (i, j): i taught events consumed, j = index of the last matched record note (m = none)
    D = np.full((n + 1, m + 1), NEG)
    back = {}
    D[0, m] = 0.0
    ok = [[k for k in range(m) if rec_p[k] in set(ev)] for ev in taught]
    starts = set(phrase_starts)
    for i in range(n):
        lim, cost, free = (phrase_gap_s, 0.0, 0.0) if i in starts else (max_gap_s, gap_cost, free_gap_s)
        for j in np.nonzero(D[i] > NEG / 2)[0]:
            v = D[i, j]
            if v - skip_taught > D[i + 1, j]:
                D[i + 1, j] = v - skip_taught
                back[(i + 1, j)] = (i, j, False)
            for k in ok[i]:
                if j < m:
                    if k <= j or rec_t[k] - rec_t[j] > lim:
                        continue
                    w = v + match - (0.0 if i in starts else skip_rec * (k - j - 1)) - cost * max(0.0, rec_t[k] - rec_t[j] - free)
                else:
                    w = v + match
                if w > D[i + 1, k]:
                    D[i + 1, k] = w
                    back[(i + 1, k)] = (i, j, True)
    j = int(np.argmax(D[n]))
    res: list[int | None] = [None] * n
    i = n
    while i > 0:
        pi, pj, matched = back[(i, j)]
        if matched:
            res[i - 1] = j
        i, j = pi, pj
    return res


def fill_times(times: list[float | None], t0: float, t1: float) -> list[float]:
    """Interpolate missing times between matched neighbours (ends clamp to t0/t1)."""
    out = list(times)
    n = len(out)
    known = [i for i, x in enumerate(out) if x is not None]
    if not known:
        return list(np.linspace(t0, t1, n + 2)[1:-1])
    for i in range(n):
        if out[i] is None:
            lo = max([k for k in known if k < i], default=None)
            hi = min([k for k in known if k > i], default=None)
            if lo is not None and hi is not None:
                out[i] = out[lo] + (out[hi] - out[lo]) * (i - lo) / (hi - lo)
            elif lo is not None:
                out[i] = min(t1, out[lo] + 0.2 * (i - lo))
            else:
                out[i] = max(t0, out[hi] - 0.2 * (hi - i))
    return [float(x) for x in out]


# ---------------------------------------------------------------------------------------------
# beat grid assembly
def dedupe_beats(beats, min_frac: float = 0.5) -> np.ndarray:
    """Drop beats closer than min_frac x the median interval to the previous kept beat."""
    b = np.sort(np.asarray(beats, float))
    if len(b) < 3:
        return b
    med = float(np.median(np.diff(b)))
    out = [b[0]]
    for x in b[1:]:
        if x - out[-1] >= min_frac * med:
            out.append(x)
    return np.array(out)


def first_reliable(beats, other, n: int = 8, tol_s: float = 0.04, reg: float = 0.08) -> int | None:
    """Index of the first run of n beats that an independent tracker also finds (within tol_s)
    and whose intervals are regular (within reg of their median)."""
    b = np.asarray(beats, float)
    o = np.asarray(other, float)
    agree = np.array([len(o) and np.abs(o - x).min() <= tol_s for x in b])
    for i in range(len(b) - n + 1):
        if agree[i:i + n].all():
            ibi = np.diff(b[i:i + n])
            if np.all(np.abs(ibi / np.median(ibi) - 1) <= reg):
                return i
    return None


def extend_back(beats, i0: int, until: float, n_period: int = 8) -> np.ndarray:
    """Beats before beats[i0], continuing the period of the n_period beats from i0, back to `until`."""
    b = np.asarray(beats, float)
    per = float(np.median(np.diff(b[i0:i0 + n_period])))
    k = int(np.floor((b[i0] - until) / per))
    return b[i0] - per * np.arange(k, 0, -1)


def cut_at_ending(beats, max_gap_s: float = 6.0) -> np.ndarray:
    """Keep beats up to the first gap longer than max_gap_s (applause / next track after it)."""
    b = np.asarray(beats, float)
    gaps = np.where(np.diff(b) > max_gap_s)[0]
    return b[: gaps[0] + 1] if len(gaps) else b


def music_start(onset_s, pitch, vel, min_pitch: int = 40, min_vel: int = 55, max_gap: float = 1.5, run: int = 6) -> float:
    """First guitar-range note that starts a steady stream (``run`` notes, gaps <= max_gap s), so
    crowd noise and stray notes before the count-in are skipped."""
    m = (np.asarray(pitch) >= min_pitch) & (np.asarray(vel) >= min_vel)
    t = np.sort(np.asarray(onset_s, float)[m])
    for i in range(len(t) - run):
        if np.all(np.diff(t[i:i + run]) <= max_gap):
            return float(t[i])
    return float(t[0]) if len(t) else 0.0


def head_repeat(env: np.ndarray, fps: float, t0: float, width: float, lag_max: float = 16.0,
                stretches=np.arange(0.94, 1.0601, 0.005)) -> dict:
    """Where does the stretch [t0, t0 + width) of the onset envelope repeat later? Searches lags
    from ``width`` to ``lag_max`` and small tempo stretches; returns lag, stretch and correlation.
    If the player kept time, the copy's beats mapped back (t0 + (b - t0 - lag) / stretch) are the
    stretch's beats: a way to put an unaccompanied intro on the grid the band plays later."""
    times = np.arange(len(env)) / fps
    tt = np.arange(int(width * fps)) / fps
    h = np.interp(t0 + tt, times, env)
    h = h - h.mean()
    best = (-1.0, width, 1.0)
    for st in stretches:
        for lag in np.arange(width, lag_max, 1.0 / fps):
            if t0 + lag + st * width >= times[-1]:
                break
            g = np.interp(t0 + lag + st * tt, times, env)
            g = g - g.mean()
            c = float(h @ g / max(1e-9, np.linalg.norm(h) * np.linalg.norm(g)))
            if c > best[0]:
                best = (c, float(lag), float(st))
    return {"corr": round(best[0], 3), "lag_s": round(best[1], 3), "stretch": round(best[2], 3)}


def map_back(beats, t0: float, width: float, lag: float, stretch: float) -> np.ndarray:
    """Beats of the copy [t0 + lag, t0 + lag + stretch * width) mapped back onto [t0, t0 + width)."""
    b = np.asarray(beats, float)
    cp = b[(b >= t0 + lag) & (b < t0 + lag + stretch * width)]
    return t0 + (cp - (t0 + lag)) / stretch


def music_end(onset_s, end_s, vel, after: float, min_vel: int = 50, gap: float = 3.0) -> float:
    """Where the last chord dies away: the latest note end (velocity >= min_vel) reached before the
    first silence of ``gap`` s after ``after`` (applause and stray notes come after that gap)."""
    o, e, v = (np.asarray(x) for x in (onset_s, end_s, vel))
    m = (v >= min_vel) & (o >= after - 0.05)
    o, e = o[m], e[m]
    order = np.argsort(o)
    o, e = o[order], e[order]
    reach = after
    for a, b in zip(o, e):
        if a > reach + gap:
            break
        reach = max(reach, b)
    return float(reach)


def change_columns(segments) -> list[int]:
    """Columns where the chord changes, from segments [{chord, start_beat, end_beat}] (N ignored)."""
    segs = sorted((s for s in segments if s["chord"] != "N"), key=lambda s: s["start_beat"])
    return [b["start_beat"] for a, b in zip(segs, segs[1:]) if a["chord"] != b["chord"]]


def share_on(cols: list[int], bar_cols: list[int], half: bool = False) -> float:
    """Share of change columns on a bar line (or, with half=True, on a bar line or mid-bar)."""
    lines = set(bar_cols)
    if half:
        lines |= {a + (b - a) // 2 for a, b in zip(bar_cols, bar_cols[1:]) if b - a == 4}
    return sum(c in lines for c in cols) / len(cols) if cols else 1.0
