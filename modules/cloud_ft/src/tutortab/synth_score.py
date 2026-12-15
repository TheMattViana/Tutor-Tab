"""Note sources for synthetic guitar: real train-side tabs, procedural material, GuitarSet train tabs.

Every source yields phrases: lists of notes {t, string (1 = high E), fret (as played, capo included), pitch
(sounding MIDI), tech, dur?} plus an instrument setup {open_midi (tuning), capo}.

Split discipline (`train_tab_ids`): a lesson's tab is used only if gta-data split_v2.json puts it on the train
side AND it is not in the detector's frozen dev/test ids (r4b_ids.json) AND its registry row is accepted with
label_usable != 0. GuitarSet: players 00-03 only. Nothing on dev or test is ever read here; `assert_train_only`
re-checks a list of ids before a render.

Lesson tabs (gta-printed / gta-video screen labels): pitch = open + fret + reader shift (printed: meta
pitch_offset; GZ2H: tab_shift of the covering tuning row, else speech_capo). A positive shift is rendered as a capo
(frets move up the neck), a negative one as a down-tuning. Times: the printed reader's audio-aligned time where it
has one, else the screen time (cursor / playhead / interpolated): the rhythm is what matters for synthesis, and
the rendered labels are exact whatever the source timing was. Tied notes extend the previous note; dead notes
are dropped. Phrases: gaps > 2 s split, >= 6 notes.

Procedural (`procedural_phrase`): scales (major, minor, pentatonics, blues, modes, harmonic minor) in a position
(4-5 fret box) or along one / two strings, arpeggios, chord strums and fingerpicking over open, barre (E/A/D
shapes), power-chord (5th / octave) and triad voicings anywhere on the neck including frets 12-22, random licks
(position-constrained random walks with hammer-ons, pull-offs, slides, bends, vibrato), double stops, palm-muted
riffs, with capo 0-9 and tunings (standard, drop D, half / whole step down, open G / D, DADGAD) on a tempo grid
(55-190 bpm, swing, rests, humanised timing).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

GH = Path(__file__).resolve().parents[3]
STD = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
SPLIT_V2 = GH / "gta-data/data/eval/split_v2.json"
REGISTRY = GH / "gta-data/data/registry/videos.csv"
EVAL_IDS = GH / "gta-listen/outputs/cache/listening/r4b_ids.json"
SNAP_SPLIT = GH / "gta-listen/outputs/cache/listening/snap_5dc3dc9/split_v2.json"
PRINTED = GH / "gta-printed/data/screen_labels"
GZ = GH / "gta-video/data/screen_labels"
GS_DIR = GH / "gta-features/data/guitarset"
GS_TRAIN_PLAYERS = ("00", "01", "02", "03")


# --------------------------------------------------------------------------- split guard
def held_out_ids() -> set:
    """Every id that is dev or test anywhere we know of (current split, the detector's frozen snapshot, its
    frozen dev/test ids)."""
    out = set()
    for f in (SPLIT_V2, SNAP_SPLIT):
        if f.exists():
            out |= {v for v, d in json.loads(f.read_text())["videos"].items() if d["side"] != "train"}
    if EVAL_IDS.exists():
        ev = json.loads(EVAL_IDS.read_text())
        out |= set(ev["dev"]) | set(ev["test"])
    return out


def train_tab_ids(require_accepted: bool = True) -> list[str]:
    sides = {v: d["side"] for v, d in json.loads(SPLIT_V2.read_text())["videos"].items()}
    reg = {r["video_id"]: r for r in csv.DictReader(open(REGISTRY))}
    held = held_out_ids()
    ids = []
    for d in (PRINTED, GZ):
        for f in sorted(d.glob("*.jsonl")):
            v = f.name[:-6]
            if sides.get(v) != "train" or v in held:
                continue
            r = reg.get(v, {})
            if require_accepted and (r.get("accepted") != "1" or r.get("label_usable") == "0"):
                continue
            ids.append(v)
    return sorted(set(ids))


def assert_train_only(ids) -> None:
    held = held_out_ids()
    bad = sorted(set(ids) & held)
    if bad:
        raise AssertionError(f"dev/test ids in a synthetic source: {bad[:10]} ({len(bad)})")
    gs_bad = [v for v in ids if v[:3] in ("04_", "05_")]
    if gs_bad:
        raise AssertionError(f"GuitarSet dev/test takes in a synthetic source: {gs_bad[:5]}")


# --------------------------------------------------------------------------- lesson tabs
def _phrases(notes, gap=2.0, min_n=6):
    notes = sorted(notes, key=lambda n: (n["t"], -n["string"]))
    out, cur = [], []
    for n in notes:
        if cur and n["t"] - cur[-1]["t"] > gap:
            if len(cur) >= min_n:
                out.append(cur)
            cur = []
        cur.append(n)
    if len(cur) >= min_n:
        out.append(cur)
    return out


def _setup_for_shift(shift: int):
    """Reader shift -> (open_midi, capo): > 0 = capo, < 0 = tuned down."""
    if shift >= 0:
        return dict(STD), int(shift)
    return {s: p + shift for s, p in STD.items()}, 0


def lesson_phrases(vid: str) -> list[dict]:
    gz = (GZ / f"{vid}.jsonl").exists()
    f = (GZ if gz else PRINTED) / f"{vid}.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if gz:
        tun = sorted((r for r in rows if r.get("kind") == "tuning"), key=lambda r: r["t"])

        def shift_at(t):
            for r in tun:
                if r["t"] - 1e-6 <= t <= r.get("t_end", 1e9) + 1e-6:
                    sh = r.get("tab_shift")
                    return int(sh if sh is not None else (r.get("speech_capo") or 0))
            return 0
    else:
        meta = PRINTED / f"{vid}.meta.json"
        k = int((json.loads(meta.read_text()).get("pitch_offset") if meta.exists() else 0) or 0)

        def shift_at(t):
            return k
    notes, last = [], {}
    for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
        s, fr = r.get("string"), r.get("fret")
        if s is None or fr is None or int(s) not in STD:
            continue
        if r.get("timing_source") == "screen_window":
            continue
        t = float(r["t_audio"]) if (not gz and r.get("t_audio") is not None and r.get("audio_timing") == "audio_match") else float(r["t"])
        key = (int(s), int(fr))
        if key in last and t - last[key] <= 0.03:
            continue
        last[key] = t
        sh = shift_at(t)
        tech = r.get("technique")
        if tech not in (None, "hammer", "pull", "slide", "bend", "tied"):
            tech = None
        notes.append({"t": t, "string": int(s), "fret_w": int(fr), "shift": sh, "tech": tech})
    out = []
    for ph in _phrases(notes):
        sh = max(set(n["shift"] for n in ph), key=[n["shift"] for n in ph].count)
        open_midi, capo = _setup_for_shift(sh)
        t0 = ph[0]["t"]
        ns = []
        for n in ph:
            if n["shift"] != sh:
                continue
            fret = n["fret_w"] + capo
            if fret > 24:
                continue
            ns.append({"t": round(n["t"] - t0, 4), "string": n["string"], "fret": fret,
                       "pitch": open_midi[n["string"]] + fret, "tech": n["tech"]})
        if len(ns) >= 6:
            out.append({"src": "tab", "id": vid, "open_midi": open_midi, "capo": capo, "notes": ns,
                        "dur": ns[-1]["t"] + 1.0})
    return out


def build_tab_cache(path: Path, ids=None, log=print) -> dict:
    """All train-side lesson phrases -> one JSON file (gitignored cache) + a small manifest of ids and counts."""
    ids = ids or train_tab_ids()
    assert_train_only(ids)
    phrases, man = [], {}
    for i, v in enumerate(ids):
        try:
            ps = lesson_phrases(v)
        except Exception as e:  # noqa: BLE001
            log(f"{v}: {e}")
            continue
        phrases += ps
        man[v] = {"phrases": len(ps), "notes": sum(len(p["notes"]) for p in ps)}
        if i % 200 == 0:
            log(f"tabs {i}/{len(ids)} phrases {len(phrases)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(phrases))
    return man


def guitarset_phrases() -> list[dict]:
    from .tab_io import from_guitarset_jams
    out = []
    for j in sorted((GS_DIR / "annotation").glob("*.jams")):
        if j.stem[:2] not in GS_TRAIN_PLAYERS:
            continue
        ref = from_guitarset_jams(j)
        ns = [{"t": n["t"], "string": int(n["string"]), "fret": int(n["fret"]), "pitch": int(n["pitch"]),
               "dur": float(n["dur"]), "tech": None} for n in ref["notes"] if n.get("string") and n.get("fret") is not None]
        out.append({"src": "gs", "id": j.stem, "open_midi": dict(STD), "capo": 0, "notes": ns,
                    "dur": ref["meta"]["duration_s"]})
    return out


# --------------------------------------------------------------------------- procedural
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "pent_minor": [0, 3, 5, 7, 10],
          "pent_major": [0, 2, 4, 7, 9], "blues": [0, 3, 5, 6, 7, 10], "dorian": [0, 2, 3, 5, 7, 9, 10],
          "mixolydian": [0, 2, 4, 5, 7, 9, 10], "harm_minor": [0, 2, 3, 5, 7, 8, 11], "phrygian": [0, 1, 3, 5, 7, 8, 10]}
TUNINGS = {"standard": STD, "drop_d": {**STD, 6: 38}, "half_down": {s: p - 1 for s, p in STD.items()},
           "whole_down": {s: p - 2 for s, p in STD.items()}, "open_g": {1: 62, 2: 59, 3: 55, 4: 50, 5: 43, 6: 38},
           "open_d": {1: 62, 2: 57, 3: 54, 4: 50, 5: 45, 6: 38}, "dadgad": {1: 62, 2: 57, 3: 55, 4: 50, 5: 45, 6: 38},
           "drop_c": {1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 36}}
# chord shapes as frets per string 6..1 relative to a root fret (None = not played); 'r' = root string
SHAPES = {
    "E_major": [0, 2, 2, 1, 0, 0], "E_minor": [0, 2, 2, 0, 0, 0], "E_dom7": [0, 2, 0, 1, 0, 0], "E_min7": [0, 2, 0, 0, 0, 0],
    "A_major": [None, 0, 2, 2, 2, 0], "A_minor": [None, 0, 2, 2, 1, 0], "A_dom7": [None, 0, 2, 0, 2, 0],
    "A_maj7": [None, 0, 2, 1, 2, 0], "A_min7": [None, 0, 2, 0, 1, 0], "D_major": [None, None, 0, 2, 3, 2],
    "D_minor": [None, None, 0, 2, 3, 1], "power6": [0, 2, 2, None, None, None], "power5": [None, 0, 2, 2, None, None],
    "power4": [None, None, 0, 2, 2, None], "fifth6": [0, 2, None, None, None, None], "fifth5": [None, 0, 2, None, None, None],
    "triad_top": [None, None, None, 2, 3, 2], "triad_mid": [None, None, 2, 2, 2, None], "sus4_A": [None, 0, 2, 2, 3, 0],
}
OPEN_CHORDS = {"C": [None, 3, 2, 0, 1, 0], "G": [3, 2, 0, 0, 0, 3], "D": [None, None, 0, 2, 3, 2], "Em": [0, 2, 2, 0, 0, 0],
               "Am": [None, 0, 2, 2, 1, 0], "E": [0, 2, 2, 1, 0, 0], "A": [None, 0, 2, 2, 2, 0], "F": [1, 3, 3, 2, 1, 1],
               "Dm": [None, None, 0, 2, 3, 1], "Cadd9": [None, 3, 2, 0, 3, 3], "G7": [3, 2, 0, 0, 0, 1]}


def _grid(rng, n_beats):
    bpm = float(rng.uniform(55, 190))
    beat = 60.0 / bpm
    sub = int(rng.choice([1, 2, 2, 3, 4, 4]))
    swing = rng.uniform(0, 0.3) if sub == 2 and rng.random() < 0.3 else 0.0
    times = []
    for b in range(n_beats):
        for k in range(sub):
            t = (b + k / sub) * beat
            if sub == 2 and k == 1:
                t += swing * beat / 2
            times.append(t)
    return np.array(times), beat, sub


def _humanise(t, rng, sd):
    return max(0.0, t + rng.normal(0, sd))


def _box_positions(open_midi, root_pc, scale, lo_fret, span, rng, strings=(6, 5, 4, 3, 2, 1)):
    """(string, fret, pitch) of the scale's notes inside frets lo..lo+span, low to high."""
    pcs = {(root_pc + i) % 12 for i in scale}
    out = []
    for s in strings:
        for f in range(lo_fret, lo_fret + span + 1):
            p = open_midi[s] + f
            if p % 12 in pcs:
                out.append((s, f, p))
    out.sort(key=lambda x: (x[2], -x[0]))
    # one position per pitch (lowest string first, as in a box fingering)
    seen, res = set(), []
    for x in out:
        if x[2] not in seen:
            seen.add(x[2])
            res.append(x)
    return res


def procedural_phrase(rng: np.random.Generator, length_s: float = 7.0) -> dict:
    tname = str(rng.choice(list(TUNINGS), p=[0.55, 0.12, 0.1, 0.05, 0.04, 0.04, 0.05, 0.05]))
    open_midi = dict(TUNINGS[tname])
    capo = int(rng.choice([0] * 6 + [1, 2, 3, 4, 5, 7, 9])) if rng.random() < 0.5 else 0
    kind = str(rng.choice(["scale", "arpeggio", "strum", "fingerpick", "lick", "power_riff", "double_stops"],
                          p=[0.15, 0.13, 0.18, 0.12, 0.22, 0.12, 0.08]))
    n_beats = 64
    times, beat, sub = _grid(rng, n_beats)
    times = times[times < length_s]
    hum = rng.uniform(0.002, 0.015)
    root_pc = int(rng.integers(0, 12))
    scale = SCALES[str(rng.choice(list(SCALES)))]
    notes = []
    # where on the neck: favour 0-12 but cover up to 22 (frets 12+ are rare in lessons)
    lo = int(rng.choice([0, 1, 2, 3, 5, 7, 9, 10, 12, 12, 14, 15, 17])) if rng.random() < 0.85 else int(rng.integers(12, 19))
    lo = max(lo, capo)

    def add(t, s, f, tech=None, vel=None, dur=None):
        f = int(f)
        if f > 22 or f < capo:
            return
        notes.append({"t": round(_humanise(t, rng, hum), 4), "string": int(s), "fret": f, "pitch": open_midi[int(s)] + f,
                      "tech": tech, "vel": float(vel if vel is not None else np.clip(rng.normal(0.7, 0.12), 0.2, 1.0)),
                      **({"dur": dur} if dur is not None else {})})

    if kind == "scale":
        pos = _box_positions(open_midi, root_pc, scale, lo, int(rng.integers(3, 6)), rng)
        if rng.random() < 0.3:                      # along one string
            s = int(rng.integers(1, 7))
            pos = [(s, f, open_midi[s] + f) for f in range(lo, min(22, lo + 14)) if (open_midi[s] + f - root_pc) % 12 in {x % 12 for x in scale}]
        seq = pos + pos[::-1][1:] if rng.random() < 0.6 else pos
        for t, (s, f, p) in zip(times, seq * 4):
            if rng.random() < 0.08:
                continue
            add(t, s, f, tech=("hammer" if rng.random() < 0.08 else None))
    elif kind == "arpeggio":
        chord = [0, 4, 7] if rng.random() < 0.5 else [0, 3, 7]
        if rng.random() < 0.3:
            chord = chord + [10 if rng.random() < 0.5 else 11]
        pos = _box_positions(open_midi, root_pc, chord, lo, 4, rng)
        seq = pos + pos[::-1][1:-1]
        for t, (s, f, p) in zip(times, seq * 6):
            add(t, s, f, dur=float(rng.uniform(0.2, 1.5)) if rng.random() < 0.5 else None)
    elif kind in ("strum", "fingerpick"):
        prog = []
        for _ in range(4):
            if rng.random() < 0.4 and capo == 0 and tname == "standard":
                name = str(rng.choice(list(OPEN_CHORDS)))
                prog.append([(6 - i, f) for i, f in enumerate(OPEN_CHORDS[name]) if f is not None])
            else:
                shp = SHAPES[str(rng.choice(list(SHAPES)))]
                r = int(rng.integers(max(capo, 1 if rng.random() < 0.7 else 0), 18))
                prog.append([(6 - i, r + f) for i, f in enumerate(shp) if f is not None])
        bars = max(1, int(round(4 * beat * 1)))  # one chord per 4 beats
        for bi, t in enumerate(times):
            ch = prog[int(t / (4 * beat)) % len(prog)]
            if kind == "strum":
                pattern_hit = (bi % sub == 0) or rng.random() < 0.5
                if not pattern_hit:
                    continue
                k = len(ch)
                take = ch if rng.random() < 0.7 else ch[: max(2, k - int(rng.integers(0, 3)))] if bi % 2 == 0 else ch[-max(2, k - 2):]
                mute = rng.random() < 0.08
                for s, f in take:
                    add(t, s, f, tech="mute" if mute else None, dur=float(rng.uniform(0.15, 0.5)) if mute else None)
            else:
                s, f = ch[bi % len(ch)] if rng.random() < 0.8 else ch[int(rng.integers(len(ch)))]
                add(t, s, f)
                if bi % (2 * sub) == 0:
                    s2, f2 = ch[0]
                    if s2 != s:
                        add(t, s2, f2)        # bass + melody pinch
    elif kind == "lick":
        pos = _box_positions(open_midi, root_pc, scale, lo, int(rng.integers(3, 5)), rng)
        if len(pos) < 3:
            pos = [(1, lo, open_midi[1] + lo), (2, lo + 2, open_midi[2] + lo + 2), (3, lo + 2, open_midi[3] + lo + 2)]
        i = int(rng.integers(len(pos)))
        prev = None
        for t in times:
            if rng.random() < 0.15:
                continue
            i = int(np.clip(i + rng.choice([-2, -1, -1, 1, 1, 2, 0]), 0, len(pos) - 1))
            s, f, p = pos[i]
            tech = None
            if prev is not None and prev[0] == s and t - prev[2] < 0.3:
                tech = "hammer" if f > prev[1] else "pull" if f < prev[1] else None
                if rng.random() < 0.25 and abs(f - prev[1]) <= 5:
                    tech = "slide"
            if tech is None and rng.random() < 0.08:
                tech = "bend"
            elif tech is None and rng.random() < 0.08:
                tech = "vibrato"
            add(t, s, f, tech=tech)
            prev = (s, f, t)
    elif kind == "power_riff":
        s0 = int(rng.choice([6, 5, 4], p=[0.5, 0.35, 0.15]))
        roots = [int(rng.integers(max(capo, 0), 15)) for _ in range(4)]
        mute_p = rng.uniform(0, 0.6)
        for bi, t in enumerate(times):
            if rng.random() < 0.15:
                continue
            r = roots[(bi // max(1, sub)) % 4] if rng.random() < 0.8 else int(rng.integers(max(capo, 0), 17))
            mute = rng.random() < mute_p
            d = float(rng.uniform(0.08, 0.2)) if mute else None
            add(t, s0, r, tech="mute" if mute else None, dur=d)
            if not mute or rng.random() < 0.7:
                add(t, s0 - 1, r + 2, tech="mute" if mute else None, dur=d)
                if rng.random() < 0.4 and s0 - 2 >= 1:
                    add(t, s0 - 2, r + 2 + (1 if s0 - 2 == 2 else 0) * 0 + 0, tech="mute" if mute else None, dur=d)
    else:  # double stops
        pairs = [(1, 2, 0, 0), (2, 3, 0, 1), (3, 4, 0, 0), (1, 2, 1, 0), (2, 3, 1, 2)]
        for t in times:
            if rng.random() < 0.2:
                continue
            a, b, da, db = pairs[int(rng.integers(len(pairs)))]
            f = int(rng.integers(max(capo, 1), 20))
            add(t, a, f + da)
            add(t, b, f + db)
    # one note per string at a time: a later onset on the same string cuts the earlier one (render does that)
    notes.sort(key=lambda n: (n["t"], -n["string"]))
    notes = [n for n in notes if n["t"] < length_s]
    return {"src": "proc", "id": f"proc_{kind}", "kind": kind, "tuning": tname, "open_midi": open_midi, "capo": capo,
            "notes": notes, "dur": length_s}
