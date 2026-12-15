"""Loaders that turn this project's label files (and GuitarSet JAMS) into harness tabs (see tab_eval).

Standard library only. Every loader records what the reference is and how complete it is:
- `sparse`: only some played notes are labeled (precision cannot be computed);
- `full_spans`: time spans where every played note is labeled (precision is computed inside);
- `pitch_from_detector`: reference onsets/pitches were themselves taken from Basic Pitch, so note
  detection against it is circular (only the position step can be scored honestly).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .tab_eval import OPEN_MIDI, TUNINGS, make_tab, runs_to_spans

SCREEN_RUN_GAP_S = 2.0   # tab notes closer than this belong to one fully labeled run
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def is_video_file(path) -> bool:
    """True for a per-video file named `<youtube_id>.<ext>` (11 characters from A-Z a-z 0-9 _ -). Hidden files and
    helper files (`_summary.jsonl`, `_ids_used.json`, `download_failures.jsonl`) are False. YouTube ids may start
    with '_' or '-', so a leading '_' alone must not skip a file (old bug: `_VN10TO6IJA` was dropped)."""
    name = Path(path).name
    return not name.startswith(".") and bool(VIDEO_ID_RE.match(name.split(".")[0]))


def _jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def dedupe(notes: list[dict]) -> tuple[list[dict], int]:
    """Drop exact repeats (same onset, pitch, string, fret): one played note labeled twice (e.g. two spoken
    mentions grounded to the same onset)."""
    seen, out = set(), []
    for n in notes:
        k = (round(n["t"], 4), n["pitch"], n.get("string"), n.get("fret"))
        if k not in seen:
            seen.add(k)
            out.append(n)
    return out, len(notes) - len(out)


def save_tab(tab: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(tab, indent=1))


def load_tab(path) -> dict:
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- references
def from_screen_labels(path, *, video_id: str | None = None, capo: int | None = None, tuning: str = "standard",
                       run_gap: float = SCREEN_RUN_GAP_S, span_modes: set[str] | None = None) -> dict:
    """`data/screen_labels/<id>.jsonl` (on-screen tab reader): tab_note {t, string, fret}, chord {t, t_end, name},
    mode {t, t_end, mode}, optional capo {t, capo}.

    Frets on screen are taken as capo-relative when a capo is known (file `capo` event or the `capo`
    argument): fret from the nut = fret + capo. Duplicate notes (same string and fret within 30 ms) are
    dropped. Fully labeled spans = runs of tab notes with gaps <= `run_gap`; with `span_modes`, only the
    parts of runs that fall in those `mode` spans (e.g. {"playthrough"}).
    """
    rows = _jsonl(path)
    vid = video_id or Path(path).name.split(".")[0]
    if capo is None:
        caps = [r.get("capo") for r in rows if r.get("kind") == "capo" and r.get("capo") is not None]
        capo = int(caps[0]) if caps else 0
    open_ = TUNINGS.get(tuning, OPEN_MIDI)
    notes = []
    last = {}
    for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
        s, f = r.get("string"), r.get("fret")
        if s is None or f is None or int(s) not in open_:
            continue
        k = (int(s), int(f))
        if k in last and r["t"] - last[k] <= 0.03:
            continue
        last[k] = r["t"]
        fa = int(f) + capo
        notes.append({"t": float(r["t"]), "pitch": open_[int(s)] + fa, "string": int(s), "fret": fa, "dur": None,
                      **({"technique": r["technique"]} if r.get("technique") else {})})
    chords = [{"t": float(r["t"]), "t_end": float(r["t_end"]), "name": r.get("name")}
              for r in rows if r.get("kind") == "chord" and r.get("t_end") is not None]
    spans = runs_to_spans([n["t"] for n in notes], run_gap) if notes else []
    if span_modes:
        ms = [(r["t"], r["t_end"]) for r in rows if r.get("kind") == "mode" and r.get("mode") in span_modes]
        spans = [[max(a, c), min(b, d)] for a, b in spans for c, d in ms if min(b, d) > max(a, c)]
    sections = [{"t": r["t"], "t_end": r.get("t_end"), "text": r.get("text")} for r in rows if r.get("kind") == "section"]
    modes = [{"t": r["t"], "t_end": r.get("t_end"), "mode": r.get("mode")} for r in rows if r.get("kind") == "mode"]
    return make_tab(notes, chords, video_id=vid, source="screen_labels", full_spans=spans, sparse=False,
                    pitch_from_detector=False,
                    meta={"capo": capo, "tuning": tuning, "run_gap_s": run_gap, "sections": sections, "modes": modes,
                          "span_modes": sorted(span_modes) if span_modes else None})


def from_video_labels(path, *, keep_only: bool = True) -> dict:
    """`data/video_labels/<id>.jsonl` (local video labeler on Basic Pitch onsets): rows the labeler kept."""
    rows = _jsonl(path)
    vid = rows[0]["video_id"] if rows else Path(path).stem
    notes = [{"t": float(r["time"]), "pitch": int(r["midi"]), "string": int(r["string"]), "fret": int(r["fret"]),
              "dur": r.get("duration"), "confidence": r.get("confidence")}
             for r in rows if r.get("string") is not None and (r.get("keep") or not keep_only)]
    notes, dup = dedupe(notes)
    return make_tab(notes, video_id=vid, source="video_labels" + ("(keep)" if keep_only else "(all)"),
                    full_spans=None, sparse=True, pitch_from_detector=True,
                    meta={"rows": len(rows), "duplicates_dropped": dup,
                          "note": "onsets and pitches are Basic Pitch notes; positions from video"})


def from_rq3_notes(path, video_id: str) -> dict:
    """`results/rq3-test-notes.jsonl`: the 266 held-out notes (grounded spoken positions)."""
    rows = [r for r in _jsonl(path) if r["video_id"] == video_id]
    notes = [{"t": float(r["time"]), "pitch": int(r["midi"]), "string": int(r["string"]), "fret": int(r["fret"]),
              "dur": None, "event_id": r.get("event_id")} for r in rows]
    notes, dup = dedupe(notes)
    caps = {(r.get("capo", 0), r.get("tuning", "standard")) for r in rows}
    return make_tab(notes, video_id=video_id, source="rq3-test-notes", full_spans=None, sparse=True,
                    pitch_from_detector=True, meta={"hypotheses": sorted(map(list, caps)), "rows": len(rows),
                                                    "duplicates_dropped": dup})


def from_silver(path, video_id: str) -> dict:
    """`data/silver/<system>.jsonl`: spoken positions verified by the pitch check (training labels)."""
    rows = [r for r in _jsonl(path) if r["video_id"] == video_id]
    notes = [{"t": float(r["time"]), "pitch": int(r["midi"]), "string": int(r["string"]), "fret": int(r["fret"]),
              "dur": None} for r in rows if r.get("string") is not None and r.get("fret") is not None]
    notes, dup = dedupe(notes)
    return make_tab(notes, video_id=video_id, source="silver", full_spans=None, sparse=True, pitch_from_detector=True,
                    meta={"duplicates_dropped": dup})


def from_reference(path, notes_csv) -> dict:
    """`annotations/reference/<id>.jsonl` (Opus reference labels, untimed): grounded on Basic Pitch notes
    with the same rule as the pipeline (tutortab.ground); only verified note events are kept."""
    from .ground import ground_events, load_notes
    rows = _jsonl(path)
    vid = rows[0]["video_id"] if rows else Path(path).stem
    g = ground_events(rows, load_notes(Path(notes_csv)))
    notes = []
    for e in g:
        gg = e.get("grounded") or {}
        if e.get("verified") and "string" in gg and e.get("fret") is not None:
            notes.append({"t": float(e["played_time"]), "pitch": int(gg["midi"]), "string": int(gg["string"]),
                          "fret": int(gg["fret_abs"]), "dur": None, "event_id": e.get("event_id")})
    notes, dup = dedupe(notes)
    return make_tab(notes, video_id=vid, source="reference(grounded)", full_spans=None, sparse=True,
                    pitch_from_detector=True, meta={"events": len(rows), "duplicates_dropped": dup})


# --------------------------------------------------------------------------- predictions / detector output
def notes_from_basic_pitch_csv(path) -> list[dict]:
    """Basic Pitch note-events CSV -> [{t, pitch, dur, velocity}] (no positions)."""
    out = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                t0, t1, p, v = float(row[0]), float(row[1]), int(float(row[2])), float(row[3])
            except (ValueError, IndexError):
                continue
            out.append({"t": t0, "pitch": p, "dur": round(t1 - t0, 4), "velocity": v})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


# --------------------------------------------------------------------------- GuitarSet (JAMS = JSON)
GS_STRING_OF_SOURCE = {0: 6, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}   # data_source 0 = low E


def from_guitarset_jams(path, chord_kind: str = "performed") -> dict:
    """GuitarSet annotation (.jams): per-string note_midi annotations -> notes with exact string/fret;
    chord annotations (Harte syntax; GuitarSet stores an 'instructed' and a 'performed' one).
    Every note played is annotated (hexaphonic pickup), so the whole file is one fully labeled span."""
    j = json.loads(Path(path).read_text())
    notes = []
    chords_by = []
    for a in j["annotations"]:
        ns = a.get("namespace")
        src = a.get("annotation_metadata", {}).get("data_source")
        if ns == "note_midi":
            s = GS_STRING_OF_SOURCE[int(src)]
            for d in a["data"]:
                p = int(round(float(d["value"])))
                fret = p - OPEN_MIDI[s]
                notes.append({"t": float(d["time"]), "pitch": p, "string": s, "fret": fret,
                              "dur": float(d["duration"]), "midi_float": float(d["value"])})
        elif ns == "chord":
            chords_by.append([{"t": float(d["time"]), "t_end": float(d["time"]) + float(d["duration"]),
                               "name": d["value"]} for d in a["data"]])
    dur = float(j.get("file_metadata", {}).get("duration") or (max((n["t"] + n["dur"] for n in notes), default=0)))
    # GuitarSet lists the instructed chords first, then the performed chords
    chords = []
    if chords_by:
        chords = chords_by[-1] if chord_kind == "performed" and len(chords_by) > 1 else chords_by[0]
    vid = Path(path).stem
    return make_tab(notes, chords, video_id=vid, source="guitarset", full_spans=[[0.0, dur]], sparse=False,
                    pitch_from_detector=False, meta={"duration_s": dur, "chords": chord_kind,
                                                     "negative_frets": sum(n["fret"] < 0 for n in notes)})
