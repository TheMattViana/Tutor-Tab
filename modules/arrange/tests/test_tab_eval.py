"""Hand-computed cases for the tab evaluation harness (tutortab.tab_eval / tab_io / tab_predict)."""
import json
import math

import pytest

from tutortab import tab_eval as te
from tutortab import tab_io
from tutortab.tab_predict import LowestFret, NearestPrevious


def N(t, pitch, string=None, fret=None, dur=None):
    return {"t": t, "pitch": pitch, "string": string, "fret": fret, "dur": dur}


def P(t, string, fret, dur=None):
    return N(t, te.OPEN_MIDI[string] + fret, string, fret, dur)


# ------------------------------------------------------------------ wilson / prop
def test_wilson_known_values():
    lo, hi = te.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = te.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    assert te.wilson(0, 0) is None
    p = te.prop(3, 4)
    assert p["k"] == 3 and p["n"] == 4 and p["p"] == 0.75 and p["ci95"][0] < 0.75 < p["ci95"][1]


# ------------------------------------------------------------------ matching
def test_match_one_to_one_and_tolerance():
    ref = [N(1.00, 60), N(1.02, 60), N(2.0, 62)]
    pred = [N(1.01, 60), N(2.06, 62), N(5.0, 64)]
    pairs = te.match_notes(ref, pred, 0.05)
    assert pairs == [(0, 0)]            # one pred cannot match two refs; 2.06 is 60 ms away
    assert te.match_notes(ref, pred, 0.1) == [(0, 0), (2, 1)]


def test_match_maximum_cardinality():
    # a greedy "closest first" would pair r1-p0 (10 ms) and leave r0 unmatched; the sweep finds 2 pairs
    ref = [N(1.00, 60), N(1.06, 60)]
    pred = [N(1.05, 60), N(1.10, 60)]
    assert len(te.match_notes(ref, pred, 0.05)) == 2


def test_match_requires_same_pitch_and_key():
    ref = [P(1.0, 2, 1)]                      # C4 on B string
    pred = [P(1.0, 3, 5)]                     # C4 on G string
    assert te.match_notes(ref, pred, 0.05) == [(0, 0)]
    key = lambda n: (n["pitch"], n["string"], n["fret"])  # noqa: E731
    assert te.match_notes(ref, pred, 0.05, key=key) == []


def test_match_with_offset():
    ref = [N(1.0, 60), N(2.0, 62)]
    pred = [N(1.3, 60), N(2.3, 62)]
    assert te.match_notes(ref, pred, 0.05) == []
    assert te.match_notes(ref, pred, 0.05, offset=0.3) == [(0, 0), (1, 1)]


# ------------------------------------------------------------------ offset estimation
def test_estimate_offset_recovers_constant_shift():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 60, 64]
    ref = [N(1.0 + 0.5 * i, p) for i, p in enumerate(pitches)]
    pred = [N(n["t"] + 0.237, n["pitch"]) for n in ref] + [N(3.3, 50), N(7.7, 81)]
    est = te.estimate_offset(ref, pred)
    assert est["offset_s"] == pytest.approx(0.237, abs=0.005)
    assert est["matched_at_0"] == 0 and est["matched_at_offset"] == 10


def test_estimate_offset_zero_when_aligned_and_never_worse():
    ref = [N(1.0, 60), N(2.0, 62), N(3.0, 64)]
    est = te.estimate_offset(ref, [dict(n) for n in ref])
    assert est["offset_s"] == 0.0 and est["matched_at_offset"] == 3
    assert te.estimate_offset(ref, [])["offset_s"] == 0.0


# ------------------------------------------------------------------ note detection / sparse handling
def test_note_detection_dense_reference():
    ref = te.make_tab([N(1.0, 60), N(2.0, 62), N(3.0, 64), N(4.0, 65)], full_spans=[[0.5, 4.5]], sparse=False)
    pred = te.make_tab([N(1.01, 60), N(2.04, 62), N(3.08, 64), N(4.0, 53), N(4.2, 70), N(9.0, 72)])
    nd = te.note_detection(ref, pred, 0.0)
    b50, b100 = nd["by_tol"]["50ms"], nd["by_tol"]["100ms"]
    assert b50["recall"]["k"] == 2 and b50["recall"]["n"] == 4
    # 9.0 s note is outside the labeled span -> not counted in precision
    assert b50["precision"]["k"] == 2 and b50["precision"]["n"] == 5
    assert b50["f1_in_spans"] == pytest.approx(2 * 0.4 * 0.5 / 0.9, abs=1e-4)
    assert b100["recall"]["k"] == 3
    assert b50["octave_errors"]["count"] == 1 and b50["octave_errors"]["pred_octave_low"] == 1  # 65 vs 53


def test_note_detection_sparse_reference_skips_precision():
    ref = te.make_tab([N(1.0, 60)], sparse=True, pitch_from_detector=True)
    pred = te.make_tab([N(1.0, 60), N(1.5, 62), N(2.0, 64)])
    nd = te.note_detection(ref, pred, 0.0)
    assert nd["by_tol"]["50ms"]["precision"] is None
    assert "sparse" in nd["computed_over"]["precision"]
    assert "circular" in nd["warning"]
    assert nd["by_tol"]["50ms"]["recall"]["p"] == 1.0


def test_spans_are_in_reference_time_under_offset():
    ref = te.make_tab([N(1.0, 60)], full_spans=[[0.9, 1.1]], sparse=False)
    pred = te.make_tab([N(1.5, 60), N(1.0, 70)])   # audio is 0.5 s later than the reference
    nd = te.note_detection(ref, pred, 0.5)
    assert nd["by_tol"]["50ms"]["precision"]["n"] == 1 and nd["by_tol"]["50ms"]["precision"]["k"] == 1


# ------------------------------------------------------------------ position / end to end
def test_position_and_end_to_end():
    ref = te.make_tab([P(1.0, 2, 1), P(2.0, 3, 7), P(3.0, 1, 5), N(4.0, 60)], full_spans=[[0, 5]], sparse=False)
    pred = te.make_tab([P(1.0, 2, 1),            # exact
                        P(2.0, 2, 3),            # same pitch (D4), other string, fret 3 vs 7
                        P(3.02, 2, 10),          # A4 on B string 10 vs high E 5: off by 5
                        P(4.0, 2, 1)])           # matches the position-less reference note by pitch
    pairs = te.match_notes(ref["notes"], pred["notes"], 0.05)
    pos = te.position_accuracy(ref["notes"], pred["notes"], pairs)
    assert pos["exact"]["k"] == 1 and pos["exact"]["n"] == 3
    assert pos["same_string"]["k"] == 1
    assert pos["fret_within_2"]["k"] == 1
    e2e = te.end_to_end(ref, pred, 0.0)
    assert e2e["recall"]["k"] == 1 and e2e["recall"]["n"] == 3
    assert e2e["precision"]["k"] == 1 and e2e["precision"]["n"] == 4


def test_end_to_end_sparse_has_no_precision():
    ref = te.make_tab([P(1.0, 2, 1)], sparse=True)
    pred = te.make_tab([P(1.0, 2, 1), P(1.5, 3, 2)])
    e2e = te.end_to_end(ref, pred, 0.0)
    assert e2e["recall"]["p"] == 1.0 and e2e["precision"] is None


# ------------------------------------------------------------------ chords
def test_parse_chord():
    assert te.parse_chord("Am7") == (9, "min7")
    assert te.parse_chord("C") == (0, "maj")
    assert te.parse_chord("Bbmaj7") == (10, "maj7")
    assert te.parse_chord("F#m") == (6, "min")
    assert te.parse_chord("G/B") == (7, "maj")
    assert te.parse_chord("D#:maj") == (3, "maj")
    assert te.parse_chord("A:min7") == (9, "min7")
    assert te.parse_chord("Esus4") == (4, "sus4")
    assert te.parse_chord("E5") == (4, "5")
    assert te.parse_chord("N") is None


def test_chord_accuracy_time_weighted():
    ref = [{"t": 0, "t_end": 4, "name": "C"}, {"t": 4, "t_end": 8, "name": "Am"}]
    pred = [{"t": 0, "t_end": 2, "name": "C"}, {"t": 2, "t_end": 4, "name": "Cmaj7"},
            {"t": 4, "t_end": 6, "name": "Am"}]                      # 6-8 s: no prediction -> wrong
    c = te.chord_accuracy(ref, pred)
    assert c["seconds"] == 8.0
    assert c["root"] == pytest.approx(6 / 8)
    assert c["root_quality"] == pytest.approx(4 / 8)
    assert te.chord_accuracy(ref, []) is None


# ------------------------------------------------------------------ playability
def test_playability_measures():
    notes = [
        P(0.00, 6, 3), P(0.01, 5, 2), P(0.02, 4, 0),     # G chord-ish, span 1, position 2
        P(0.10, 1, 9),                                   # 100 ms later: hand at 9 -> jump of 7 within 150 ms
        P(1.00, 2, 5), P(1.02, 2, 7),                    # two notes on one string within 50 ms: impossible
        P(3.00, 3, 5),                                   # 1.98 s gap (playing time), position 5
    ]
    pl = te.playability(te.make_tab(notes))
    assert pl["n_notes"] == 7 and pl["fretted_notes"] == 6
    # window from 0.00: frets {3,2,9} -> span 7; from 0.01: {2,9} -> 7; from 0.02: {9} -> 0; 0.10: 0;
    # 1.00: {5,7} -> 2; 1.02: 0; 3.00: 0
    assert pl["fret_span"]["max"] == 7
    assert pl["fret_span"]["share_gt4"]["k"] == 2
    assert pl["impossible_same_string"]["k"] == 1
    # events: [0.00..0.02] pos 2, [0.10] pos 9 (shift, hard jump: 0.08 s after 0.02), [1.00,1.02] pos 5 (shift),
    # [3.00] pos 5 (no shift)
    assert pl["position_shifts"]["count"] == 2
    assert pl["hard_jump_notes"]["k"] == 1
    # playing time: 0.10-0.02 + 1.00-0.10 + min(3.00-1.02, 2.0) = 0.08 + 0.90 + 1.98
    assert pl["position_shifts"]["playing_time_s"] == pytest.approx(2.96, abs=1e-6)
    assert pl["position_shifts"]["per_second"] == pytest.approx(2 / 2.96, abs=1e-4)


def test_playability_sounding_notes_extend_window():
    notes = [P(0.0, 6, 1, dur=1.0), P(0.5, 1, 12)]
    assert te.playability(te.make_tab(notes))["fret_span"]["max"] == 11
    notes = [P(0.0, 6, 1, dur=0.2), P(0.5, 1, 12)]
    assert te.playability(te.make_tab(notes))["fret_span"]["max"] == 0


def test_playability_open_strings_do_not_move_hand():
    notes = [P(0.0, 3, 7), P(0.3, 1, 0), P(0.6, 3, 9)]
    pl = te.playability(te.make_tab(notes))
    assert pl["position_shifts"]["count"] == 0 and pl["fret_span"]["max"] == 0


# ------------------------------------------------------------------ evaluate / pool
def test_evaluate_end_to_end_with_offset():
    ref = te.make_tab([P(1.0, 2, 1), P(1.5, 3, 2), P(2.0, 1, 3)], full_spans=[[0.9, 2.1]], sparse=False,
                      chords=[{"t": 0.9, "t_end": 2.1, "name": "C"}])
    pred = te.make_tab([P(1.2, 2, 1), P(1.7, 3, 2), P(2.2, 2, 8)], chords=[{"t": 1.1, "t_end": 2.3, "name": "C"}])
    r = te.evaluate(ref, pred)
    assert r["offset"]["offset_s"] == pytest.approx(0.2, abs=0.006)
    assert r["note_detection"]["by_tol"]["50ms"]["recall"]["k"] == 3
    assert r["end_to_end"]["recall"]["k"] == 2
    assert r["chords"]["root"] == pytest.approx(1.0)
    pooled = te.pool([r, r])
    assert pooled["e2e_recall"]["k"] == 4 and pooled["e2e_recall"]["n"] == 6


def test_runs_to_spans():
    assert te.runs_to_spans([1.0, 1.5, 5.0, 5.4], 2.0, pad=0.1) == [[0.9, 1.6], [4.9, 5.5]]


# ------------------------------------------------------------------ loaders
def test_screen_labels_loader(tmp_path):
    rows = [
        {"t": 0.0, "t_end": 30.0, "kind": "mode", "mode": "lesson"},
        {"t": 30.0, "t_end": 60.0, "kind": "mode", "mode": "playthrough"},
        {"t": 10.0, "t_end": 14.0, "kind": "chord", "name": "Am"},
        {"t": 10.0, "kind": "tab_note", "string": 2, "fret": 1, "panel": 0, "x": 1},
        {"t": 10.01, "kind": "tab_note", "string": 2, "fret": 1, "panel": 0, "x": 1},   # duplicate
        {"t": 11.0, "kind": "tab_note", "string": 3, "fret": 2, "panel": 0, "x": 2},
        {"t": 31.0, "kind": "tab_note", "string": 1, "fret": 0, "panel": 1, "x": 1},
        {"t": 2.0, "kind": "section", "t_end": 9.0, "text": "INTRO"},
    ]
    f = tmp_path / "abc.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tab = tab_io.from_screen_labels(f)
    assert [n["pitch"] for n in tab["notes"]] == [60, 57, 64]
    assert tab["full_spans"] == [[9.9, 11.1], [30.9, 31.1]]
    assert tab["chords"][0]["name"] == "Am" and not tab["sparse"]
    capo = tab_io.from_screen_labels(f, capo=2)
    assert capo["notes"][0]["fret"] == 3 and capo["notes"][0]["pitch"] == 62
    play = tab_io.from_screen_labels(f, span_modes={"playthrough"})
    assert play["full_spans"] == [[30.9, 31.1]]


def test_video_labels_loader(tmp_path):
    rows = [{"video_id": "v", "time": 1.0, "midi": 50, "string": 4, "fret": 0, "confidence": 0.9, "keep": True, "duration": 0.2},
            {"video_id": "v", "time": 2.0, "midi": 52, "string": None, "fret": None, "confidence": 0.0, "keep": False}]
    f = tmp_path / "v.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tab = tab_io.from_video_labels(f)
    assert len(tab["notes"]) == 1 and tab["sparse"] and tab["pitch_from_detector"]


def test_guitarset_loader(tmp_path):
    j = {"file_metadata": {"duration": 3.0}, "annotations": [
        {"namespace": "note_midi", "annotation_metadata": {"data_source": "0"},
         "data": [{"time": 0.5, "duration": 0.4, "value": 43.1, "confidence": None}]},
        {"namespace": "note_midi", "annotation_metadata": {"data_source": "5"},
         "data": [{"time": 1.0, "duration": 0.4, "value": 66.9, "confidence": None}]},
        {"namespace": "chord", "annotation_metadata": {}, "data": [{"time": 0, "duration": 3, "value": "G:maj"}]},
        {"namespace": "chord", "annotation_metadata": {}, "data": [{"time": 0, "duration": 3, "value": "G:7"}]},
    ]}
    f = tmp_path / "x.jams"
    f.write_text(json.dumps(j))
    tab = tab_io.from_guitarset_jams(f)
    assert [(n["string"], n["fret"], n["pitch"]) for n in tab["notes"]] == [(6, 3, 43), (1, 3, 67)]
    assert tab["chords"][0]["name"] == "G:7" and tab["full_spans"] == [[0.0, 3.0]]


# ------------------------------------------------------------------ trivial position baselines
def test_lowest_fret_and_nearest_previous():
    notes = [{"t": 0.0, "pitch": 69}, {"t": 0.3, "pitch": 71}, {"t": 0.6, "pitch": 40}, {"t": 0.9, "pitch": 30}]
    lf = LowestFret().predict(notes)
    assert [(n["string"], n["fret"]) for n in lf["notes"]] == [(1, 5), (1, 7), (6, 0), (None, None)]
    # D4 -> lowest fret (2,3); D5 options (1,10),(2,15),(3,19): nearest to 3 is (1,10);
    # A4 options (1,5),(2,10),(3,14),(4,19): nearest to 10 is (2,10) (lowest fret would say (1,5))
    notes = [{"t": 0.0, "pitch": 62}, {"t": 0.2, "pitch": 74}, {"t": 0.4, "pitch": 69}]
    got = [(n["string"], n["fret"]) for n in NearestPrevious().predict(notes)["notes"]]
    assert got == [(2, 3), (1, 10), (2, 10)]
    # after a pause longer than 2 s the hand resets to the lowest fret
    notes = [{"t": 0.0, "pitch": 74}, {"t": 5.0, "pitch": 69}]
    got = [(n["string"], n["fret"]) for n in NearestPrevious().predict(notes)["notes"]]
    assert got == [(1, 10), (1, 5)]
    # open strings cost 2 frets: from hand 3, E4 open (1,0) beats (2,5) (distance 2 vs 2 -> lower fret wins)
    notes = [{"t": 0.0, "pitch": 62}, {"t": 0.2, "pitch": 64}]
    got = [(n["string"], n["fret"]) for n in NearestPrevious().predict(notes)["notes"]]
    assert got == [(2, 3), (1, 0)]


def test_rq3_loader_drops_duplicate_groundings(tmp_path):
    rows = [{"video_id": "v", "time": 1.0, "midi": 60, "string": 2, "fret": 1, "capo": 0, "tuning": "standard"},
            {"video_id": "v", "time": 1.0, "midi": 60, "string": 2, "fret": 1, "capo": 0, "tuning": "standard"},
            {"video_id": "v", "time": 2.0, "midi": 62, "string": 2, "fret": 3, "capo": 0, "tuning": "standard"},
            {"video_id": "w", "time": 2.0, "midi": 62, "string": 2, "fret": 3, "capo": 0, "tuning": "standard"}]
    f = tmp_path / "rq3.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tab = tab_io.from_rq3_notes(f, "v")
    assert len(tab["notes"]) == 2 and tab["meta"]["duplicates_dropped"] == 1 and tab["sparse"]


def test_split_file_rules():
    """The frozen split keeps its promises: no song on two sides, RQ3 test lessons and Erik Eklund are test."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    s = json.loads((root / "data/eval/split.json").read_text())
    sides = {}
    for v, x in s["videos"].items():
        sides.setdefault(x["song"], set()).add(x["side"])
    assert all(len(v) == 1 for v in sides.values())
    rq3 = {json.loads(l)["video_id"] for l in (root / "results/rq3-test-notes.jsonl").read_text().splitlines() if l.strip()}
    assert all(s["videos"][v]["side"] == "test" for v in rq3)
    assert all(x["side"] == "test" for x in s["videos"].values() if x["source"] == "ee")
    assert set(s["test"]) | set(s["dev"]) | set(s["train"]) == set(s["videos"])
    assert not (set(s["test"]) & set(s["train"]))
