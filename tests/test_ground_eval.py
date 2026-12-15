import json
from pathlib import Path

import jsonschema

from tutortab.evaluate import evaluate
from tutortab.ground import Note, chord_pitch_classes, ground_events
from tutortab.rules import enrich, extract

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schema/event.schema.json").read_text())


def words(s, t0=10.0, dt=0.4):
    return [(t0 + dt * i, w) for i, w in enumerate(s.split())]


def test_grounding_picks_capo_reading_that_is_played():
    # capo 2: "third fret of the B" -> capo-relative fret 5 (E4=64) vs absolute fret 3 (D4=62)
    w = words("capo on the second fret . third fret of the B string")
    evs = enrich(extract(w, "v"), w)
    ev = [e for e in evs if e["fret"] == 3]
    notes = [Note(16.0, 16.6, 64, 80),          # played after speaking: E4 -> capo-relative
             Note(30.0, 30.5, 62, 80)]          # D4 much later
    g = ground_events(ev, notes)[0]
    assert g["verified"] and g["grounded"]["fret_abs"] == 5 and g["played_time"] == 16.0
    jsonschema.validate(g, SCHEMA)


def test_unmatched_event_is_unverified():
    w = words("fifth fret of the G string")
    ev = enrich(extract(w, "v"), w)
    g = ground_events(ev, [Note(11.0, 11.5, 40, 90)])[0]
    assert g["verified"] is False and g["played_time"] is None


def test_chord_check():
    assert chord_pitch_classes("Am7") == {9, 0, 4, 7}
    w = words("now an A minor chord")
    ev = enrich(extract(w, "v"), w)
    notes = [Note(12.0, 13.0, 45, 70), Note(12.05, 13.0, 52, 70), Note(12.1, 13.0, 57, 70), Note(12.1, 13.0, 60, 70)]
    g = ground_events(ev, notes)[0]
    assert g["verified"] and g["grounded"]["chord_share"] == 1.0


def test_evaluate_metrics():
    gold = {"v": [
        {"utterance_start": 10, "utterance_end": 12, "string": 2, "fret": 3, "played_time": 13.0, "reference": {"kind": "explicit"}},
        {"utterance_start": 20, "utterance_end": 22, "string": 3, "fret": 5, "played_time": 23.0, "reference": {"kind": "relative"}},
    ]}
    pred = {"v": [
        {"utterance_start": 10.2, "utterance_end": 12, "string": 2, "fret": 3, "played_time": 13.1, "verified": True},
        {"utterance_start": 20.1, "utterance_end": 22, "string": 3, "fret": 7, "played_time": 25.0, "verified": False},
        {"utterance_start": 40, "utterance_end": 41, "string": 1, "fret": 1},
    ]}
    r = evaluate(gold, pred)
    assert r["extraction"] == {"precision": 0.333, "recall": 0.5, "f1": 0.4, "tp": 1, "pred": 3, "gold": 2}
    assert r["by_mention_type"]["relative"]["recall"] == 0.0
    assert r["grounding"]["within_250ms"] == 0.5 and r["grounding"]["within_1s"] == 0.5
    assert r["pitch_filter"]["precision_of_verified"] == 1.0
