import json
from pathlib import Path

import jsonschema

from tutortab import fret_to_midi

ROOT = Path(__file__).resolve().parents[1]


def test_fret_to_midi_proposal_example():
    # Proposal: B string fret 3 = D4 (MIDI 62)
    assert fret_to_midi(2, 3) == 62
    assert fret_to_midi(6, 0) == 40


def test_schema_accepts_proposal_example():
    schema = json.loads((ROOT / "schema/event.schema.json").read_text())
    event = {
        "video_id": "abc123", "event_id": "abc123-e0002",
        "utterance_start": 102.1, "utterance_end": 105.0,
        "text": "and then same thing but up two",
        "string": 2, "fret": 5, "finger": None, "technique": "slide",
        "reference": {"kind": "relative", "antecedent": "abc123-e0001"},
        "played_time": 104.4, "source": "gold",
    }
    jsonschema.validate(event, schema)
