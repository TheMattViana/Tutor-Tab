import json
from pathlib import Path

import jsonschema

from tutortab.context import context_at, extract_context
from tutortab.pitch import candidates
from tutortab.rules import enrich, extract

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schema/event.schema.json").read_text())


def words(s, t0=0.0, dt=0.5):
    return [(t0 + dt * i, w) for i, w in enumerate(s.split())]


def test_capo_and_tuning_context_change_over_time():
    w = words("tune down a half step and put the capo on the second fret " + "la " * 100 +
              "now take the capo off for the solo")
    ctx = extract_context(w)
    assert context_at(ctx, 10) == {"capo": 2, "tuning": "half_step_down"}
    assert context_at(ctx, 1000)["capo"] == 0


def test_capo_said_shortly_after_playing_counts():
    ctx = extract_context(words("la la la capo on 2 for this one", t0=20))
    assert context_at(ctx, 5)["capo"] == 2


def test_open_g_string_is_not_open_g_tuning():
    assert extract_context(words("play the open G string")) == []
    assert extract_context(words("this is in open G tuning"))[0]["tuning"] == "open_g"


def test_capo_relative_and_absolute_readings():
    c = candidates({"string": 2, "string_form": "named", "fret": 3}, {"capo": 2, "tuning": "standard"})
    by = {(x["fret_abs"]): x for x in c}
    assert by[5]["midi"] == 64 and by[5]["prior"] > by[3]["prior"]   # capo-relative preferred
    assert by[3]["midi"] == 62                                        # absolute kept as an option


def test_unknown_tuning_and_ordinal_strings_expand():
    c = candidates({"string": 1, "string_form": "ordinal", "fret": 0}, {"capo": 0, "tuning": None})
    midis = {x["midi"] for x in c}
    assert {64, 63, 40, 39} <= midis   # high/low E x standard/half-step-down
    assert c[0]["midi"] == 64          # most likely: high E, standard


def test_open_with_capo_is_capo_fret():
    c = candidates({"string": 5, "string_form": "named", "fret": 0}, {"capo": 3, "tuning": "standard"})
    assert [x["midi"] for x in c] == [48]


def test_enriched_rule_events_are_schema_valid():
    w = words("capo on the second fret. third fret of the B string, then the second string open, then fret 5 of the E")
    evs = enrich(extract(w, "v"), w)
    for e in evs:
        jsonschema.validate(e, SCHEMA)
    b3 = next(e for e in evs if e["string"] == 2 and e["fret"] == 3)
    assert b3["context"]["capo"] == 2 and b3["candidates"][0]["midi"] == 64
