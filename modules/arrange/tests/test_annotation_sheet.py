import importlib.util
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sheet", ROOT / "scripts/annotation_sheet.py")
sheet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sheet)
SCHEMA = json.loads((ROOT / "schema/event.schema.json").read_text())


def test_parse_notation():
    evs = sheet.parse_events("2:3/r@223.4; ?:5; e:3; o2:0; [F#m7]; ~3:7>slide; #")
    assert [(e["string"], e["fret"]) for e in evs[:4]] == [(2, 3), (None, 5), (None, 3), (2, 0)]
    assert evs[0]["finger"] == "ring" and evs[0]["played_time"] == 223.4
    assert evs[2]["string_form"] == "bare_e" and evs[3]["string_form"] == "ordinal"
    assert evs[4]["chord"]["name"] == "F#m7"
    assert evs[5]["reference"]["kind"] == "relative" and evs[5]["technique"] == "slide"
    assert evs[6]["out_of_schema"]


def test_bad_tokens_are_reported():
    with pytest.raises(ValueError):
        sheet.parse_events("2-3")
    with pytest.raises(ValueError):
        sheet.parse_events("2:3>strum")


def test_roundtrip_through_notation():
    e = {"string": 3, "string_form": "named", "fret": 7, "finger": "index", "technique": "bend",
         "chord": None, "reference": {"kind": "relative"}}
    back = sheet.parse_events(sheet.to_notation(e))[0]
    assert (back["string"], back["fret"], back["finger"], back["technique"], back["reference"]["kind"]) == (3, 7, "index", "bend", "relative")


def test_import_writes_schema_valid_gold(tmp_path, monkeypatch):
    monkeypatch.setattr(sheet, "ROOT", tmp_path)
    monkeypatch.setattr(sheet, "SHEETS", tmp_path / "sheets")
    (tmp_path / "sheets").mkdir()
    (tmp_path / "sheets/v.csv").write_text(
        "line,time_s,link,text,events,notes\n0,10.0,x,third fret of the B,2:3@11.2,\n1,12.5,x,then an A minor,[Am],\n")
    out = sheet.import_sheet("v")
    evs = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(evs) == 2 and evs[0]["utterance_end"] == 12.5
    for e in evs:
        jsonschema.validate(e, SCHEMA)
