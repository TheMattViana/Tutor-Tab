import json
from pathlib import Path

import jsonschema

from tutortab.rules import extract, words_from_caption_tsv

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schema/event.schema.json").read_text())


def words(s: str, t0: float = 100.0):
    return [(t0 + 0.3 * i, w) for i, w in enumerate(s.split())]


def positions(evs):
    return [(e["string"], e["fret"]) for e in evs if e["fret"] is not None or e["string"] is not None]


def test_proposal_example():
    evs = extract(words("okay so third fret on the B, that's this one, and then same thing but up two"), "v")
    # "third fret on the B" resolves to string 2; "same thing but up two" is left unresolved
    assert positions(evs) == [(2, 3)]
    assert any(e["reference"]["kind"] == "relative" for e in evs)


def test_pairs_fret_and_string():
    evs = extract(words("put your ring finger on the third fret of the B string then slide up to the fifth fret"), "v")
    pos = positions(evs)
    assert (2, 3) in pos
    assert (None, 5) in pos
    first = next(e for e in evs if e["fret"] == 3)
    assert first["finger"] == "ring"


def test_string_vocab_and_asr_errors():
    evs = extract(words("open be string, then fret five on the low e string, and the second string open"), "v")
    pos = positions(evs)
    assert (2, 0) in pos
    assert (6, 5) in pos


def test_chords():
    evs = extract(words("now play an A minor chord and then a G chord and an F sharp minor seven chord"), "v")
    names = [e["chord"]["name"] for e in evs if e["chord"]]
    assert names == ["Am", "G", "F#m7"]


def test_schema_valid_and_ids_unique():
    evs = extract(words("third fret of the G string, hammer on to the fifth fret, then an E minor chord"), "vid1")
    for e in evs:
        jsonschema.validate(e, SCHEMA)
    assert len({e["event_id"] for e in evs}) == len(evs)
    assert evs == sorted(evs, key=lambda e: e["utterance_start"])


def test_caption_tsv_words_are_timed():
    w = words_from_caption_tsv("10.00\tthird fret on the\n12.00\tB string\n")
    assert w[0] == (10.0, "third") and w[-1][1] == "string"
    assert w[3][0] < 12.0 <= w[4][0]


def test_string_named_without_the_word_string():
    evs = extract(words("so it's second fret of the A, second fret of the D, third fret of the low E"), "v")
    assert positions(evs) == [(5, 2), (4, 2), (6, 3)]


def test_capo_is_not_a_note():
    evs = extract(words("put a capo on the second fret and then third fret of the B string"), "v")
    assert positions(evs) == [(2, 3)]


def test_bare_e_is_ambiguous():
    evs = extract(words("now the third fret of the E"), "v")
    assert positions(evs) == [(None, 3)] and evs[0]["string_form"] == "bare_e"
