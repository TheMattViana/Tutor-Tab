from tutortab.captions import from_tsv, parse_vtt, to_tsv
from tutortab.screen import LESSON_TITLE, screen

ROLLING_VTT = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000 align:start position:0%
okay<00:00:01.500><c> so</c><00:00:02.000><c> third</c><00:00:02.400><c> fret</c>

00:00:03.000 --> 00:00:03.010 align:start position:0%
okay so third fret

00:00:03.010 --> 00:00:05.000 align:start position:0%
okay so third fret
on the B string that's this one
"""


def test_parse_vtt_dedupes_rolling_captions():
    lines = parse_vtt(ROLLING_VTT)
    assert [s for _, s in lines] == ["okay so third fret", "on the B string that's this one"]
    assert lines[0][0] == 1.0
    assert from_tsv(to_tsv(lines)) == lines


def test_screen_counts_positions_and_sections():
    text = "Third fret on the B string. Then the be string fret 5. Now the chorus, same as the verse. Use your ring finger."
    c = screen(text, duration_s=60)
    assert c["fret"] == 2
    assert c["string"] == 2
    assert c["section"] == 2
    assert c["finger"] == 1
    assert c["position_per_min"] == 4.0


def test_lesson_title():
    assert LESSON_TITLE.search("Oasis Wonderwall Guitar Lesson + Tutorial")
    assert not LESSON_TITLE.search("Wonderwall (Official Video)")
