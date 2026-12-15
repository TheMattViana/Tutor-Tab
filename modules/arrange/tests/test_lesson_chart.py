import json
from pathlib import Path

import numpy as np

from tutortab import lesson_chart as LC

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def test_tab_and_shape_pitches():
    assert LC.tab_pitch(5, 3) == 48          # C3 on the A string
    assert LC.tab_pitch(1, 5) == 69          # A4 on the high E
    assert LC.shape_pitches([None, 1, 3, 3, None, None]) == [46, 53, 58]   # Bb5
    t, bass = LC.chord_templates("Dm", [None, None, 0, 2, 3, 1])
    assert bass == 2 and np.argmax(t) == 2 and t[5] > 0 and t[9] > 0 and t[0] == 0
    t2, b2 = LC.chord_templates("G#7")       # no shape: from the name
    assert b2 == 8 and set(np.nonzero(t2)[0]) == {8, 0, 3, 6}


def clicks(times, fps=50, n=None):
    n = n or int((max(times) + 2) * fps)
    a = np.zeros(n)
    for x in times:
        a[int(round(x * fps))] = 1.0
    return a


def test_track_beats_keeps_phase_through_offbeat_intro():
    # steady 0.6 s beats from 6 s; before that the activation sits on swung off-beats (+0.4 s)
    true = np.arange(0.6, 30, 0.6)
    act = clicks(list(true[true >= 6]) + list(true[true < 6] + 0.4))
    got = LC.track_beats(act, 50, 0.6, alpha=400)
    late = got[(got > 8) & (got < 29.5)]
    err = np.array([np.abs(true - x).min() for x in late])
    assert len(late) >= 35 and err.max() < 0.03


def test_onset_metrics_and_swing_score():
    beats = np.arange(1, 21, 0.6)
    swung = np.sort(np.concatenate([beats, beats[:-1] + 0.4]))      # beat + swung "and" at 2/3
    m = LC.onset_metrics(beats, swung)
    assert m["precision"] == 1.0 and abs(m["recall"] - 0.5) < 0.02 and abs(m["residual"]) < 1e-6
    assert LC.swing_offbeat_score(beats, swung) > 0.9
    shifted = beats + 0.4                                             # a grid on the off-beats
    assert LC.swing_offbeat_score(shifted, swung) < -0.9
    h = LC.phase_histogram(beats, swung, bins=6)
    assert h[0] > 0.45 and h[3] + h[4] > 0.45


def test_beat_grid_helpers():
    b = np.array([1.0, 1.6, 1.65, 2.2, 2.8])
    assert list(LC.dedupe_beats(b)) == [1.0, 1.6, 2.2, 2.8]
    net = np.arange(0, 20, 0.5)
    other = np.concatenate([net[:6] + 0.2, net[6:]])
    assert LC.first_reliable(net, other, n=8) == 6
    back = LC.extend_back(net, 6, until=1.2)
    assert np.allclose(back, [1.5, 2.0, 2.5])
    assert len(LC.cut_at_ending(np.array([1, 2, 3, 10, 11]), max_gap_s=6.0)) == 3


def test_head_repeat_maps_an_intro_onto_the_later_grid():
    fps = 100
    env = np.zeros(30 * fps)
    pattern = [0.0, 0.4, 0.62, 1.3, 1.9]
    for start in (2.0, 7.0, 12.0, 17.0, 22.0):                       # a 5 s riff repeating
        for p in pattern:
            env[int((start + p) * fps)] = 1.0
    env = np.convolve(env, np.hanning(7), "same")
    r = LC.head_repeat(env, fps, 1.9, 4.0, lag_max=12.0)
    assert r["corr"] > 0.9 and abs(r["lag_s"] % 5.0) < 0.02 and abs(r["stretch"] - 1) < 0.006
    beats = np.arange(7.0, 30, 0.625)
    mapped = LC.map_back(beats, 1.9, 4.0, r["lag_s"], r["stretch"])
    assert np.allclose(np.diff(mapped), 0.625, atol=0.01) and abs(mapped[0] - (7.0 - r["lag_s"] + (r["lag_s"] - 5.0))) < 0.05


PATTERNS = {
    "silence": {"holds": ["N"]},
    "riff": {"beats": ["Dm", "Dm", "Bb5", "Bb5", "C5", "C5", "Dm", "Dm"], "bar_starts": [0, 4]},
    "verse": {"beats": ["E"] * 4 + ["A"] * 4},
}
FORM = [{"section": "In", "pattern": "silence"}, {"section": "Riff", "pattern": "riff", "min": 1, "max": 4},
        {"section": "Verse", "pattern": "verse"}, {"section": "Riff", "pattern": "riff", "min": 1, "max": 4},
        {"section": "End", "pattern": "silence"}]
SHAPES = {"Dm": {"frets": [None, None, 0, 2, 3, 1]}, "Bb5": {"frets": [None, 1, 3, 3, None, None]},
          "C5": {"frets": [None, 3, 5, 5, None, None]}, "E": {"frets": [0, 2, 2, 1, 0, 0]}, "A": {"frets": [None, 0, 2, 2, 2, 0]}}


def synth(labels):
    tr = np.full((12, len(labels)), 0.05)
    bs = np.full((12, len(labels)), 0.05)
    en = np.ones(len(labels))
    for i, lab in enumerate(labels):
        if lab == "N":
            en[i] = 0.01
            continue
        t, b = LC.chord_templates(lab, SHAPES[lab]["frets"])
        tr[:, i] += t + rng.normal(0, 0.05, 12).clip(0)
        bs[b, i] += 1.0
    return tr, bs, en


def test_unroll_and_decode_form():
    states = LC.unroll_form(FORM, PATTERNS)
    truth = ["N"] * 3 + (["Dm", "Dm", "Bb5", "Bb5", "C5", "C5", "Dm", "Dm"] * 2) + ["E"] * 4 + ["A"] * 4 \
        + (["Dm", "Dm", "Bb5", "Bb5", "C5", "C5", "Dm", "Dm"] * 3) + ["N"] * 2
    tr, bs, en = synth(truth)
    labels = sorted({"N", "Dm", "Bb5", "C5", "E", "A"})
    E = LC.beat_emissions(tr, bs, en, labels, SHAPES)
    by = {l: E[i] for i, l in enumerate(labels)}
    em = np.array([by[s["chord"]] for s in states])
    start, final = LC.form_bounds(states, len(FORM))
    path = LC.viterbi_states(em, states, start, final=final)
    got = [states[p]["chord"] for p in path]
    assert got == truth
    downs = [i for i, p in enumerate(path) if states[p]["down"] and not states[p].get("hold") and (i == 0 or path[i - 1] != p)]
    assert downs[:3] == [3, 7, 11] and 19 in downs and 23 in downs     # bar lines follow the pattern
    assert [FORM[states[p]["item"]]["section"] for p in path][19] == "Verse"


def test_last_cycle_and_alternatives():
    pats = {"riff": {"beats": ["Dm"] * 4}, "out": {"beats": ["C5|N"] * 4}, "end": {"holds": ["N"]}}
    form = [{"section": "R", "pattern": "riff", "last": "out", "min": 2, "max": 3}, {"section": "E", "pattern": "end"}]
    states = LC.unroll_form(form, pats)
    # 2 main cycles (max 3 incl. the last) + the last cycle + the hold
    assert len(states) == 4 * 2 + 4 + 1
    first_last = [i for i, s in enumerate(states) if s["chord"] == "C5|N"][0]
    assert first_last in states[3]["next"] and first_last in states[7]["next"]   # min 2: after 1 or 2 main cycles
    E = np.array([[1.0, 0.2], [0.1, 0.9], [0.3, 0.4]])
    out = LC.beat_emissions(np.eye(12)[:, :2], np.eye(12)[:, :2], np.ones(2), ["C5", "N", "C5|N"], {})
    assert np.allclose(out[2], out[:2].max(0))
    assert LC.resolve_label("C5|N", {"C5": [0.9], "N": [0.2]}, 0) == "C5"
    assert E.shape == (3, 2)


def test_changes_metrics():
    lab = ["Dm", "Dm", "Bb5", "Bb5", "C5", "C5", "Dm", "Dm"]
    assert LC.changes_on_bar(lab, [0, 4]) == 1 / 3
    segs = [{"chord": "Dm", "start_beat": 1, "end_beat": 3}, {"chord": "Bb5", "start_beat": 3, "end_beat": 5},
            {"chord": "C5", "start_beat": 5, "end_beat": 7}, {"chord": "Dm", "start_beat": 7, "end_beat": 9}]
    cols = LC.change_columns(segs)
    assert cols == [3, 5, 7]
    assert LC.share_on(cols, [1, 5, 9]) == 1 / 3 and LC.share_on(cols, [1, 5, 9], half=True) == 1.0


def test_align_events_skips_accompaniment_and_keeps_phrases():
    taught = [[57], [62], [64], [65], [64]]
    # record: chord tones around the lick, the lick itself at 10.0 s onwards, one note missing (65)
    rec = [(9.0, 50), (9.5, 62), (10.0, 57), (10.2, 62), (10.4, 64), (10.5, 53), (10.8, 64), (13.0, 65)]
    t = np.array([r[0] for r in rec])
    p = np.array([r[1] for r in rec])
    res = LC.align_events(taught, t, p)
    assert res[:3] == [2, 3, 4] and res[3] is None and res[4] == 6
    # a double stop matches either of its pitches
    assert LC.align_events([[65, 69]], np.array([1.0]), np.array([69])) == [0]
    # phrase starts may follow a long rest
    res2 = LC.align_events([[60], [62]], np.array([1.0, 6.0]), np.array([60, 62]), phrase_starts=[1])
    assert res2 == [0, 1]
    assert LC.align_events([[60], [62]], np.array([1.0, 6.0]), np.array([60, 62]))[1] is None
    assert LC.fill_times([1.0, None, 3.0], 0, 5) == [1.0, 2.0, 3.0]


def test_music_start_and_end():
    on = np.array([0.3, 3.5, 3.7, 4.1, 4.5, 5.0, 5.4, 5.9, 6.3])
    pitch = np.array([50, 45, 48, 50, 46, 48, 50, 45, 48])
    vel = np.array([63, 73, 82, 80, 77, 70, 80, 70, 70])
    assert LC.music_start(on, pitch, vel) == 3.5            # a stray note before a silence is skipped
    o = np.array([100.0, 101.0, 102.5, 110.0])
    e = np.array([101.5, 104.0, 103.0, 111.0])
    assert LC.music_end(o, e, np.array([80, 80, 80, 80]), after=100.0) == 104.0


def test_layla_key_is_well_formed():
    key = json.load(open(ROOT / "data" / "lesson_keys" / "layla-unplugged-eric-clapton.json"))
    lessons = set(key["lessons"])
    for name, sh in key["shapes"].items():
        assert sh["frets"] is None or len(sh["frets"]) == 6, name
        assert all(s[0] in lessons for s in sh["src"]), name
    for f in key["form"]:
        assert f["pattern"] in key["patterns"]
        assert not f.get("last") or f["last"] in key["patterns"]
    for p in key["patterns"].values():
        for lab in p.get("beats", []) + p.get("holds", []):
            for a in lab.split("|"):
                assert a == "N" or a in key["shapes"], a
    for lick in key["licks"]:
        for ph in lick.get("phrases", [lick]):
            for n in ph["notes"]:
                pairs = n[:-1] if isinstance(n[0], list) else [n[:2]]
                assert all(1 <= s <= 6 and 0 <= f <= 22 for s, f in pairs)
            assert all(s[0] in lessons for s in ph["src"])
    states = LC.unroll_form(key["form"], key["patterns"])
    assert len(states) > 100
