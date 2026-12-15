"""Chord vocabulary, chord decoding, chord evaluation, the meter model and the arrangement stage (no audio models)."""
import math

import numpy as np
import pytest

from tutortab import arrange as ar
from tutortab import chord_eval as ce
from tutortab import chord_model as cm
from tutortab import chord_vocab as cv
from tutortab import meter


# --------------------------------------------------------------------------- vocabulary
@pytest.mark.parametrize("name,want", [
    ("G/B", (7, "maj", 11)), ("Cadd9", (0, "maj", None)), ("D#dim7", (3, "dim7", None)), ("Em/A", (4, "min", 9)),
    ("DM7", (2, "maj7", None)), ("Bb5", (10, "5", None)), ("Em9", (4, "min7", None)), ("G6/B", (7, "maj6", 11)),
    ("F#sus4", (6, "sus4", None)), ("N.C.", (None, None, None)), ("Am7", (9, "min7", None)), ("C/C", (0, "maj", None)),
])
def test_parse_names(name, want):
    assert cv.parse_name(name) == want


def test_parse_unreadable():
    assert cv.parse_name("H7") is None and cv.parse_name("Cxyz") is None


@pytest.mark.parametrize("lab,want", [("D#:maj", (3, "maj", None)), ("G#:7/1", (8, "7", None)), ("A:min7/b7", (9, "min7", 7)),
                                      ("B:hdim7", (11, "hdim7", None)), ("N", (None, None, None)), ("C:maj9", (0, "maj7", None))])
def test_parse_harte(lab, want):
    assert cv.parse_harte(lab) == want


def test_harte_roundtrip_and_display():
    for ch in [(7, "maj", 11), (0, "min7", None), (10, "5", None), (None, None, None)]:
        assert cv.parse_harte(cv.to_harte(ch)) == ch
    assert cv.display((7, "maj", 11)) == "G/B" and cv.display((9, "min", None)) == "Am" and cv.display(None) == "N.C."
    assert cv.transpose((9, "min", None), 3) == (0, "min", None)        # Am shape, capo 3 -> sounds Cm


# --------------------------------------------------------------------------- decoding
def onehot_post(states, T_each=10, conf=0.9):
    """Frame posteriors where each listed chord holds for T_each frames."""
    rows = {"root": [], "qual": [], "bass": []}
    for ch in states:
        for _ in range(T_each):
            r = np.full(13, (1 - conf) / 12)
            q = np.full(cm.NQ, (1 - conf) / (cm.NQ - 1))
            b = np.full(13, (1 - conf) / 12)
            if ch[0] is None:
                r[12] = conf
            else:
                r[ch[0]] = conf
                q[cv.Q_INDEX[ch[1]]] = conf
                b[ch[2] if ch[2] is not None else ch[0]] = conf
            rows["root"].append(np.log(r / r.sum()))
            rows["qual"].append(np.log(q / q.sum()))
            rows["bass"].append(np.log(b / b.sum()))
    return {k: np.array(v) for k, v in rows.items()}


def test_frame_decode_recovers_sequence_and_slash():
    post = onehot_post([(9, "min", None), (5, "maj", None), (7, "maj", 11)])
    segs = cm.decode_frames(post, p_change=0.05)
    assert [cv.display(c) for _, _, c in segs] == ["Am", "F", "G/B"]
    assert segs[1][0] == pytest.approx(1.0) and segs[-1][1] == pytest.approx(3.0)


def test_beat_decode_changes_on_beats():
    post = onehot_post([(0, "maj", None)] * 2 + [(7, "maj", None)] * 2, T_each=5)   # 2 s, change at 1.0 s
    beats = [0.0, 0.5, 1.0, 1.5]
    segs, _ = cm.decode_beats(post, beats, [0.0, 1.0], 2.0)
    assert [(round(a, 2), cv.display(c)) for a, _, c in segs] == [(0.0, "C"), (1.0, "G")]


def test_template_baseline_hears_a_triad():
    from tutortab import chord_data as cd
    C = np.zeros((30, cd.NBINS), np.float32)
    for midi in (48, 52, 55, 60):          # C E G C
        C[:, 2 * (midi - 24)] = 1.0         # bin 0 = C1 (MIDI 24), 2 bins per semitone
    segs = cm.template_decode(C)
    assert cv.display(segs[0][2]) == "C"


# --------------------------------------------------------------------------- evaluation
def test_score_file_root_majmin_sevenths():
    ref = [(0, 2, (0, "maj7", None)), (2, 4, (9, "min", None))]
    est = [(0, 2, (0, "maj", None)), (2, 4, (0, "maj", None))]
    s = ce.score_file(ref, est)
    assert s["root"]["hit"] == pytest.approx(2.0) and s["root"]["s"] == pytest.approx(4.0)
    assert s["majmin"]["hit"] == pytest.approx(2.0)          # Cmaj7 -> C:maj matches C:maj in majmin
    assert s["sevenths"]["hit"] == pytest.approx(0.0)
    agg = ce.aggregate({"a": s})
    assert agg["root"]["acc"] == 0.5


def test_gaps_in_reference_are_not_scored():
    ref = [(10, 11, (2, "maj", None))]
    s = ce.score_file(ref, [(0, 20, (2, "maj", None))])
    assert s["root"]["s"] == pytest.approx(1.0) and s["root"]["hit"] == pytest.approx(1.0)


def test_sequence_agreement_aligns_timing_free():
    ref = ["D:min", "A#:maj", "C:maj", "D:min"]
    est = ["D:min", "D:min", "A#:maj", "G:maj", "C:maj", "D:min"]
    r = ce.sequence_agreement(ref, ce.collapse([(0, 1, h) for h in est]), "root")
    assert r["agreement"] == 1.0


# --------------------------------------------------------------------------- meter
def test_meter_finds_four_four_and_ignores_one_weak_downbeat():
    n = 32
    d = np.full(n, 0.1)
    d[::4] = 0.8
    d[13] = 0.7             # a spurious strong activation mid-bar
    st, ms = meter.decode(d, np.zeros(n), {"gamma": 0.0})
    assert st == list(range(0, n, 4)) and set(ms) == {4}


def test_meter_three_four():
    n = 30
    d = np.full(n, 0.1)
    d[::3] = 0.8
    st, ms = meter.decode(d, np.zeros(n), {"gamma": 0.0})
    assert st == list(range(0, n, 3)) and set(ms) == {3}


def test_chord_changes_set_the_phase_when_downbeats_are_ambiguous():
    n = 24
    d = np.full(n, 0.3)
    chg = np.zeros(n)
    chg[2::4] = 3.0            # chords change on beats 2, 6, 10, ...
    st, _ = meter.decode(d, chg, {"gamma": 2.0, "alpha": 1.0})
    assert st == list(range(2, n, 4))


def test_bars_from_starts_keeps_pickup():
    beats = [0.5 * i for i in range(10)]
    bars = meter.bars_from_starts(beats, [1, 5, 9], [4, 4, 4])
    assert [b["beats"] for b in bars] == [1, 4, 4, 1] and bars[0]["meter"] is None


# --------------------------------------------------------------------------- arrangement
SHAPES = {"voicings": {"C": [[[None, 3, 2, 0, 1, 0], 10]], "Am": [[[None, 0, 2, 2, 1, 0], 8]], "G": [[[3, 2, 0, 0, 0, 3], 9]],
                       "F": [[[1, 3, 3, 2, 1, 1], 4]]},
          "patterns": {"maj/": [[[0, 2, 2, 1, 0, 0], 0, 5]], "min/": [[[0, 2, 2, 0, 0, 0], 0, 5]]},
          "name_freq": {"C": 50, "G": 50, "Am": 30, "F": 20, "D": 30, "Em": 30}, "capo_freq": {"0": 30, "2": 5, "3": 5},
          "lambda": 1.0, "capo_beta": 2.0}


def test_shape_check():
    assert ar.shape_ok((None, 3, 2, 0, 1, 0), (0, "maj", None))
    assert not ar.shape_ok((None, 3, 2, 0, 0, 0), (0, "maj", None))       # B in a C major diagram
    assert ar.shape_ok((None, 3, 2, 0, 3, 3), (0, "maj", None))           # Cadd9: one added ninth allowed


def test_shape_model_voicings_and_movable_patterns():
    m = ar.ShapeModel(SHAPES)
    best = max(m.candidates((0, "maj", None)), key=lambda c: c[1])
    assert best[0] == (None, 3, 2, 0, 1, 0) and best[2] == "lesson voicing"
    bb = [c for c in m.candidates((10, "maj", None))]                      # Bb: no lesson voicing -> moved E shape
    assert any(c[0] == (6, 8, 8, 7, 6, 6) and c[2] == "movable lesson shape" for c in bb)
    for fr, _, _ in bb:
        assert ar.shape_ok(fr, (10, "maj", None))


def test_capo_choice_prefers_open_shapes():
    m = ar.ShapeModel(SHAPES)
    assert m.choose_capo([(0, "maj", None), (7, "maj", None), (9, "min", None)]) == 0
    # D, A, Bm, G up 3 semitones (F, C, Dm, Bb) vs capo 3 -> D A Bm G shapes
    assert m.choose_capo([(5, "maj", None), (0, "maj", None), (5, "maj", None), (0, "maj", None)]) in (0, 3)


def test_shape_viterbi_holds_and_stays_near():
    m = ar.ShapeModel(SHAPES)
    res = m.choose([(0, "maj", None), (0, "maj", None), None, (9, "min", None)])
    assert res[0]["frets"] == res[1]["frets"] == [None, 3, 2, 0, 1, 0] and res[2] is None and res[3]["frets"]


def test_fold_notes_onto_shape():
    notes = [{"t": 0, "pitch": 48, "string": 5, "fret": 3, "confidence": 0.9},     # C on the shape
             {"t": 0, "pitch": 64, "string": 2, "fret": 5, "confidence": 0.9},     # E, same pitch as open string 1
             {"t": 0.1, "pitch": 61, "string": 2, "fret": 2, "confidence": 0.9}]   # C#: stray
    out = ar.fold_notes(notes, [None, 3, 2, 0, 1, 0], 0)
    assert [(n["string"], n["fret"]) for n in out] == [(5, 3), (1, 0)]
    out = ar.fold_notes([{"t": 0, "pitch": 51, "string": 5, "fret": 6, "confidence": 1}], [None, 3, 2, 0, 1, 0], 3)
    assert (out[0]["string"], out[0]["fret"]) == (5, 6)                         # capo 3: C shape sounds Eb


def test_fold_modes_keep_or_drop_strays():
    notes = [{"t": 0, "pitch": 48, "string": 5, "fret": 3, "confidence": 0.9},     # on the shape
             {"t": 0.1, "pitch": 67, "string": 1, "fret": 3, "confidence": 0.9},   # G: chord tone, off the shape's frets
             {"t": 0.2, "pitch": 61, "string": 2, "fret": 2, "confidence": 0.9}]    # C#: not a chord tone
    shape = [None, 3, 2, 0, 1, 0]
    c = (0, "maj", None)
    assert len(ar.fold_notes(notes, shape, 0, "strict", c)) == 1
    assert [n["pitch"] for n in ar.fold_notes(notes, shape, 0, "tones", c)] == [48, 67]
    assert [n["pitch"] for n in ar.fold_notes(notes, shape, 0, "none", c)] == [48, 67, 61]


def test_clean_lead():
    beats = [0.0, 0.5, 1.0, 1.5, 2.0]
    notes = [{"t": 0.13, "pitch": 69, "string": 1, "fret": 5, "confidence": 0.9},
             {"t": 0.15, "pitch": 69, "string": 1, "fret": 5, "confidence": 0.5},   # duplicate
             {"t": 0.6, "pitch": 67, "string": 1, "fret": 3, "confidence": 0.1},    # low confidence
             {"t": 1.0, "pitch": 76, "string": 1, "fret": 12, "confidence": 0.9}]   # far stretch -> moved
    out = ar.clean_lead(notes, beats, conf_thr=0.3)
    assert len(out) == 2 and out[0]["t_q"] == 0.125 and out[0]["t"] == 0.13
    assert out[1]["pitch"] == 76 and abs(out[1]["fret"] - 5) <= 7
    for n in out:
        assert ar.OPEN_MIDI[n["string"]] + n["fret"] == n["pitch"]


def test_roles_smoothing():
    p = np.array([0.1, 0.2, 0.9, 0.1, 0.1, 0.9, 0.95, 0.9, 0.8, 0.1])
    r = ar.smooth_roles(p, 0.5, switch_cost=1.5)
    assert r[2] == "rhythm" and r[5:9] == ["lead"] * 4


def test_sections_and_pooling():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 24))
    B = rng.normal(size=(4, 24))
    V = np.concatenate([A, A, B, A + 0.05 * rng.normal(size=(4, 24))])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    sec = ar.find_sections(V, lengths=(4,), tau=0.8)
    assert sec["L"] == 4 and sec["labels"] == [0, 0, 1, 0]
    obs = np.zeros((16, 3))
    obs[0, 0] = 10.0                                         # one bar's beat sure of state 0
    beat_bar = [b for b in range(16) for _ in range(1)]
    pooled = ar.pooled_obs(obs, beat_bar, [0] * 16, sec, 0.5)
    assert pooled[4, 0] == pytest.approx(10.0 / 3 * 0.5) and pooled[8, 0] == 0.0   # repeats of bar 0 share it; B does not


def test_letters():
    assert [ar.letter(i) for i in (0, 1, 25, 26)] == ["A", "B", "Z", "AA"]


def test_build_no_shape_policy_keeps_or_drops_notes_in_n_bars():
    from tutortab import chord_model as cm
    T = 100                                                # 10 s of frames saying N (no chord)
    r = np.full((T, 13), 0.01)
    r[:, 12] = 0.88
    q = np.full((T, cm.NQ), 1.0 / cm.NQ)
    post = {"root": np.log(r), "qual": np.log(q), "bass": np.log(r)}
    beats = [0.5 * i for i in range(20)]
    dact = [1.0 if i % 4 == 0 else 0.0 for i in range(20)]
    notes = [{"t": 0.5 * i + 0.01, "dur": 0.3, "pitch": 60, "string": 2, "fret": 1, "confidence": 0.95} for i in range(18)]
    kw = dict(role=None, shape=None, chord_params={"p_change_bar": 0.5, "p_change_beat": 0.05, "bass_thr": 0.6, "obs_scale": 1.0},
              prior=np.zeros(cm.NSTATE))
    drop = ar.build(notes, beats, dact, 10.0, post, params={"no_shape": "drop"}, **kw)
    keep = ar.build(notes, beats, dact, 10.0, post, params={"no_shape": "keep"}, **kw)
    assert drop["notes"] == [] and len(keep["notes"]) == 18


def test_posteriors_mask_n_for_models_without_n_targets():
    pytest.importorskip("torch")
    from tutortab import chord_model as cm
    net = cm.make_net()
    net.eval()
    C = np.abs(np.random.default_rng(0).normal(size=(250, 168))).astype(np.float32)
    net.no_n = True
    p = cm.posteriors(net, C)
    assert np.all(p["root"][:, 12] < -15) and np.allclose(np.exp(p["root"]).sum(1), 1, atol=1e-4)
    net.no_n = False
    assert np.all(cm.posteriors(net, C)["root"][:, 12] > -15)


def test_evidence_cost_prefers_the_voicing_that_was_heard():
    sp = {"w_un": 2.0, "w_mis": 2.0, "w_pos": 3.0}
    open_c, barre_c = (None, 3, 2, 0, 1, 0), (None, 3, 5, 5, 5, 3)
    heard = [{"pitch": p, "fret": f} for p, f in ((48, 3), (52, 2), (55, 0), (60, 1), (64, 0))]
    assert ar.ShapeModel.evidence_cost(open_c, 0, heard, sp) < ar.ShapeModel.evidence_cost(barre_c, 0, heard, sp)
    assert ar.ShapeModel.evidence_cost(open_c, 0, [], sp) == 0.0


def test_alt_quality_power_chord_chosen_by_evidence():
    m = ar.ShapeModel({**SHAPES, "patterns": {**SHAPES["patterns"], "5/": [[[None, 0, 2, 2, None, None], 1, 5]]}})
    w = (10, "maj", None)                                                   # Bb named, Bb5 played on A/D/G strings
    heard = [{"pitch": p, "fret": f} for p, f in ((46, 1), (53, 3), (58, 3))] * 3
    sp = {"alt": ["5"], "alt_pen": 0.5, "w_un": 5.0, "w_mis": 2.0}
    base = m.choose([w], evidence=[heard], sp={"w_un": 5.0, "w_mis": 2.0})[0]
    alt = m.choose([w], evidence=[heard], sp=sp)[0]
    assert alt["frets"] != base["frets"]
    pcs = {(ar.OPEN_MIDI[s] + f) % 12 for s, f in zip(ar.LOW_FIRST, alt["frets"]) if f is not None}
    assert pcs <= {10, 5} and alt["shape_chord"][1] == "5"


def test_build_shape_parts_gives_each_chord_of_a_bar_its_own_shape():
    from tutortab import chord_model as cm
    T = 80                                                 # 8 s, 10 frames/s: C for 1 s then G for 1 s, repeated
    r = np.full((T, 13), 0.01)
    for k in range(T):
        r[k, 0 if (k // 10) % 2 == 0 else 7] = 0.88
    q = np.full((T, cm.NQ), 0.01)
    q[:, cv.QUALITIES.index("maj")] = 0.9
    post = {"root": np.log(r), "qual": np.log(q), "bass": np.log(r)}
    beats = [0.5 * i for i in range(16)]
    dact = [1.0 if i % 4 == 0 else 0.0 for i in range(16)]
    kw = dict(role=None, shape=ar.ShapeModel(SHAPES), prior=np.zeros(cm.NSTATE),
              chord_params={"p_change_bar": 0.5, "p_change_beat": 0.3, "bass_thr": 0.6, "obs_scale": 1.0})
    one = ar.build([], beats, dact, 8.0, post, params={"shape_parts": False}, **kw)
    two = ar.build([], beats, dact, 8.0, post, params={"shape_parts": True}, **kw)
    split = [b for b in two["bars"] if len(b.get("chords") or []) > 1]
    assert split, "a bar with two chords"
    names = {c["name"]: c.get("frets") for c in split[0]["chords"]}
    names[split[0]["chord"]["name"]] = split[0]["chord"]["frets"]          # the main chord's shape sits on bar.chord
    assert names.get("G") == [3, 2, 0, 0, 0, 3] and names.get("C") == [None, 3, 2, 0, 1, 0]
    one_split = [b for b in one["bars"] if len(b.get("chords") or []) > 1]
    assert one_split and sum(bool(c.get("frets")) for c in one_split[0]["chords"]) <= 1


def test_capo_from_evidence_follows_the_voicings_heard():
    m = ar.ShapeModel(SHAPES)
    sp = {"w_un": 5.0, "w_mis": 2.0}
    snd = [(0, "maj", None), (7, "maj", None)] * 3                        # C and G, heard as open C and open G
    pit = lambda fr: [{"pitch": ar.OPEN_MIDI[s] + f, "fret": f} for s, f in zip(ar.LOW_FIRST, fr) if f is not None]  # noqa: E731
    ev = [pit((None, 3, 2, 0, 1, 0)), pit((3, 2, 0, 0, 0, 3))] * 3
    assert m.choose_capo_ev(snd, ev, sp, snd, w=4.0, margin=50.0) == 0
    assert m.choose_capo_ev(snd, ev, sp, snd, w=0.0, margin=50.0) == m.choose_capo(snd)
