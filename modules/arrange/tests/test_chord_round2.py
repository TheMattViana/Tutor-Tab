"""Round-2 chord stages: level-invariant input, weak lesson->original alignment, tab chord rule."""
import numpy as np

from tutortab import chord_data as cd
from tutortab import chord_model as cm
from tutortab import chord_vocab as cv
from tutortab import tab_chords as tc
from tutortab import weak_align as wa


def _cqt_of(chords, frames_each=40, gain=1.0, rng=None):
    """Synthetic CQT: energy on the chord tones in octaves 3 and 4 (2 bins per semitone, bins from C1)."""
    rng = rng or np.random.default_rng(0)
    rows = []
    for ch in chords:
        v = np.full(cd.NBINS, 1e-4, np.float32)
        for p in cv.pcs(ch):
            for octv in (2, 3):
                v[2 * (12 * octv + p)] = 1.0
        rows += [v * gain * (1 + 0.05 * rng.random(cd.NBINS))] * frames_each
    return np.array(rows, np.float32)


def test_prep_v2_is_level_invariant():
    C = _cqt_of([(0, "maj", None), (7, "maj", None)])
    a, b = cm.prep(C, 2), cm.prep(C * 1000.0, 2)
    assert np.allclose(a, b, atol=1e-4)
    assert not np.allclose(cm.prep(C, 1), cm.prep(C * 1000.0, 1), atol=1e-2)   # v1 is not


def test_chroma_level_normalized():
    C = _cqt_of([(0, "maj", None)])
    assert np.allclose(cd.chroma(C), cd.chroma(C * 500.0), atol=1e-4)


def test_make_input_treble_suppresses_bass():
    C = _cqt_of([(2, "5", None)])
    x = cm.make_input(C, 2, "treble")
    assert x.shape == (2,) + C.shape
    assert np.ptp(x[1][:, :cm.TREBLE_BIN]) < 1e-6      # bass register flat in the second channel
    assert cm.make_input(C, 2, "mix").shape == (1,) + C.shape


def test_two_channel_net_forward():
    import torch
    net = cm.make_net(2)
    r, q, b = net(torch.zeros(1, 2, 50, cd.NBINS))
    assert r.shape == (1, 50, 13) and b.shape == (1, 50, 13)


def test_viterbi_finds_phrase_in_background():
    # 3-state phrase; beats 5..10 match it, the rest is background
    n, S = 20, 3
    E = np.full((n, S), -5.0)
    bg = np.zeros(n)
    for t, s in zip(range(5, 11), [0, 0, 1, 1, 2, 2]):
        E[t, s] = 3.0
    _, path = wa._viterbi(E, bg, [3], wa.DEFAULTS)
    assert list(path[5:11]) == [0, 0, 1, 1, 2, 2]
    assert (path[:5] == -1).all() and (path[12:] == -1).all()


def test_phrases_split_on_gap_and_merge_repeats():
    sp = [{"t": 0, "t_end": 1, "chord": [0, "maj", None]}, {"t": 1, "t_end": 2, "chord": [0, "maj", None]},
          {"t": 2, "t_end": 3, "chord": [7, "maj", None]}, {"t": 20, "t_end": 21, "chord": [9, "min", None]}]
    ph = wa.phrases(sp, 4.0)
    assert len(ph) == 1 and ph[0]["chords"] == [(0, "maj", None), (7, "maj", None)]


def test_tab_chord_rule():
    assert tc.chord_of([40, 47, 52]) == (4, "5", None)                                          # E5 power chord
    assert tc.chord_of([48, 52, 55]) == (0, "maj", None)                                        # C E G
    assert tc.chord_of([52, 55, 60]) == (0, "maj", 4)                                           # C/E
    assert tc.chord_of([57, 60]) is None                                                        # < 3 notes
    assert tc.chord_of([48, 49, 50]) is None                                                    # cluster


def test_tab_beat_labels():
    notes = [(0.1, 48), (0.2, 52), (0.3, 55), (1.1, 60)]
    labs = tc.beat_labels(notes, [0.0, 1.0], 0)
    assert labs[0] == (0, "maj", None) and labs[1] is None
    assert tc.beat_labels(notes, [0.0, 1.0], 2)[0] == (2, "maj", None)


def test_section_rows_merge():
    from tutortab import arrange as ar
    bars = [{"t": float(i), "t_end": float(i + 1)} for i in range(12)]
    sec = {"blocks": [(0, 4), (4, 8), (8, 12)], "labels": [0, 0, 1]}
    assert len(ar.section_rows(bars, sec)) == 3
    m = ar.section_rows(bars, sec, merge=True)
    assert [(r["label"], r["bar_start"], r["bar_end"]) for r in m] == [("A", 0, 8), ("B", 8, 12)]
