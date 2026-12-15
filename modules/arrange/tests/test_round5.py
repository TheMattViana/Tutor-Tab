"""Round 5: held tab labels, the third check's features, capo from note evidence."""
import numpy as np

from tutortab import capo as cp
from tutortab import chord_data as cd
from tutortab import power_check as pc


def test_held_spans_keep_labels_of_at_least_1_5_beats():
    j = {"duration": 10.0, "n_beats": 20, "spans": [[0.0, 0.5, [0, "maj", None]], [1.0, 1.8, [7, "5", None]], [2.0, 2.7, [9, "min", None]]]}
    assert [s[2][0] for s in cd.held_spans(j)] == [7]


def test_note_features_rotate_to_the_root():
    notes = np.array([[0.0, 1.0, 45], [0.0, 1.0, 52]])        # A2 + E3: root and fifth of A
    f = pc.note_features(notes, 0.0, 1.0, 9)
    assert f[0] > 0.4 and f[7] > 0.4 and f[3] == f[4] == 0 and f[12] > 0


def test_span_features_shape_and_third_share():
    C = np.full((40, cd.NBINS), 1e-4)
    for semi in (0, 7):                                        # C and G only: no third
        for octv in range(2, 6):
            C[:, 2 * (12 * octv + semi)] = 1.0
    f = pc.span_features(C, 0.5, 3.5, 0)
    assert f.shape == (12 * 3 + 2 + 13,) and f[36] < 0.05


class _Fake:
    def predict_proba(self, X):
        return np.array([[0.0, 1.0]] * len(X))


def test_apply_renames_maj_min_only():
    C = np.ones((40, cd.NBINS))
    out = pc.apply([(0.0, 1.0, (0, "maj", None)), (1.0, 2.0, (2, "7", None)), (2.0, 3.0, (None, None, None))], C,
                   {"model": _Fake(), "thr": 0.5})
    assert out[0][2] == (0, "5", None) and out[1][2] == (2, "7", None) and out[2][2][0] is None


def _notes(pitches, frets):
    return [{"pitch": p, "fret": f} for p, f in zip(pitches, frets)]


def test_capo_zero_when_low_e_is_heard():
    ns = _notes([40, 45, 52, 55, 59, 64] * 10, [0, 0, 2, 0, 0, 0] * 10)
    assert cp.choose(cp.capo_features(ns)) == 0


def test_capo_found_from_open_strings_and_frets():
    c = 3                                                      # open-string shapes under capo 3
    ps = [o + c for o in cp.OPEN] * 10 + [50 + c + 2] * 10
    fr = [c] * 60 + [c + 2] * 10
    assert cp.choose(cp.capo_features(_notes(ps, fr)), {"margin": 0.1}) == 3
    assert cp.choose(None) == 0 and cp.choose(cp.capo_features(_notes([60] * 5, [5] * 5))) == 0


def test_build_capo_modes():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_arrangement import SHAPES
    from tutortab import arrange as ar
    from tutortab import chord_model as cm
    from tutortab import chord_vocab as cv
    T = 80
    r = np.full((T, 13), 0.01)
    r[:, 5] = 0.88                                             # F major throughout: name-based capo may move
    q = np.full((T, cm.NQ), 0.01)
    q[:, cv.QUALITIES.index("maj")] = 0.9
    post = {"root": np.log(r), "qual": np.log(q), "bass": np.log(r)}
    beats = [0.5 * i for i in range(16)]
    dact = [1.0 if i % 4 == 0 else 0.0 for i in range(16)]
    kw = dict(role=None, shape=ar.ShapeModel(SHAPES), prior=np.zeros(cm.NSTATE),
              chord_params={"p_change_bar": 0.5, "p_change_beat": 0.05, "bass_thr": 0.6, "obs_scale": 1.0})
    notes = [{"t": 0.5 * i, "dur": 0.4, "pitch": 41, "string": 6, "fret": 1, "confidence": 0.9} for i in range(16)]
    assert ar.build(notes, beats, dact, 8.0, post, params={"capo_mode": "zero"}, **kw)["info"]["capo"] == 0
    assert ar.build(notes, beats, dact, 8.0, post, params={"capo_mode": "evidence"}, **kw)["info"]["capo"] == 0  # F1 heard
