"""Pure-geometry tests for tutortab.video_position (numpy only; no OpenCV/MediaPipe needed)."""

import numpy as np
import pytest

vp = pytest.importorskip("tutortab.video_position")


def test_fret_distance_equal_temperament():
    assert vp.fret_distance(0) == 0.0
    assert vp.fret_distance(12) == pytest.approx(0.5)
    assert vp.fret_distance(24) == pytest.approx(0.75)


def _image_positions(frets, nut_px=1100.0, scale_px=-1800.0, persp=0.0):
    """Fret wires as seen in an image: nut on the right, mild projective distortion."""
    d = np.array([vp.fret_distance(n) for n in frets])
    return (nut_px + scale_px * d) / (1.0 + persp * d)


@pytest.mark.parametrize("persp", [0.0, 0.15, -0.1])
def test_fit_grid_recovers_relative_indices(persp):
    frets = np.arange(2, 14)
    us = _image_positions(frets, persp=persp)
    ms = frets - 2  # relative numbering: absolute = m + 2
    prm = vp.fit_grid(us, ms)
    assert np.allclose(vp.grid_u(prm, ms), us, atol=1e-6)
    # inverse maps wires back to their indices and fret spaces to fractions
    assert np.allclose(vp.grid_m(prm, us), ms, atol=1e-6)
    mid = (us[3] + us[4]) / 2
    assert 3.0 < float(vp.grid_m(prm, mid)) < 4.0
    # extrapolation to the nut (m = -2) lands on the nut pixel
    assert float(vp.grid_u(prm, -2)) == pytest.approx(_image_positions([0], persp=persp)[0], abs=1e-6)


def test_option_distance_space_convention():
    # a finger stopping fret 7 sits between wires 6 and 7
    assert vp.option_distance(7, [(6.5, 6.7)]) == 0.0
    assert vp.option_distance(12, [(6.5, 6.7)]) > 3.5
    assert vp.option_distance(5, []) == float("inf")


def test_option_probs_picks_fret_under_hand_and_open_when_far():
    opts = {"A": {"string": 4, "fret": 0}, "B": {"string": 5, "fret": 5}, "C": {"string": 6, "fret": 10}}
    p = vp.option_probs(opts, [(4.3, 4.8)])
    assert max(p, key=p.get) == "B"
    p = vp.option_probs(opts, [(9.4, 9.9)])
    assert max(p, key=p.get) == "C"
    # hand far from every fretted option -> open string
    p = vp.option_probs(opts, [(15.0, 16.0)])
    assert max(p, key=p.get) == "A"
    assert sum(p.values()) == pytest.approx(1.0)


def test_numbering_posterior_uses_inlays_and_nut():
    # wires m = 0..10 visible; inlays seen in relative spaces 3,5,7,9 -> absolute k = 0
    cues = {
        "ks": list(range(0, 8)),
        "nut": {k: (2.0 if k == 0 else 0.0) for k in range(8)},
        "blobs": {m: ((1.0 if m in (3, 5, 7, 9) else 0.0), True) for m in range(1, 11)},
        "ratio": [],
    }
    post = vp.numbering_posterior(cues)
    assert max(post, key=post.get) == 0
    assert post[0] > 0.9


def test_lowest_fret_letter():
    opts = {"A": {"string": 2, "fret": 3}, "B": {"string": 3, "fret": 7}, "C": {"string": 4, "fret": 12}}
    assert vp.lowest_fret_letter(opts) == "A"


def test_comb_finds_six_evenly_spaced_lines():
    tr = np.linspace(-0.5, 1.5, 400)
    prof = np.zeros_like(tr)
    for k in range(6):
        prof += 10 * np.exp(-0.5 * ((tr - (0.1 + 0.16 * k)) / 0.01) ** 2)
    sc, t0, d = vp._comb(tr, prof, (0.1, 0.25), (-0.2, 0.4), n_d=31, n_t0=61)
    assert sc > 0.8
    assert t0 == pytest.approx(0.1, abs=0.02)
    assert d == pytest.approx(0.16, abs=0.01)
    # five lines are not a six-string comb
    prof5 = prof - 10 * np.exp(-0.5 * ((tr - 0.9) / 0.01) ** 2)
    assert vp._comb(tr, prof5, (0.1, 0.25), (-0.2, 0.4), n_d=31, n_t0=61)[0] < sc


def test_same_neck_and_lesson_mode():
    a = (600.0, 400.0, -5.0, 90.0, -1.0)
    slid = (700.0, 391.0, -5.5, 92.0, -1.0)  # moved along the neck: same neck
    other = (600.0, 100.0, -5.0, 90.0, -1.0)  # another panel / object
    assert vp.same_neck(a, slid)
    assert not vp.same_neck(a, other)
    mode, support = vp.lesson_mode([a, slid, other], [1.0, 1.0, 1.0])
    assert mode in (a, slid)
    assert support == pytest.approx(2 / 3)


def test_consistency_gate():
    good = dict(agree=1.0, k_p=0.97, nut_agree=1.0, hand_span=3.0, open_alt=0.0, margin=0.6)
    assert vp.consistency_gate(good)
    assert not vp.consistency_gate(dict(good, agree=0.0))
    assert not vp.consistency_gate(dict(good, k_p=0.6))
    assert not vp.consistency_gate(dict(good, nut_agree=0.5))
    assert not vp.consistency_gate(dict(good, hand_span=9.0))
    assert not vp.consistency_gate(dict(good, open_alt=1.0, margin=0.2))
    assert vp.consistency_gate(dict(good, open_alt=1.0, margin=0.5))


def test_fit_logistic_separates():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 1))
    y = (x[:, 0] + 0.3 * rng.normal(size=200)) > 0
    w = vp.fit_logistic(x, y)
    assert w[1] > 0
