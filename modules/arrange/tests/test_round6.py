import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chord_round6 as r6  # noqa: E402


def _pf(vals):
    """vals {set: {file: (s, hit)}} -> per-file dict as eval_chords --per-file writes it."""
    return {st: {k: {"majmin": {"s": s, "hit": h}} for k, (s, h) in f.items()} for st, f in vals.items()}


def test_score_pooled_by_seconds_and_mean_over_sets():
    pf = _pf({"orig_weak": {"a": (10, 5), "b": (30, 30)}, "tab_fullband": {"c": (10, 4)}})
    assert abs(r6.score_from(pf) - (35 / 40 + 0.4) / 2) < 1e-9
    assert abs(r6.score_from(pf, ("orig_weak",), {"orig_weak": {"a"}}) - 0.5) < 1e-9
    assert r6.score_from(_pf({"orig_weak": {"a": (10, 5)}})) is None     # a score set missing -> no score


def test_paired_bootstrap_identical_systems_zero_difference():
    pf = _pf({"orig_weak": {f"f{i}": (10, i) for i in range(8)}, "tab_fullband": {f"t{i}": (5, 2) for i in range(4)}})
    b = r6.boot([pf, pf], nb=50)
    assert b.shape == (50, 2) and np.allclose(b[:, 0], b[:, 1])
    lo, hi = r6.ci(b[:, 0])
    assert lo <= r6.score_from(pf) <= hi


def test_fail_reasons():
    assert r6.fail_reason(None).startswith("no lesson spans")
    assert r6.fail_reason({"labelled_s": 0}).startswith("aligner")
    assert r6.fail_reason({"labelled_s": 5, "label_check": {"n": 3}}).startswith("fewer")
    assert r6.fail_reason({"labelled_s": 50, "label_check": {"n": 20, "top1": 0.3}}).startswith("chroma")
    assert r6.fail_reason({"labelled_s": 50, "label_check": {"n": 20, "top1": 0.9}}).startswith("unclear")
