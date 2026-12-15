import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import operating_point_round6 as op  # noqa: E402
from tutortab import arrange as ar  # noqa: E402


def test_selection_rule_prefers_recall_within_005():
    c = {"a": {"mean_f1": 0.400, "mean_recall": 0.30}, "b": {"mean_f1": 0.396, "mean_recall": 0.45},
         "c": {"mean_f1": 0.390, "mean_recall": 0.60}}
    pick, best, near = op.choose(c)
    assert pick == "b" and best == 0.4 and sorted(near) == ["a", "b"]       # c is .010 below: not eligible


def test_prf_and_summary_use_mean_over_lessons():
    per = [[5, 10, 5, 10, 6, 10, 6, 10, 20], [0, 10, 0, 10, 0, 10, 0, 10, 10]]
    s, m = op.summary(per, [10.0, 10.0], [np.array([0, 1])])
    assert s["mean_recall"] == 0.25 and s["mean_f1"] == 0.25 and s["pooled"]["recall"] == 0.25
    assert s["notes_per_s"] == 1.5 and m.shape == (2, 3)


def test_lead_sweep_matches_a_real_build(monkeypatch):
    """The one-build shortcut gives the same notes as building with each lead threshold (fake clean-only build)."""
    calls = []

    def fake_build(raw, beats, dact, dur, post, *, params, **kw):
        lead = [n for n in raw if n["t"] < 5]
        rhythm = [dict(n, role="rhythm") for n in raw if n["t"] >= 5]
        kept = ar.clean_lead(lead, beats, params["lead_conf_thr"])
        calls.append(params["lead_conf_thr"])
        return {"notes": [dict(n, role="lead") for n in kept] + rhythm}
    monkeypatch.setattr(ar, "build", fake_build)
    raw = [{"t": 0.5 * i, "pitch": 50 + i % 7, "string": 1 + i % 6, "fret": i % 7, "confidence": (i % 10) / 10, "dur": 0.2}
           for i in range(20)]
    res = {"raw_notes": raw, "beats": [0.5 * i for i in range(25)], "duration": 10.0}
    out = op.lead_sweep(res, None, None, {}, {}, (0.0, 0.5, 0.9), check=True)
    for lead in (0.0, 0.5, 0.9):
        real = fake_build(raw, res["beats"], None, 10, None, params={"lead_conf_thr": lead})["notes"]
        key = lambda n: (n["t"], n["pitch"], n["string"], n["fret"])  # noqa: E731
        assert sorted(map(key, real)) == sorted(map(key, out[lead]))
    assert len(out[0.9]) < len(out[0.0])


def test_memoised_string_features_are_exact():
    tsm = pytest.importorskip("train_string_model")
    pytest.importorskip("librosa")
    clip = np.sin(np.linspace(0, 200, int(tsm.CLIP_S * tsm.SR))).astype(np.float32)
    plain = tsm.features(clip) if not getattr(tsm.features, "_memo", None) else None
    memo = op.memo_string_features()
    a, b = tsm.features(clip), tsm.features(clip.copy())
    assert a is b and len(memo) >= 1
    if plain is not None:
        assert np.array_equal(plain, a)
