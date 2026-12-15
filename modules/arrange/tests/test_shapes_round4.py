"""Round-4 shape scoring (scripts/tune_shapes.py) and the full-band tab diagnosis helpers."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BARS = [{"t": 0.0, "t_end": 2.0, "role": "rhythm",
         "chord": {"name": "C", "capo": 0, "frets": [None, 3, 2, 0, 1, 0]},
         "chords": [{"t": 0.0, "name": "C"}, {"t": 1.0, "name": "G", "capo": 0, "frets": [3, 2, 0, 0, 0, 3]}]},
        {"t": 2.0, "t_end": 4.0, "role": "lead", "chord": {"name": "Am"}}]


def test_shape_at_uses_the_chord_span_shape():
    ts = _script("tune_shapes")
    sc, fr, _ = ts.shape_at(BARS, 0.5)
    assert fr == (None, 3, 2, 0, 1, 0) and sc[0] == 0
    sc, fr, _ = ts.shape_at(BARS, 1.5)
    assert fr == (3, 2, 0, 0, 0, 3) and sc[0] == 7
    assert ts.shape_at(BARS, 3.0)[1] is None


def test_grade_exact_loose_and_categories():
    ts = _script("tune_shapes")
    g = {"t": 1.0, "t_end": 2.0, "chord": (7, "maj", None)}
    assert ts.grade({**g, "frets": (3, 2, 0, 0, 0, 3)}, BARS) == ("exact", True, True)
    assert ts.grade({**g, "frets": (None, 10, 12, 12, 12, 10)}, BARS) == ("voicing", False, False)   # 10th-fret G vs open G
    assert ts.grade({**g, "frets": (3, 2, 0, 0, 3, 3)}, BARS)[2]                              # other voicing, same position
    assert ts.grade({**g, "chord": (7, "7", None), "frets": (3, 2, 0, 0, 0, 1)}, BARS)[0] == "quality"
    assert ts.grade({**g, "chord": (2, "maj", None), "frets": (None, None, 0, 2, 3, 2)}, BARS)[0] == "root"
    assert ts.grade({"t": 2.5, "t_end": 3.5, "chord": (9, "min", None), "frets": (None, 0, 2, 2, 1, 0)}, BARS)[0] == "no_shape"


def test_sustained_mask_by_beats():
    d = _script("tab_fullband_diag")
    spans = [(0.0, 0.5, (0, "maj", None)), (1.0, 2.0, (7, "maj", None))]
    assert d.sustained_mask(spans, 0.5) == [False, True]
