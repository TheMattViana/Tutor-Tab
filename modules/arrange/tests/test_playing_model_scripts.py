"""Plumbing of the playing-model scripts: explicit train/dev file lists reach the trainer unchanged."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _file(name, n, player="screen"):
    return {"file": name, "player": player, "mode": "x", "style": "x", "duration_s": n * 0.25,
            "true": [{"t": 0.25 * i, "pitch": 60 + i % 5, "dur": 0.2, "string": 3 if i % 5 < 4 else 2,
                      "fret": 5 + i % 5 if i % 5 < 4 else 5} for i in range(n)], "bp": []}


def test_train_nn_uses_explicit_files(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train_playing_model as T
    import playing_model_screen as S
    monkeypatch.setattr(T, "CK", tmp_path)
    monkeypatch.setattr(T, "HP", dict(T.HP, steps_per_epoch=2, epochs=1, batch=2, crop=16))
    monkeypatch.setattr(T, "_DATA", {})          # no GuitarSet needed
    seen = []
    orig = T.augment_crop
    monkeypatch.setattr(T, "augment_crop", lambda src, rng, noise: (seen.append(id(src)), orig(src, rng, noise))[1])
    tr = [_file("A", 30), _file("B", 30)]
    tr[0]["_lab"] = True
    dv = [_file("C", 20)]
    r = S.train_on("c", 0, tr, dv, "t", "cpu", oversample=4)
    assert r["train_files"] == 2 and r["train_notes"] == 60 and r["dev_files"] == ["C"]
    assert set(seen) <= {id(tr[0]["true"]), id(tr[1]["true"])}
    assert tr[0]["_weight"] == 4 and tr[1]["_weight"] == 1
    assert [d["player"] for d in tr] == ["screen", "screen"]      # nothing relabelled
    assert (tmp_path / "t" / "c-s0" / "best.pt").exists()
