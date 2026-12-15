"""Round-3 chord stages: decode-time fusion, template teacher (ablation), round-3 selection rule, speech gaps."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from tutortab import chord_model as cm

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _logsoft(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_fuse_loglik_endpoints_and_n_mask():
    rng = np.random.default_rng(0)
    A = _logsoft(rng.normal(size=(6, cm.NSTATE)))
    A[:, 0] = -18.4                               # model without N
    A = _logsoft(A)
    B = rng.normal(size=(6, cm.NSTATE)) * 3
    B[:, 0] = 50.0                                # the template would say N everywhere
    f0 = cm.fuse_loglik(A, B, 0.0)
    assert np.allclose(np.exp(f0), np.exp(A), atol=1e-6)
    f1 = cm.fuse_loglik(A, B, 1.0)
    assert (np.argmax(f1, 1) != 0).all()          # N removed from the template side as well
    fh = cm.fuse_loglik(A, B, 0.5)
    assert np.allclose(np.exp(fh).sum(1), 1.0, atol=1e-6)


def test_decode_beats_extra_zero_weight_is_unchanged():
    rng = np.random.default_rng(1)
    T = 100
    post = {"root": _logsoft(rng.normal(size=(T, 13))), "qual": _logsoft(rng.normal(size=(T, cm.NQ))),
            "bass": _logsoft(rng.normal(size=(T, 13)))}
    beats = [0.5 * i for i in range(1, 9)]
    dur = T / cm.cd.FPS
    a, _ = cm.decode_beats(post, beats, beats[::4], dur)
    b, _ = cm.decode_beats(post, beats, beats[::4], dur, extra=rng.normal(size=(T, cm.NSTATE)), w_extra=0.0)
    assert a == b
    # a strong extra term decides the chord
    ex = np.full((T, cm.NSTATE), -50.0)
    ex[:, cm.state_of((4, "min", None))] = 0.0
    c, _ = cm.decode_beats(post, beats, beats[::4], dur, extra=ex, w_extra=0.999)
    assert {s[2][:2] for s in c} == {(4, "min")}


def test_template_teacher_keeps_agreeing_and_in_vocab_spans():
    tt = _script("template_teacher")
    aligned = [(10.0, 20.0, (0, "maj", None)), (20.0, 30.0, (7, "maj", None))]
    tmpl = [(0.0, 5.0, (0, "maj", None)),          # outside, in vocabulary -> kept
            (5.0, 10.0, (2, "min", None)),         # outside, not in vocabulary -> dropped
            (10.0, 20.0, (0, "maj7", None)),       # inside, same root + major class -> kept
            (20.0, 30.0, (9, "min", None)),        # inside, disagrees -> dropped
            (30.0, 30.5, (7, "maj", None))]        # too short -> dropped
    k = tt.teacher_spans(tmpl, aligned)
    assert [(a, b) for a, b, _ in k] == [(0.0, 5.0), (10.0, 20.0)]


def test_round3_selection_rule():
    r3 = _script("chord_round3")
    m = lambda x, files=5: {"majmin": {"acc": x, "files": files}}
    base = {"gs_comp": m(0.80), "gz2h_all": m(0.70), "orig_weak": m(0.60)}
    s, sets = r3.selection_score({**base, "tab_fullband": m(0.9, files=2)})
    assert s == 0.6 and sets == ["orig_weak"]                  # tab_fullband dev too small to count
    s, sets = r3.selection_score({**base, "tab_fullband": m(0.9, files=10)})
    assert s == 0.75 and sets == ["orig_weak", "tab_fullband"]
    ok, _ = r3.guard_ok({"gs_comp": m(0.785), "gz2h_all": m(0.70)}, base)
    assert ok
    ok, g = r3.guard_ok({"gs_comp": m(0.77), "gz2h_all": m(0.70)}, base)
    assert not ok and not g["gs_comp"]["ok"]
    rows = {"a": {"score": 0.7, "guard_ok": True}, "b": {"score": 0.9, "guard_ok": False},
            "c": {"score": 0.8, "guard_ok": True}}
    assert r3.select(rows) == "c"


def test_speech_intervals_from_whisperx(tmp_path, monkeypatch):
    wl = _script("weak_labels")
    d = tmp_path / "wx"
    d.mkdir()
    (d / "v1.json").write_text(json.dumps({"segments": [{"words": [{"word": "a", "start": 1.0, "end": 1.5},
                                                                      {"word": "b", "start": 5.0, "end": 6.0}]}]}))
    monkeypatch.setattr(wl, "WHISPER_DIRS", [d])
    iv = wl.speech_intervals("v1", pad=0.3)
    assert iv is not None and len(iv) == 2
    assert abs(iv[0][0] - 0.7) < 1e-9 and abs(iv[1][1] - 6.3) < 1e-9
    assert wl.speech_intervals("missing") is None


def test_load_full_band_one_source_per_original(tmp_path, monkeypatch):
    tc = _script("train_chords")
    feat = tmp_path / "feat"
    feat.mkdir()
    monkeypatch.setattr(tc.cd, "feat_path", lambda key, variant="": feat / f"{key}.npy")
    dirs = {}
    for src in ("screen", "model", "template"):
        d = tmp_path / src
        d.mkdir()
        dirs[src] = (d, "orig_*.json")
    monkeypatch.setattr(tc, "SOURCES", {**tc.SOURCES, **dirs})
    T = 400
    for oid in ("A", "B"):
        np.save(feat / f"rec_{oid}.npy", np.zeros((T, 4), np.float32))

    def put(src, oid, chord, split="train"):
        (dirs[src][0] / f"orig_{oid}.json").write_text(json.dumps(
            {"original": oid, "split": split, "use_for_training": True, "spans": [[0.5, 3.0, chord]]}))
    put("screen", "A", [0, "maj", None])
    put("model", "A", [7, "maj", None])
    put("model", "B", [2, "min", None])
    put("template", "A", [9, "min", None])
    put("model", "C", [4, "min", None], split="dev")
    got = {it["key"]: (it["source"], int(it["root"][it["lab_idx"][0]])) for it in tc.load_full_band("train", ("screen", "model"))}
    assert got == {"rec_A": ("screen", 0), "rec_B": ("model", 2)}          # on-screen first, model fills the rest
    got = {it["key"]: it["source"] for it in tc.load_full_band("train", ("screen", "model", "template"))}
    assert got == {"rec_A": "template", "rec_B": "model"}                 # the ablation teacher replaces on-screen


def test_playing_model_port_matches_gta_model():
    """This worktree's PlayingModel decodes the round-2 export note-for-note like gta-model's (one dev video)."""
    import pytest
    chk = _script("check_playing_model_port")
    if not (chk.MODEL_DIR / "config.json").exists() or not (chk.GH / "gta-model/src/tutortab/tab_predict.py").exists():
        pytest.skip("gta-model export not on this machine")
    vid = chk.pick_video()
    if vid is None:
        pytest.skip("no dev lesson with notes and audio")
    r = chk.compare(vid, n=120)
    assert r["notes"] > 50 and r["match"], r
