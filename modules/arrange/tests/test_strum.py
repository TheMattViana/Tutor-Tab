"""Strum decoding, the audio-evidence role fix (tutortab.arrange) and the label-free strum metric (tutortab.strum_metric)."""
import numpy as np
import pytest

from tutortab import arrange as ar
from tutortab import chord_model as cm
from tutortab import chord_vocab as cv
from tutortab import strum_metric as sm

SHAPES = {"voicings": {"C": [[[None, 3, 2, 0, 1, 0], 10]], "G": [[[3, 2, 0, 0, 0, 3], 9]]},
          "patterns": {"maj/": [[[0, 2, 2, 1, 0, 0], 0, 5]]},
          "name_freq": {"C": 50, "G": 50}, "capo_freq": {"0": 30}, "lambda": 1.0, "capo_beta": 2.0}
# p_lead = sigmoid(2 - notes_per_s): bars with few detected notes look like lead to this role model
SPARSE_ROLE = {"mean": [0.0] * 6, "std": [1.0] * 6, "coef": [-1.0, 0, 0, 0, 0, 0], "intercept": 2.0, "threshold": 0.5}


def synth_strums(times, sr=16000, dur=6.0, seed=0):
    """Broadband decaying noise bursts (strums) at `times` over a quiet noise floor."""
    rng = np.random.default_rng(seed)
    x = 0.001 * rng.standard_normal(int(sr * dur))
    env = np.exp(-np.arange(int(0.2 * sr)) / (0.04 * sr))
    for t in times:
        i = int(t * sr)
        seg = rng.standard_normal(len(env)) * env * 0.5
        x[i:i + len(seg)] += seg[: len(x) - i]
    return x.astype(np.float32)


def test_strum_times_on_synthetic_signal():
    beats = [0.5 * i for i in range(13)]                       # 120 bpm
    true = [0.5, 1.0, 1.25, 1.5, 2.0, 2.375, 3.0]              # beats, 8th "and"s, and one 16th (2.375)
    of = ar.onset_features(synth_strums(true))
    pk = ar.onset_peaks(of["env"], of["fps"], rel_thr=0.3, min_gap=0.1)
    st = ar.strum_times(pk, 0.0, 6.0, beats, of["breadth"], min_breadth=0.3)
    got = [s["t"] for s in st]
    assert len(got) == len(true)
    assert np.max(np.abs(np.array(got) - np.array(true))) <= 0.02
    assert [s["direction"] for s in st] == ["down", "down", "down", "down", "down", "up", "down"]
    assert all(s["t_q"] in (0.5, 1.0, 1.25, 1.5, 2.0, 2.375, 3.0) for s in st)           # snapped to the grid


def test_quiet_signal_has_no_strums():
    of = ar.onset_features(0.001 * np.random.default_rng(1).standard_normal(16000 * 3).astype(np.float32))
    pk = ar.onset_peaks(of["env"], of["fps"], rel_thr=0.3, min_gap=0.1)
    st = ar.strum_times(pk, 0.0, 3.0, [0.5 * i for i in range(7)], of["breadth"], min_breadth=0.3)
    assert st == []                                           # noise floor: no band-wide onsets


def test_strum_notes_voicing_mapping():
    c = (None, 3, 2, 0, 1, 0)
    down = ar.strum_notes(c, 0, 1.0, "down", 0.5, 0.8, stagger=0.01)
    assert [n["string"] for n in down] == [5, 4, 3, 2, 1]                  # null string skipped, low to high
    assert [n["pitch"] for n in down] == [48, 52, 55, 60, 64]
    assert [n["t"] for n in down] == [1.0, 1.01, 1.02, 1.03, 1.04]
    assert all(n["source"] == "strum" and n["confidence"] == 0.8 for n in down)
    up = ar.strum_notes(c, 0, 2.0, "up", 0.5, 0.8, stagger=0.01, up_strings=4)
    assert [n["string"] for n in up] == [1, 2, 3, 4]                       # high to low, top 4 strings
    capo = ar.strum_notes(c, 2, 1.0, "down", 0.5, 0.8)
    assert [n["fret"] for n in capo] == [5, 4, 2, 3, 2] and [n["pitch"] for n in capo] == [50, 54, 57, 62, 66]
    for n in down + up + capo:
        assert ar.OPEN_MIDI[n["string"]] + n["fret"] == n["pitch"]


def test_merge_detector_overrides_synthetic():
    synth = ar.strum_notes((None, 3, 2, 0, 1, 0), 0, 1.0, "down", 0.5, 0.5)
    det = [{"t": 1.035, "pitch": 60, "string": 2, "fret": 1, "dur": 0.3, "confidence": 0.2},     # matches synthetic C4
           {"t": 1.5, "pitch": 62, "string": 2, "fret": 3, "dur": 0.2, "confidence": 0.9},      # confident non-chord tone
           {"t": 1.7, "pitch": 57, "string": 3, "fret": 2, "dur": 0.2, "confidence": 0.1}]      # weak, unmatched
    out = ar.merge_strums(det, synth, tol=0.05, det_conf=0.5)
    by = {(n["pitch"], n["source"]) for n in out}
    assert (60, "detector") in by and (60, "strum") not in by           # detector note kept in place of the strum note
    assert (62, "detector") in by                                       # embellishment kept
    assert all(n["pitch"] != 57 for n in out)                           # weak unmatched detector note dropped
    assert sum(n["source"] == "strum" for n in out) == 4
    assert [n["t"] for n in out] == sorted(n["t"] for n in out)


def _c_song(T=80):
    """8 s of frames (10 fps) sure of C major; beats every 0.5 s, bars of 4."""
    r = np.full((T, 13), 0.001)
    r[:, 0] = 0.99
    q = np.full((T, cm.NQ), 0.001)
    q[:, cv.QUALITIES.index("maj")] = 0.99
    post = {"root": np.log(r), "qual": np.log(q), "bass": np.log(r)}
    beats = [0.5 * i for i in range(16)]
    dact = [1.0 if i % 4 == 0 else 0.0 for i in range(16)]
    return post, beats, dact


def _onsets(times, dur=8.0, fps=100.0):
    env = np.zeros(int(dur * fps))
    for t in times:
        env[int(round(t * fps))] = 1.0
    return {"env": env, "breadth": np.ones_like(env), "fps": fps}


KW = dict(shape=ar.ShapeModel(SHAPES), prior=np.zeros(cm.NSTATE),
          chord_params={"p_change_bar": 0.5, "p_change_beat": 0.05, "bass_thr": 0.6, "obs_scale": 1.0})
SPARSE_NOTES = [{"t": 0.51 + 2.0 * k, "dur": 0.1, "pitch": 64, "string": 1, "fret": 0, "confidence": 0.9} for k in range(4)]
FIX = {"role_audio": True, "role_sparse_nps": 1.5, "role_audio_coef": [-4.0, 4.0, 4.0], "strum_decode": True,
       "shape_lead": False, "fold": "none", "strum_min_breadth": 0.3, "strum_bar_min": 0.25, "strum_gate": False}


def test_role_fix_on_sparse_detector():
    post, beats, dact = _c_song()
    on = _onsets([0.25 * k for k in range(32)])                # strumming 8ths all song
    role = ar.RoleModel(SPARSE_ROLE)
    old = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params={"shape_lead": False}, **KW)
    assert {b["role"] for b in old["bars"]} == {"lead"}         # sparse detector -> every bar "lead" (the bug)
    new = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=FIX, onset=on, **KW)
    assert {b["role"] for b in new["bars"]} == {"rhythm"}
    assert new["info"]["role_audio_bars"] == len(new["bars"])
    quiet = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=FIX, onset=_onsets([]), **KW)
    assert {b["role"] for b in quiet["bars"]} == {"lead"}       # no strum evidence: role model's call stands


def test_strum_decoding_in_build():
    post, beats, dact = _c_song()
    on = _onsets([0.25 * k for k in range(32)])
    new = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=ar.RoleModel(SPARSE_ROLE), params=FIX, onset=on, **KW)
    strum = [n for n in new["notes"] if n["source"] == "strum"]
    det = [n for n in new["notes"] if n["source"] == "detector"]
    assert strum and len(det) <= len(SPARSE_NOTES)
    assert {n["pitch"] for n in strum} <= {48, 52, 55, 60, 64}             # the C voicing x32010
    assert all(n["role"] == "rhythm" for n in strum)
    assert any(b.get("strum_notes") for b in new["bars"])
    # a detector E4 at 0.51 s coincides with the strum at 0.5 s -> kept as detector, not duplicated by a synthetic E4
    assert not any(n["pitch"] == 64 and abs(n["t"] - 0.54) < 0.02 and n["source"] == "strum" for n in new["notes"])


def test_kill_switch_reproduces_old_behaviour():
    post, beats, dact = _c_song()
    on = _onsets([0.25 * k for k in range(32)])
    role = ar.RoleModel(SPARSE_ROLE)
    base = {"shape_lead": False, "fold": "none"}
    old = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=base, **KW)
    off = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, onset=on,
                   params={**FIX, "role_audio": False, "strum_decode": False}, **KW)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("info", "_path0", "_path")}  # noqa: E731
    assert strip(old) == strip(off)
    assert all("source" not in n for n in off["notes"])
    # without onset data the switches are inert as well
    none = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params={**FIX}, **KW)
    assert strip(none) == strip(old)


def test_strum_metric_coverage_and_control():
    P = 56
    fr = np.zeros((10, P))
    for midi in (48, 52, 55):                                    # C major triad on, nothing else
        fr[:, midi - sm.MIDI_LO] = 0.9
    s = sm.frame_stats(fr, {0, 4, 7}, 0.5)
    assert np.allclose(s["coverage"], 1.0) and np.allclose(s["non_chord"], 0.0) and np.allclose(s["polyphony"], 3)
    allon = sm.frame_stats(np.ones((10, P)), {0, 4, 7}, 0.5)     # firing everything: coverage 1 but control 1
    assert np.allclose(allon["coverage"], 1.0) and np.allclose(allon["non_chord"], 1.0)
    bars = [{"t": 0.0, "t_end": 0.1, "chord": {"name": "C", "confidence": 0.9}},
            {"t": 0.1, "t_end": 0.2, "chord": {"name": "N", "confidence": 0.9}}]
    notes = [{"t": 0.01, "pitch": p} for p in (48, 52, 55)] + [{"t": 0.15, "pitch": 60}]
    m = sm.recording_metric(np.vstack([fr, fr]), notes, bars, thrs=(0.5,))
    assert m["bars"] == 1 and m["thr0.5"]["diff"] == pytest.approx(1.0)
    assert m["notes"] == 3 and m["share_groups3"] == 1.0
    assert sm.recording_metric(fr, notes, bars, thrs=(0.5,), conf_floor=0.95)["bars"] == 0
    mean, lo, hi = sm.bootstrap_mean([0.1, 0.2, 0.3])
    assert mean == pytest.approx(0.2) and lo <= mean <= hi


def test_band_routed_audio_uses_kong_run_band(tmp_path, monkeypatch):
    from tutortab import transcribe as tx
    seen = []

    class Det:
        name = "fake_detector"

        def __init__(self, cfg):
            seen.append(cfg.get("kong_run"))

        def info(self):
            return {"name": self.name}

        def detect(self, audio, key):
            return [{"t": 0.5 + 0.5 * k, "pitch": 57, "dur": 0.4, "confidence": 0.7} for k in range(8)]

    monkeypatch.setitem(tx.DETECTORS, "fake_detector", Det)
    monkeypatch.setattr(tx, "audio_duration", lambda p: 10.0)
    audio = tmp_path / "take.wav"
    audio.write_bytes(b"RIFF....")
    for route in ("auto_band_guitar_plus_other", "auto_solo_mix"):
        monkeypatch.setattr(tx, "detector_input_audio", lambda a, sha, cfg, r=route: (a, {"name": r}))
        cfg = tx.load_config()
        cfg.update(audio_dirs=[str(tmp_path)], download_dir=str(tmp_path), out_dir=str(tmp_path), detector="fake_detector",
                   detector_input="auto", fingering="lowest_fret", beats="uniform", chords="triad_rule",
                   kong_run="sep_v2_s0", kong_run_band="sep_v2_mun_s0", tuning_normalize=False)
        tx.transcribe(str(audio), cfg)
    assert seen == ["sep_v2_mun_s0", "sep_v2_s0"]


def test_note_coverage_rewards_chord_tones_and_penalises_the_rest():
    spans = [(0.0, 1.0, {0, 4, 7})]
    good = [{"t": 0.1, "pitch": p} for p in (48, 52, 55)]
    noisy = good + [{"t": 0.2, "pitch": p} for p in range(49, 61) if p % 12 not in (0, 4, 7)]
    g, n = sm.note_coverage(good, spans), sm.note_coverage(noisy, spans)
    assert g["note_cov"] == 1.0 and g["note_non"] == 0.0 and g["chord_tone_share"] == 1.0
    assert n["note_cov"] == 1.0 and n["note_non"] == 1.0 and n["note_diff"] == 0.0
    assert sm.note_coverage([], spans)["note_diff"] == 0.0


# --------------------------------------------------------------------------- texture gate + band-path role
def _kong_on(groups, dur=8.0, fps=100.0, P=55, lo=33):
    """Onset probabilities with one 3-frame bump per (t, [pitches])."""
    on = np.zeros((int(dur * fps), P), np.float32)
    for t, ps in groups:
        i = int(round(t * fps))
        for k, p in enumerate(ps):
            j = i + (k % 2)                                  # strum stagger: pitches 0-10 ms apart
            on[j - 1, p - lo] = max(on[j - 1, p - lo], 0.3)
            on[j, p - lo] = 0.9
            on[j + 1, p - lo] = max(on[j + 1, p - lo], 0.3)
    return on


def test_kong_events_groups_simultaneous_pitches():
    on = _kong_on([(1.0, [48, 52, 55, 60, 64]), (1.5, [60]), (2.0, [64])])
    ev = ar.kong_events(on, 100.0, 0.5, 0.03, 33)
    assert [len(p) for _, p in ev] == [5, 1, 1]
    assert ev[0][1] == [48, 52, 55, 60, 64] and abs(ev[0][0] - 1.0) < 0.02
    f = ar.texture_features(ev, 0.0, 4.0)
    assert f[0] == pytest.approx(3 / 4.0) and f[1] == pytest.approx(7 / 3) and f[2] == pytest.approx(1 / 3)
    assert f[3] == pytest.approx(5 / 7) and f[4] == pytest.approx(16 / 3)
    assert ar.texture_features([], 0.0, 4.0)[:5] == [0.0] * 5


GATE = {"feats": ar.TEXTURE_FEATS, "mean": [0.0] * 7, "std": [1.0] * 7, "coef": [0, 0, 0, 0, 6.0, 0, 0],
        "intercept": -6.0, "threshold": 0.5, "ev_thr": 0.5, "ev_tol": 0.03, "peak_rel_thr": 0.3, "peak_min_gap": 0.05}


def _gated_onsets(strum: bool):
    on = _onsets([0.25 * k for k in range(32)])
    chord, single = [48, 52, 55, 60, 64], [[48], [55], [60], [64]]
    on["kong_on"] = _kong_on([(0.25 * k, chord if strum else single[k % 4]) for k in range(1, 31)])
    on["kong_fps"], on["kong_midi_lo"] = 100.0, 33
    return on


def test_gate_blocks_strums_on_single_note_bars():
    post, beats, dact = _c_song()
    role = ar.RoleModel(SPARSE_ROLE)
    gate = ar.LogitModel(GATE)                                  # p_strum high when events span many semitones
    P = {**FIX, "strum_gate": True}
    picked = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=_gated_onsets(False), gate=gate, **KW)
    assert not any(n["source"] == "strum" for n in picked["notes"])
    assert all(b["p_strum"] < 0.5 for b in picked["bars"]) and picked["info"]["gate_strummed_bars"] == 0
    strum = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=_gated_onsets(True), gate=gate, **KW)
    assert any(n["source"] == "strum" for n in strum["notes"])
    # gate on but no gate model / no onset probabilities: strum decoding does not fire
    nogate = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=_gated_onsets(True), **KW)
    assert not any(n["source"] == "strum" for n in nogate["notes"])
    noprob = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=_onsets([0.25 * k for k in range(32)]),
                      gate=gate, **KW)
    assert not any(n["source"] == "strum" for n in noprob["notes"])


def test_role_band_only_on_band_routed_audio():
    post, beats, dact = _c_song()
    role = ar.RoleModel(SPARSE_ROLE)
    rb = ar.LogitModel({**GATE, "feats": ar.TEXTURE_FEATS + ["mean_pitch", "low_share"], "mean": [0.0] * 9,
                        "std": [1.0] * 9, "coef": [0, 0, 0, 0, -6.0, 0, 0, 0, 0], "intercept": 6.0})   # wide events -> rhythm
    P = {**FIX, "strum_decode": False, "role_audio": False, "role_band": True}
    on = _gated_onsets(True)
    band = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=on, role_band=rb, band=True, **KW)
    assert {b["role"] for b in band["bars"]} == {"rhythm"} and band["info"]["role_source"] == "role_band"
    solo = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params=P, onset=on, role_band=rb, band=False, **KW)
    assert {b["role"] for b in solo["bars"]} == {"lead"}       # solo path: the role model's call stands
    off = ar.build(SPARSE_NOTES, beats, dact, 8.0, post, role=role, params={**P, "role_band": False}, onset=on, role_band=rb,
                   band=True, **KW)
    assert {b["role"] for b in off["bars"]} == {"lead"}


def test_fit_gate_label_rule():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("fit_gate", Path(__file__).resolve().parents[1] / "scripts/fit_gate.py")
    fg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fg)
    strum = [(0.0 + 0.5 * k + 0.008 * s, 50 + s, s) for k in range(4) for s in range(5)]
    arp = [(0.0 + 0.25 * k, 50 + k % 4, k % 4) for k in range(8)]
    assert fg.gate_label(strum, 0.0, 2.0) == 1
    assert fg.gate_label(arp, 0.0, 2.0) == 0
    assert fg.gate_label(strum[:10] + arp[4:], 0.0, 2.0) is None          # mixed bar: left out
    assert fg.gate_label([], 0.0, 2.0) is None


def test_config_band_preset_is_registered():
    from tutortab import transcribe as tx
    cfg = tx.load_config()
    assert cfg["kong_run_band"] in cfg["kong_runs"]
    assert cfg["kong_run"] in cfg["kong_runs"]
