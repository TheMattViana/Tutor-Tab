"""Pure logic of the playing model (tutortab.fingering): candidates, events, constraint decoding, cost functions,
learning the costs, augmentation validity, detector noise, passages, features."""
import json
import random

import numpy as np
import pytest

from tutortab import fingering as fg
from tutortab import tab_eval as te
from tutortab import tab_io


def P(t, string, fret, dur=0.3):
    return {"t": t, "pitch": te.OPEN_MIDI[string] + fret, "string": string, "fret": fret, "dur": dur}


def strip(notes):
    return [{"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur")} for n in notes]


# ------------------------------------------------------------------ candidates and events
def test_candidates_match_harness():
    for p in range(38, 90):
        assert fg.candidates(p) == te.positions_for(p, "standard", 0, 22)
    assert fg.candidates(40) == [(6, 0)]
    assert fg.candidates(64) == [(1, 0), (2, 5), (3, 9), (4, 14), (5, 19)]
    assert fg.candidates(64, capo=2) == [(2, 5), (3, 9), (4, 14), (5, 19)]   # open E is below the capo
    assert fg.candidates(39) == []
    assert fg.candidates(63, "half_step_down") == [(1, 0), (2, 5), (3, 9), (4, 14), (5, 19)]


def test_group_events_chains_like_the_harness():
    # 0.00/0.03/0.06 chain (each gap <= 50 ms) although 0.00-0.06 > 50 ms; 0.2 is separate
    assert fg.group_events([0.0, 0.03, 0.06, 0.2]) == [[0, 1, 2], [3]]
    # 8 notes 10 ms apart with one 40 ms gap: split at the largest gap into events of <= 6
    ts = [0.0, 0.01, 0.02, 0.06, 0.07, 0.08, 0.09, 0.10]
    evs = fg.group_events(ts)
    assert [i for ev in evs for i in ev] == list(range(8))
    assert all(len(ev) <= 6 for ev in evs)
    assert evs[0] == [0, 1, 2]


def test_event_assignments_distinct_strings():
    cands = [fg.candidates(p) for p in (48, 52, 55, 60, 64)]   # open C chord pitches
    assigns, clashes = fg.event_assignments(cands)
    assert clashes == 0 and assigns
    for a in assigns:
        ss = [cands[i][ci][0] for i, ci in enumerate(a)]
        assert len(set(ss)) == len(ss)


def test_event_assignments_fallback_fewest_clashes():
    # 40 and 41 can only be played on the low E string: no distinct assignment exists
    cands = [fg.candidates(40), fg.candidates(41), fg.candidates(64)]
    assigns, clashes = fg.event_assignments(cands)
    assert clashes == 1
    assert all(cands[0][a[0]][0] == 6 and cands[1][a[1]][0] == 6 for a in assigns)


def test_gap_bucket():
    assert fg.gap_bucket(0.05) == 0
    assert fg.gap_bucket(0.15) == 1
    assert fg.gap_bucket(5.0) == len(fg.GAP_EDGES)


# ------------------------------------------------------------------ cost functions
def test_hand_set_costs_shape_and_box():
    c = fg.HandCosts.hand_set()
    nc = c.note_table()
    assert nc.shape == (len(fg.H), fg.MAX_FRET + 1, 7)
    h5 = 5 - fg.H_MIN
    assert nc[h5, 5, 2] == nc[h5, 8, 2] == 0.0          # inside the 4-fret box
    assert nc[h5, 9, 2] == 1.0 and nc[h5, 4, 2] == 1.0  # one fret outside
    assert nc[h5, 12, 2] > nc[h5, 10, 2] > nc[h5, 9, 2]  # further out is worse
    assert nc[0, 0, 1] < nc[10, 0, 1]                    # open strings cheaper low on the neck
    # transitions: staying is free, moving costs more with distance, less after a long pause
    T = c.trans
    assert T[0, fg.DH_MAX] == 0 and T[0, fg.DH_MAX + 1] < T[0, fg.DH_MAX + 5]
    assert T[-1, fg.DH_MAX + 5] < T[0, fg.DH_MAX + 5]


def test_costs_json_round_trip():
    c = fg.HandCosts.hand_set()
    c2 = fg.HandCosts.from_json(json.loads(json.dumps(c.to_json())))
    assert np.allclose(c.note_table(), c2.note_table()) and np.allclose(c.trans, c2.trans)


# ------------------------------------------------------------------ decoding
def test_decode_open_c_chord():
    chord = [P(0.0, 5, 3), P(0.01, 4, 2), P(0.02, 3, 0), P(0.03, 2, 1), P(0.04, 1, 0)]
    out = fg.decode(strip(chord), fg.HandCosts.hand_set())
    assert out == [(n["string"], n["fret"]) for n in chord]


def test_decode_never_puts_simultaneous_notes_on_one_string():
    rng = random.Random(0)
    for _ in range(30):
        ns = []
        t = 0.0
        for _ in range(20):
            k = rng.randint(1, 4)
            for j in range(k):
                ns.append({"t": t + 0.005 * j, "pitch": rng.randint(45, 76), "dur": 0.2})
            t += rng.uniform(0.1, 0.6)
        out = fg.decode(ns, fg.HandCosts.hand_set())
        for ev in fg.group_events([n["t"] for n in ns]):
            ss = [out[i][0] for i in ev]
            pitches = [ns[i]["pitch"] for i in ev]
            cands = [fg.candidates(p) for p in pitches]
            if fg.event_assignments(cands)[1] == 0:
                assert len(set(ss)) == len(ss)
        for n, o in zip(ns, out):   # every output sounds the pitch, frets in range
            assert o in fg.candidates(n["pitch"])


def test_decode_stays_in_position_for_a_scale():
    # A minor pentatonic in 5th position (frets 5-8): lowest-fret would jump to open strings
    pos = [(6, 5), (6, 8), (5, 5), (5, 7), (4, 5), (4, 7), (3, 5), (3, 7), (2, 5), (2, 8), (1, 5), (1, 8)]
    ns = [P(0.25 * i, s, f) for i, (s, f) in enumerate(pos)]
    out = fg.decode(strip(ns), fg.HandCosts.hand_set())
    assert out == pos
    pb = te.playability(te.make_tab([dict(n, string=o[0], fret=o[1]) for n, o in zip(ns, out)]))
    assert pb["fret_span"]["share_gt4"]["k"] == 0


def test_decode_with_extra_costs_and_capo():
    ns = [{"t": 0.0, "pitch": 64, "dur": 0.3}]
    extra = np.zeros((1, 7))
    extra[0, 1:] = 5.0
    extra[0, 3] = 0.0               # strong evidence for string 3
    out = fg.decode(ns, fg.HandCosts.hand_set(), extra=extra)
    assert out == [(3, 9)]
    out = fg.decode(ns, fg.HandCosts.hand_set(), capo=2)
    assert out[0] in [(2, 5), (3, 9), (4, 14), (5, 19)]
    assert fg.decode([{"t": 0.0, "pitch": 30}], fg.HandCosts.hand_set()) == [None]   # unplayable pitch


def test_decode_fixed_returns_hand_positions():
    ns = [P(0.0, 2, 7), P(0.5, 1, 8), P(1.0, 1, 0)]
    out, hs = fg.decode(strip(ns), fg.HandCosts.hand_set(), fixed=[(n["string"], n["fret"]) for n in ns],
                        return_h=True)
    assert out == [(2, 7), (1, 8), (1, 0)]
    h = [x[1] for x in hs]
    assert 5 <= h[0] <= 7 and h[0] <= 7 <= h[0] + 3 and h[1] <= 8 <= h[1] + 3
    assert h[2] == h[1]          # an open string does not move the hand


def test_decode_events_only_constraint():
    ns = [{"t": 0.0, "pitch": 64}, {"t": 0.01, "pitch": 64}]     # unison: must use two strings
    scores = np.full((2, 7), -10.0)
    scores[:, 1] = 0.0           # both prefer string 1
    out = fg.decode_events_only(ns, scores)
    assert len({o[0] for o in out}) == 2 and (1, 0) in out


def test_fit_hand_costs_learns_from_passages():
    # training passages always play E4 (64) as B string fret 5 next to notes in 5th position
    pas = []
    for k in range(30):
        pas.append([P(0.0 + k, 3, 7), P(0.3 + k, 2, 5), P(0.6 + k, 2, 8), P(0.9 + k, 1, 5)])
    L = fg.fit_hand_costs(pas, iters=3)
    assert L.name == "learned" and L.trans.shape == fg.HandCosts.hand_set().trans.shape
    ns = strip(pas[0])
    assert fg.decode(ns, L) == [(3, 7), (2, 5), (2, 8), (1, 5)]


# ------------------------------------------------------------------ augmentation
def test_transpose_validity():
    ns = [P(0.0, 6, 0), P(0.2, 1, 20)]
    assert fg.transpose(ns, -1) is None            # open string would go below the nut
    assert fg.transpose(ns, 3) is None             # fret 23 is off the neck
    up = fg.transpose(ns, 2)
    assert [(n["string"], n["fret"]) for n in up] == [(6, 2), (1, 22)]
    for n in up:
        assert n["pitch"] == te.OPEN_MIDI[n["string"]] + n["fret"]
    assert fg.valid_shifts(ns) == [1, 2]
    for k in fg.valid_shifts([P(0, 3, 5), P(0.1, 2, 9)]):
        t = fg.transpose([P(0, 3, 5), P(0.1, 2, 9)], k)
        assert t is not None and all(0 <= n["fret"] <= 22 for n in t)


def test_stretch_time():
    ns = [P(1.0, 1, 0, 0.2), P(2.0, 1, 1, 0.4)]
    st = fg.stretch_time(ns, 0.5)
    assert [n["t"] for n in st] == [1.0, 1.5] and st[1]["dur"] == pytest.approx(0.2)


def test_detector_noise():
    rng = random.Random(1)
    ns = [P(0.1 * i, 1 + i % 6, 3) for i in range(2000)]
    rates = fg.NoiseRates(drop=0.25, extra=0.25, octave=0.02, jitter_s=0.01)
    out = fg.add_detector_noise(ns, rng, rates)
    lab = [n for n in out if n.get("string") is not None]
    assert 0.70 < len(lab) / len(ns) < 0.78
    extra = [n for n in out if n.get("noise") == "extra"]
    assert 0.2 < len(extra) / len(ns) < 0.3
    assert all(n["string"] is None for n in out if n.get("noise"))
    assert all(n["pitch"] == te.OPEN_MIDI[n["string"]] + n["fret"] for n in lab)   # labels stay consistent
    assert out == sorted(out, key=lambda n: (n["t"], n["pitch"]))


# ------------------------------------------------------------------ passages from both label sources
def test_passages_guitarset_and_screen_labels(tmp_path):
    gs = te.make_tab([P(0.0, 1, 0), P(0.5, 2, 1), P(5.0, 3, 2)], full_spans=[[0.0, 6.0]], sparse=False)
    ps = fg.passages(gs)
    assert [len(p) for p in ps] == [2, 1]          # split at the 4.5 s gap
    sparse = te.make_tab([P(0.0, 1, 0)], full_spans=None, sparse=True)
    assert fg.passages(sparse) == []
    rows = [{"kind": "tab_note", "t": 1.0, "string": 2, "fret": 3}, {"kind": "tab_note", "t": 1.5, "string": 3, "fret": 2},
            {"kind": "tab_note", "t": 9.0, "string": 1, "fret": 0}]
    f = tmp_path / "abc.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    ps = fg.passages(tab_io.from_screen_labels(f))
    assert [[(n["string"], n["fret"]) for n in p] for p in ps] == [[(2, 3), (3, 2)], [(1, 0)]]


# ------------------------------------------------------------------ features
def test_note_features():
    ns = [P(0.0, 5, 3), P(0.01, 4, 2), P(0.5, 1, 0)]
    pitch, feats, mask = fg.note_features(ns)
    assert feats.shape == (3, fg.N_FEAT_BASE) and mask.shape == (3, 6)
    assert mask[2].tolist() == [True, True, True, True, True, False]   # E4: not on the low E string
    assert feats[0, 4] == pytest.approx(2 / 6)                         # event size
    # capo 2: E4 played with capo 2 is mapped to D4 on a standard neck
    p2, _, m2 = fg.note_features([{"t": 0.0, "pitch": 64}], capo=2)
    assert p2[0] == 62
    assert fg.tuning_shift("half_step_down") == -1


def test_neural_example_and_mask():
    torch = pytest.importorskip("torch")
    from tutortab import fingering_nn as fnn
    ns = [dict(P(0.0, 1, 0), cnn=[0.5, 0.5, 0, 0, 0, 0]), dict(P(0.3, 6, 0), cnn=None)]
    p, x, m, y = fnn.make_example(ns, use_cnn=True)
    assert x.shape == (2, fg.N_FEAT_BASE + 6) and y.tolist() == [0, 5]
    net = fnn.PlayingNet(x.shape[1])
    lp = fnn.log_probs(net, ns, True)
    assert np.isinf(lp[1, 1]) and np.isfinite(lp[1, 6])                 # low E only: one valid string
    assert np.exp(lp[0, 1:][np.isfinite(lp[0, 1:])]).sum() == pytest.approx(1.0, abs=1e-5)
    aug = fnn.augment([dict(P(0.1 * i, 2, 5 + i % 3)) for i in range(10)], random.Random(0), p_transpose=1.0)
    assert all(n["pitch"] == te.OPEN_MIDI[n["string"]] + n["fret"] and 0 <= n["fret"] <= 22 for n in aug)


def test_screen_notes_and_runs():
    rows = [{"kind": "tab_note", "t": 1.0, "string": 2, "fret": 3, "timing_source": "playhead"},
            {"kind": "tab_note", "t": 1.01, "string": 2, "fret": 3, "timing_source": "playhead"},     # repeat
            {"kind": "tab_note", "t": 1.2, "string": 2, "fret": 5, "timing_source": "playhead", "technique": "tied"},
            {"kind": "tab_dead", "t": 1.3, "string": 3, "timing_source": "playhead"},
            {"kind": "tab_note", "t": 1.4, "string": 3, "fret": 2, "timing_source": "screen_window"},
            {"kind": "tab_note", "t": 1.5, "string": 1, "fret": 0, "timing_source": "playhead", "technique": "bend"}]
    ns = fg.screen_notes(rows)
    assert [(n["string"], n["fret"]) for n in ns] == [(2, 3), (1, 0)]
    assert ns[0]["pitch"] == 62 and ns[1]["technique"] == "bend"
    assert len(fg.screen_notes(rows, timing=None)) == 3
    assert fg.screen_notes(rows, capo=2)[0]["fret"] == 5
    seq = [P(0.5 * i, 1, i % 5) for i in range(10)] + [P(20 + 0.1 * i, 2, 1) for i in range(5)]
    rr = fg.runs(seq, 2.0, 8)
    assert len(rr) == 1 and len(rr[0]) == 10


def test_gz2h_timed_runs_one_pass_per_panel_and_dedupe():
    def row(t, s, f, panel, ps, src="cursor", conf=0.95, **kw):
        return {"kind": "tab_note", "t": t, "string": s, "fret": f, "panel": panel, "pass": ps,
                "timing_source": src, "conf": conf, **kw}
    lick = [(3, 5), (3, 7), (2, 5), (2, 8), (1, 5), (1, 8), (2, 8), (2, 5)]
    rows = []
    rows += [row(10 + 0.5 * i, s, f, "A", 0) for i, (s, f) in enumerate(lick)]            # slow demo
    rows += [row(30 + 0.25 * i, s, f, "A", 1, full_speed=True) for i, (s, f) in enumerate(lick)]
    rows += [row(60 + 0.25 * i, s, f, "B", 0) for i, (s, f) in enumerate(lick)]            # same lick, other panel
    rows += [row(90 + 0.25 * i, 4, 2 + i % 3, "C", 0) for i in range(8)]
    rows += [row(95, 4, 9, "C", 0, src="align"), row(95.5, 4, 9, "C", 0, conf=0.3)]          # excluded rows
    rr, st = fg.gz2h_timed_runs(rows)
    assert st["panels"] == 3 and st["panels_duplicate_dropped"] == 1
    assert len(rr) == 2 and [len(r) for r in rr] == [8, 8]
    assert rr[0][0]["t"] == 30 and rr[0][0]["pass"] == 1          # the full-speed pass was kept
    assert all(n["pitch"] == te.OPEN_MIDI[n["string"]] + n["fret"] for r in rr for n in r)


def test_gz2h_seq_passages():
    cols = [{"col": k, "notes": [{"string": 2, "fret": k % 4, "technique": None}]} for k in range(9)]
    cols[3]["notes"].append({"string": 3, "fret": None, "technique": None})                   # dead note
    rows = [{"kind": "tab_seq", "t": 1.0, "columns": cols}, {"kind": "tab_seq", "t": 5.0, "columns": cols}]
    ps, st = fg.gz2h_seq_passages(rows, spacing=0.25)
    assert len(ps) == 1 and len(ps[0]) == 9 and st["panels_duplicate_dropped"] == 1
    assert ps[0][1]["t"] == 0.25
