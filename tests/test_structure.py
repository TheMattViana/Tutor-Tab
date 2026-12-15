import numpy as np

from tutortab.structure import find_occurrences, map_time, propagate, structure

rng = np.random.default_rng(0)


def section(pcs, beats=16):
    """A section = a repeating 4-chord pattern given as lists of pitch classes."""
    cols = []
    for b in range(beats):
        v = np.full(12, 0.05)
        v[pcs[(b // 4) % len(pcs)]] = 1.0
        cols.append(v)
    return np.array(cols).T


VERSE = section([[0, 4, 7], [9, 0, 4], [5, 9, 0], [7, 11, 2]])      # C Am F G
CHORUS = section([[5, 9, 0], [7, 11, 2], [4, 7, 11], [9, 0, 4]])    # F G Em Am
SOLO = section([[2, 5, 9], [7, 11, 2]])                              # Dm G


def noisy(x):
    return np.clip(x + rng.normal(0, 0.03, x.shape), 0, None)


def test_structure_finds_repeats():
    song = noisy(np.hstack([VERSE, CHORUS, VERSE, CHORUS, SOLO, CHORUS]))
    labels = [s.label for s in structure(song)]
    # verse/chorus repeats share labels; the solo is new
    assert labels[0] == labels[2] and labels[1] == labels[3] == labels[-1]
    assert labels[0] != labels[1] and labels[4] not in (labels[0], labels[1])


def test_find_every_chorus_even_transposed():
    song = noisy(np.hstack([VERSE, CHORUS, VERSE, CHORUS, SOLO, CHORUS]))
    taught = noisy(np.roll(CHORUS, -2, axis=0))     # tutorial played 2 semitones lower (e.g. capo)
    occ = find_occurrences(taught, song)
    starts = [o.start_beat for o in occ]
    assert len(occ) == 3 and all(any(abs(s - t) <= 2 for s in starts) for t in (16, 48, 80))
    assert all(o.transpose == 2 for o in occ)


def test_propagate_maps_times_and_transposes():
    song = noisy(np.hstack([VERSE, CHORUS, VERSE, CHORUS]))
    taught = noisy(CHORUS)
    q_times = np.arange(taught.shape[1]) * 0.5 + 100.0   # tutorial demo starts at 100 s
    r_times = np.arange(song.shape[1]) * 0.5             # original: 0.5 s per beat
    occ = find_occurrences(taught, song)
    ev = {"event_id": "t-e1", "played_time": 102.0, "candidates": [{"string": 2, "fret_abs": 5, "midi": 64, "prior": 1.0}]}
    out = propagate([ev], q_times, r_times, occ, "orig")
    times = sorted(e["played_time"] for e in out)
    assert len(out) == 2
    assert abs(times[0] - (8.0 + 2.0)) <= 1.0 and abs(times[1] - (24.0 + 2.0)) <= 1.0
    assert all(e["verified"] is None and e["source"] == "propagated:t-e1" for e in out)


def test_propagate_shifts_pitch_up_by_transpose():
    song = noisy(np.hstack([VERSE, CHORUS, VERSE, CHORUS]))
    taught = noisy(np.roll(CHORUS, -2, axis=0))          # tutorial 2 semitones lower than the record
    occ = find_occurrences(taught, song)
    assert occ and all(o.transpose == 2 for o in occ)
    ev = {"event_id": "t", "played_time": 1.0, "candidates": [{"string": 2, "fret_abs": 3, "midi": 62, "prior": 1.0}]}
    out = propagate([ev], np.arange(taught.shape[1]) * 0.5, np.arange(song.shape[1]) * 0.5, occ, "o")
    assert all(e["candidates"][0]["midi"] == 64 for e in out)   # D4 in the lesson sounds as E4 on the record


def test_map_time_identity_path():
    q = np.arange(10, dtype=float)
    r = np.arange(10, dtype=float) + 50
    assert map_time(3.0, q, r, [(i, i) for i in range(10)]) == 53.0


def test_structure_handles_pickup_intro():
    song = noisy(np.hstack([SOLO[:, :8], VERSE, CHORUS, VERSE, CHORUS]))   # 8-beat pickup shifts the phrase grid
    secs = structure(song)
    assert [s.start_beat for s in secs] == [0, 8, 24, 40, 56]
    labels = [s.label for s in secs]
    assert labels[1] == labels[3] and labels[2] == labels[4] and labels[1] != labels[2]
