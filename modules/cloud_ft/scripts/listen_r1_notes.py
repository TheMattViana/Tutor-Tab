"""Round-1 checkpoints on the round-2 test sets: notes for every test file that round 1 never scored.

    python scripts/listen_r1_notes.py [--runs gs_aug_screen-s0] [--check 05_BN1-129-Eb_comp,5KkMehl9chg]

Uses the frozen round-1 model code (src/tutortab/listen_model_r1.py, MIDI 40..88) with each run's own dev-tuned
thresholds (thresholds.json, chosen in round 1), on the same windows as round 1 (merged runs +-3 s for on-screen
videos, whole file for GuitarSet). Files round 1 already scored keep their round-1 CSV. --check recomputes files
that round 1 did score and reports how many notes differ (should be ~0; proves the frozen copy reproduces round 1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab import listen_model_r1 as M1  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def predict_r1(model, it, dev):
    x = TL.audio_of(it)
    if it["kind"] == "guitarset":
        return M1.infer(model, x, dev)
    T = len(x) // ld.HOP + 1
    P_on = np.zeros((T, M1.N_PITCH), np.float32)
    P_fr = np.zeros((T, M1.N_PITCH), np.float32)
    for w0, w1 in TL.merged_windows(it["spans"], 3.0, len(x) / ld.SR):
        on, fr = M1.infer(model, x[int(w0 * ld.SR):int(w1 * ld.SR)], dev)
        f0 = ld.frame_of(w0)
        n = min(len(on), T - f0)
        P_on[f0:f0 + n] = on[:n]
        P_fr[f0:f0 + n] = fr[:n]
    return P_on, P_fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="gs_aug_screen-s0")
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    dev = TL.device()
    gs, sc = TL.test_items()
    for run in a.runs.split(","):
        rd = TL.CK / run
        th = json.loads((rd / "thresholds.json").read_text())
        model = M1.load(rd / "best.pt", dev)[0]
        for vid in [v for v in a.check.split(",") if v]:
            it = next(d for d in gs + sc if d["id"] == vid)
            on, fr = predict_r1(model, it, dev)
            new = M1.decode(on, fr, th["onset_thr"], th["frame_thr"])
            old = notes_from_basic_pitch_csv(TL.notes_path(run, vid))
            ko = {(round(n["t"], 2), n["pitch"]) for n in old}
            kn = {(round(n["t"], 2), n["pitch"]) for n in new}
            log(f"check {run} {vid}: round-1 CSV {len(old)} notes, recomputed {len(new)}, "
                f"in both {len(ko & kn)}, only old {len(ko - kn)}, only new {len(kn - ko)}")
        done = 0
        for it in gs + sc:
            f = TL.notes_path(run, it["id"])
            if f.exists():
                continue
            on, fr = predict_r1(model, it, dev)
            M1.write_notes_csv(M1.decode(on, fr, th["onset_thr"], th["frame_thr"]), f)
            done += 1
            log(f"{run} {it['id']} {it.get('channel', 'guitarset')}: written")
        log(f"{run}: {done} new test files (thresholds onset {th['onset_thr']} frame {th['frame_thr']})")


if __name__ == "__main__":
    main()
