"""Measure non-model playability upgrades on Layla (report-only):
  1. Stem-routed beats (`drums_plus_bass`) and chords (`guitar_other_bass`)
  2. Repeat-section onset-probability pooling across aligned section bars for Kong
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import detector_round6 as d6  # noqa: E402
import model_app_eval as mae  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402


def pool_repeat_probs(on: np.ndarray, bars: list[dict], fps: float = 100.0, alpha: float = 0.35) -> np.ndarray:
    """Average onset probabilities across repeated occurrences of the same section label (bar-aligned).

    Each bar in `bars` has {t, t_end, section}. Group contiguous sections by section letter, align bars within each
    occurrence by bar index, resample each bar to a fixed grid (128 frames), average across occurrences, and blend
    back into `on` with weight `alpha`: `(1 - alpha) * on + alpha * pooled`.
    """
    if alpha <= 0 or not bars:
        return on
    # Group contiguous runs of the same section label
    runs = []
    for b in bars:
        sec = b.get("section")
        if not sec:
            continue
        if runs and runs[-1][0] == sec:
            runs[-1][1].append(b)
        else:
            runs.append((sec, [b]))
    by_sec = defaultdict(list)
    for sec, bs in runs:
        by_sec[sec].append(bs)

    out = on.copy()
    T, P = on.shape
    GRID = 128
    for sec, occs in by_sec.items():
        if len(occs) < 2:
            continue
        max_b = max(len(o) for o in occs)
        for bi in range(max_b):
            slices = []
            for o in occs:
                if bi >= len(o):
                    continue
                a = max(0, int(round(o[bi]["t"] * fps)))
                b = min(T, int(round(o[bi]["t_end"] * fps)))
                if b - a < 8:
                    continue
                idx = np.linspace(a, b - 1, GRID)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, b - 1)
                w = (idx - lo)[:, None]
                res = on[lo] * (1.0 - w) + on[hi] * w
                slices.append((a, b, res))
            if len(slices) < 2:
                continue
            mean_bar = np.mean([s[2] for s in slices], axis=0)
            for a, b, _ in slices:
                n = b - a
                idx = np.linspace(0, GRID - 1, n)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, GRID - 1)
                w = (idx - lo)[:, None]
                back = mean_bar[lo] * (1.0 - w) + mean_bar[hi] * w
                out[a:b] = (1.0 - alpha) * out[a:b] + alpha * back
    return out


def main():
    vid = "Q_L-0Ryhmic"
    res = {"video": vid, "stem_routing": {}, "repeat_pooling": {}}

    # 1. Stem-routed beats & chords
    for label, b_in, c_in in (
        ("baseline_mix", "mix", "mix"),
        ("beats_drums_bass", "drums_plus_bass", "mix"),
        ("chords_guitar_other_bass", "mix", "guitar_other_bass"),
        ("both_stems", "drums_plus_bass", "guitar_other_bass"),
    ):
        cfg = tx.load_config(detector="kong", playing_model_dir="../gta-model/models/playing_model_r4",
                             beats_input=b_in, chords_input=c_in)
        t0 = time.time()
        tr = tx.transcribe(vid, cfg)
        ev = mae.layla(tr)
        ph = d6.phrase_precision(tr["notes"])["50ms"]
        row = {
            "bars": len(tr["bars"]),
            "chords_root": ev.get("chords", {}).get("root"),
            "chords_majmin": ev.get("chords", {}).get("majmin"),
            "notes": len(tr["notes"]),
            "note_R": ev["lesson_licks_sparse"]["note_recall_50ms"]["p"],
            "phrase_P": ph["precision_in_phrases"].get("p"),
            "phrase_F1": ph["f1"],
            "e2e_R": ev["lesson_licks_sparse"]["end_to_end_recall"]["p"],
            "wall_s": round(time.time() - t0, 1),
        }
        res["stem_routing"][label] = row
        print("STEM", label, row, flush=True)

    # 2. Repeat-section onset-probability pooling on baseline Kong
    cfg = tx.load_config(detector="kong", playing_model_dir="../gta-model/models/playing_model_r4")
    base_tr = tx.transcribe(vid, cfg)
    audio, _ = tx.fetch_audio(vid, cfg)
    sha = tx.sha256_file(audio)[:16]
    det_audio, _ = tx.detector_input_audio(audio, sha, cfg)
    det = tx.get_detector("kong", cfg)
    on, fr = det.probabilities(det_audio, f"{vid}-{sha}-guitar_plus_other")
    pred, _ = tx.fingering_stage(cfg["fingering"], cfg)
    for alpha in (0.0, 0.2, 0.35, 0.5):
        on_p = pool_repeat_probs(on, base_tr["bars"], fps=100.0, alpha=alpha)
        raw = det.decode_probs(on_p, fr)
        tab = pred.predict(raw, audio, video_id=vid, source_notes="kong_pool")
        t_mod = dict(base_tr, notes=tab["notes"])
        ev = mae.layla(t_mod)
        ph = d6.phrase_precision(tab["notes"])["50ms"]
        row = {
            "alpha": alpha,
            "notes": len(tab["notes"]),
            "note_R": ev["lesson_licks_sparse"]["note_recall_50ms"]["p"],
            "phrase_P": ph["precision_in_phrases"].get("p"),
            "phrase_F1": ph["f1"],
            "e2e_R": ev["lesson_licks_sparse"]["end_to_end_recall"]["p"],
        }
        res["repeat_pooling"][f"alpha_{alpha:g}"] = row
        print("POOL", alpha, row, flush=True)

    dst = ROOT / "results" / "playability-upgrades-layla.json"
    dst.write_text(json.dumps(res, indent=1))
    print("->", dst, flush=True)


if __name__ == "__main__":
    main()
