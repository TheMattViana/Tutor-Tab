"""Pilot: "teach once, label every repeat" on clapton-w1 (CLOUD; uses committed chroma + notes).

For each tutorial with an original recording: take the densest 12 s span of verified,
string-specific events (few-shot grounding), find every occurrence of that span in the original
(subsequence DTW over 12 transpositions), copy the events onto each occurrence, and check whether
the copied pitch class sounds in the original within ±0.75 s, against a near-miss (±1-2 semitone)
control. Writes results/propagation-pilot.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab.ground import NoteIndex, load_notes  # noqa: E402
from tutortab.structure import find_occurrences, propagate  # noqa: E402

SYSTEM, SPAN_S, TOL = "fewshot", 12.0, 0.75


def npz(v):
    d = np.load(ROOT / f"data/chroma/{v}.npz")
    return d["chroma"].astype(np.float32), d["beat_times"].astype(float)


def main() -> None:
    man = list(csv.DictReader(open(ROOT / "data/manifest.csv")))
    rows, tot = [], {"tutorial_events": 0, "propagated": 0, "heard": 0, "control_heard": 0}
    for song in sorted({r["song_id"] for r in man if r["kind"] == "original" and r["status"] == "features"}):
        orig = next(r["video_id"] for r in man if r["song_id"] == song and r["kind"] == "original" and r["status"] == "features")
        oc, ot = npz(orig)
        idx = NoteIndex(load_notes(ROOT / f"data/notes/{orig}.csv"))
        for tut in [r["video_id"] for r in man if r["song_id"] == song and r["kind"] == "tutorial" and r["status"] == "features"]:
            tc, tt = npz(tut)
            ev = [json.loads(l) for l in open(ROOT / f"outputs/grounding/{SYSTEM}/{tut}.jsonl")]
            good = [e for e in ev if e.get("verified") and e.get("played_time") is not None
                    and (e.get("grounded") or {}).get("n_pitches", 9) <= 2]
            if len(good) < 3:
                continue
            times = sorted(e["played_time"] for e in good)
            n, s0 = max((sum(1 for t in times if s <= t < s + SPAN_S), s) for s in times)
            b0, b1 = int(np.searchsorted(tt, s0 - 1)), int(np.searchsorted(tt, s0 + SPAN_S))
            if b1 - b0 < 8:
                continue
            occ = find_occurrences(tc[:, b0:b1], oc)
            span = [e for e in good if s0 - 1 <= e["played_time"] <= s0 + SPAN_S]
            prop = propagate(span, tt[b0:b1], ot, occ, orig)

            def heard(e, k=0):
                return any(x.midi % 12 == (e["grounded"]["midi"] + k) % 12
                           for x in idx.window(e["played_time"] - TOL, e["played_time"] + TOL))
            h = sum(heard(e) for e in prop)
            c = sum(heard(e, k) for e, k in zip(prop, [1, -1, 2, -2] * 9999))
            rows.append({"song": song, "tutorial": tut, "original": orig, "span_events": len(span),
                         "occurrences": len(occ), "transpose": occ[0].transpose if occ else None,
                         "propagated": len(prop), "heard": h, "control_heard": c})
            for k, v in (("tutorial_events", len(span)), ("propagated", len(prop)), ("heard", h), ("control_heard", c)):
                tot[k] += v
    tot["multiplier"] = round(tot["propagated"] / max(tot["tutorial_events"], 1), 2)
    tot["heard_rate"] = round(tot["heard"] / max(tot["propagated"], 1), 3)
    tot["control_rate"] = round(tot["control_heard"] / max(tot["propagated"], 1), 3)
    tot["lessons_with_no_occurrence"] = sum(r["occurrences"] == 0 for r in rows)
    out = ROOT / "results/propagation-pilot.json"
    out.write_text(json.dumps({"summary": tot, "rows": rows}, indent=2))
    print(json.dumps(tot, indent=2))


if __name__ == "__main__":
    main()
