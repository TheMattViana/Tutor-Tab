"""Round 6, item 4: Layla (Unplugged) note scores for the served detector (r2-s0), the exported round-6 model and
Basic Pitch. A report number only: nothing is chosen on it.

    python scripts/listen_layla.py --runs r2-s0,export/r6 [--out results/listening-layla.json]

Reference and scoring as gta-arrange's scripts/model_app_eval.py `layla()`: the lesson-key chart
../gta-arrange/app/charts/layla-unplugged-eric-clapton.json, its `tab` (265 lesson-lick notes placed on the record;
pitch = open string + fret), a SPARSE reference (not every played note), tab_eval.evaluate with offset 0.0, note
recall at +-50 ms (and +-100 ms). Precision is not defined against a sparse reference; as a labelled extra we also
report precision inside the lick phrases (spans: runs of lick notes with gaps <= 1.0 s, +-0.1 s), which still
counts notes the other guitar or the bass plays there, so it is a lower bound.
Notes: each run's detect_file (best.pt + thresholds.json, the same entry point gta-arrange calls) on
../gta-features/data/audio/Q_L-0Ryhmic.m4a; Basic Pitch: the stored data/notes CSV (same audio).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

GH = ROOT.parent
VID = "Q_L-0Ryhmic"
CHART = GH / "gta-arrange/app/charts/layla-unplugged-eric-clapton.json"
AUDIO = GH / "gta-features/data/audio/Q_L-0Ryhmic.m4a"
BP = GH / "gta-features/data/notes/Q_L-0Ryhmic.csv"


def ref_tabs():
    ref = json.loads(CHART.read_text())
    notes = [{"t": n["t"], "pitch": te.OPEN_MIDI[n["s"]] + n["f"], "string": n["s"], "fret": n["f"], "dur": None}
             for n in ref["tab"]]
    sparse = te.make_tab(notes, video_id=VID, source="lesson_key_chart", full_spans=None, sparse=True)
    spans = te.runs_to_spans(sorted(n["t"] for n in notes), 1.0, 0.1)
    phr = te.make_tab(notes, video_id=VID, source="lesson_key_chart", full_spans=spans, sparse=False)
    return sparse, phr, spans


def score(pred):
    sparse, phr, spans = ref_tabs()
    pt = te.make_tab([{"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur")} for n in pred], video_id=VID, source="det")
    ev = te.evaluate(sparse, pt, offset=0.0)
    ev2 = te.evaluate(phr, pt, offset=0.0)
    nd, nd2 = ev["note_detection"]["by_tol"], ev2["note_detection"]["by_tol"]
    out = {"notes_detected": len(pred), "ref_notes": len(sparse["notes"]),
           "note_recall_50ms": nd["50ms"]["recall"], "note_recall_100ms": nd["100ms"]["recall"],
           "precision_in_lick_phrases_50ms": nd2["50ms"]["precision"], "precision_in_lick_phrases_100ms": nd2["100ms"]["precision"],
           "lick_phrase_seconds": round(sum(b - a for a, b in spans), 1)}
    for tol in ("50ms", "100ms"):
        r = out[f"note_recall_{tol}"]["p"]
        p = (out[f"precision_in_lick_phrases_{tol}"] or {}).get("p") or 0.0
        out[f"f1_in_lick_phrases_{tol}"] = round(2 * p * r / (p + r), 4) if p + r else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="r2-s0")
    ap.add_argument("--out", default=str(ROOT / "results/listening-layla.json"))
    a = ap.parse_args()
    from tutortab.listen_model import detect_file
    res = {"what": __doc__.split("\n\n")[0].strip(), "reference": str(CHART.relative_to(GH)), "scores": {}}
    res["scores"]["basic_pitch"] = score(notes_from_basic_pitch_csv(BP))
    for run in a.runs.split(","):
        rd = ROOT / "models/listening" / run
        th = json.loads((rd / "thresholds.json").read_text())
        notes = detect_file(AUDIO, rd, "cpu")
        res["scores"][run] = dict(score(notes), onset_thr=th["onset_thr"], frame_thr=th["frame_thr"])
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res["scores"].items():
        print(f"{k:14s} n={v['notes_detected']:5d} R50 {v['note_recall_50ms']['p']:.3f} R100 {v['note_recall_100ms']['p']:.3f} "
              f"P50(phrases) {(v['precision_in_lick_phrases_50ms'] or {}).get('p')} F1_50 {v['f1_in_lick_phrases_50ms']}")


if __name__ == "__main__":
    main()
