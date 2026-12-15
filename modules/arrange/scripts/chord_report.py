"""Collect the chord evaluations into results/chord-model.json (numbers only; no transcriptions).

    PYTHONPATH=src .venv/bin/python scripts/chord_report.py --runs c1 c2 --final c2

Reads outputs/cache/chords/eval-<run>-<split>.json (scripts/eval_chords.py) for dev and test, plus the training
logs (models/chords/<run>/log.json) and the inventory of lesson ids used.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402


def load(run, split):
    p = cd.CACHE / f"eval-{run}-{split}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["c1", "c2"])
    ap.add_argument("--final", default="c2")
    ap.add_argument("--notes", nargs="*", default=[])
    a = ap.parse_args(argv)
    inv = json.loads((cd.CACHE / "inventory.json").read_text()) if (cd.CACHE / "inventory.json").exists() else {}
    out = {
        "what": "Chord recognition: root / majmin / sevenths accuracy (mir_eval, duration weighted on a 20 Hz grid inside "
                "the reference spans), 95% file-level bootstrap intervals, per method and evaluation set.",
        "final_run": a.final,
        "sets": {"gs_comp / gs_solo": "GuitarSet (player 04 dev, 05 test), instructed chord annotation",
                 "gz2h_playthrough / gz2h_talkthrough / gz2h_unknown_mode / gz2h_all":
                     "lesson chord spans from the on-screen reader, shift checked against chroma, by lesson mode",
                 "layla": "Q_L-0Ryhmic against app/charts/layla-unplugged-eric-clapton.json (test only)",
                 "pairs": "lesson vs original recording, Needleman-Wunsch agreement of the decoded chord sequences"},
        "methods": {"chordnet": "our CRNN, beat-level decoding over meter-model bars",
                    "chordnet_frame": "our CRNN, frame-level Viterbi",
                    "template_hmm": "chroma templates + HMM baseline",
                    "triad_rule_v1": "the previous pipeline stage (triads from detected notes)",
                    "madmom": "madmom CNN chord features + CRF (Korzeniowski & Widmer 2016), pretrained, maj/min only"},
        "attribution": "GuitarSet (Xi et al., ISMIR 2018), CC BY 4.0, players 00-03 train / 04 dev / 05 test. "
                       "madmom models CC BY-NC-SA 4.0, evaluation only.",
        "lesson_ids_used": inv.get("screen_label_ids"),
        "notes": a.notes,
        "runs": {},
    }
    for run in a.runs:
        lp = ROOT / "models/chords" / run / "log.json"
        log = json.loads(lp.read_text()) if lp.exists() else {}
        out["runs"][run] = {"args": (log.get("meta") or {}).get("args"), "train_log": log.get("log"), "best_dev_score": log.get("best"),
                            "dev": load(run, "dev"), "test": load(run, "test")}
    p = ROOT / "results/chord-model.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
