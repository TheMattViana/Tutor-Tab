"""Reference labels from the strongest model (Opus 5.5), used where there is no human gold.

The human labels only 3 easy gold lessons. Opus labels the 7 `ref` lessons AND the 3 gold
lessons: its agreement with the human on gold is reported as the reference-label accuracy, and
cheaper systems are scored against the reference labels on `ref` videos. Opus reads the whole
transcript at once (so it can resolve references across the lesson), at high effort, with the
annotation guide and the few-shot examples. It cannot hear, so reference labels have no
played_time: grounding timing is scored on human gold only.

python -m tutortab.reference [--from whisper|captions] [--captions-dir DIR] [ids...]
  -> annotations/reference/<id>.jsonl   (default ids: manifest rows with split gold or ref)
"""
import argparse
import csv
import json
from pathlib import Path

from .llm_extract import extract_video
from .rules import words_from_caption_tsv, words_from_whisper

ROOT = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"


def guide_text() -> str:
    g = (ROOT / "docs/ANNOTATION_GUIDE.md").read_text()
    rules = g[g.find("## Rules"): g.find("## Pre-filled mode")]
    return ("\n\nYou are producing REFERENCE labels for evaluating other systems: be complete and exact. "
            "Annotation rules used by the human annotators (follow them):\n" + rules)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--from", dest="src", choices=["whisper", "captions"], default="whisper")
    ap.add_argument("--captions-dir", default=str(ROOT / "data/candidates/captions"))
    a = ap.parse_args()
    ids = a.ids or [r["video_id"] for r in csv.DictReader(open(ROOT / "data/manifest.csv"))
                    if r["split"] in ("gold", "ref")]
    out = ROOT / "annotations/reference" / ("" if a.src == "whisper" else "captions")
    out.mkdir(parents=True, exist_ok=True)
    for vid in ids:
        if a.src == "whisper":
            p = ROOT / f"data/transcripts/whisperx/{vid}.json"
            if not p.exists():
                print(f"{vid}: no Whisper transcript yet, skipped")
                continue
            words = words_from_whisper(p)
        else:
            words = words_from_caption_tsv((Path(a.captions_dir) / f"{vid}.tsv").read_text())
        evs = extract_video(vid, words, "reference", MODEL, window_s=1e9, effort="high", extra_system=guide_text())
        for e in evs:
            e["source"] = e["source"].replace("reference-", "reference:")
        (out / f"{vid}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))


if __name__ == "__main__":
    main()
