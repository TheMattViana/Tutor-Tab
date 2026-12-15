"""Score a predicted tab against a reference tab (tutortab.tab_eval), or report playability of one tab.

    python scripts/eval_tab.py --ref REF --ref-format FMT --pred PRED.tab.json [--offset auto|0|<s>] [--out res.json]
    python scripts/eval_tab.py --pred PRED.tab.json                      # playability only, no reference

FMT is one of:
  tab            a harness tab file (<id>.tab.json)
  screen         data/screen_labels/<id>.jsonl (on-screen tab reader; dense inside tab runs)
                 options: --capo N, --run-gap S, --span-modes playthrough[,lesson]
  video_labels   data/video_labels/<id>.jsonl (rows the labeler kept; sparse; onsets from Basic Pitch)
  rq3            results/rq3-test-notes.jsonl (needs --video-id; sparse; onsets from Basic Pitch)
  silver         data/silver/<system>.jsonl (needs --video-id; sparse)
  reference      annotations/reference/<id>.jsonl, grounded on data/notes/<id>.csv (sparse)
  guitarset      GuitarSet .jams (dense; exact string/fret from the hexaphonic pickup)

Every block of the output says what it was computed over. Precision (note detection and end to end)
is only computed inside the reference's fully labeled spans; sparse references report recall only.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import tab_eval, tab_io  # noqa: E402


def load_reference(path: str, fmt: str, *, video_id=None, capo=None, run_gap=tab_io.SCREEN_RUN_GAP_S,
                   span_modes=None, notes_dir=ROOT / "data/notes") -> dict:
    if fmt == "tab":
        return tab_io.load_tab(path)
    if fmt == "screen":
        return tab_io.from_screen_labels(path, capo=capo, run_gap=run_gap, span_modes=span_modes)
    if fmt == "video_labels":
        return tab_io.from_video_labels(path)
    if fmt == "rq3":
        return tab_io.from_rq3_notes(path, video_id)
    if fmt == "silver":
        return tab_io.from_silver(path, video_id)
    if fmt == "reference":
        vid = Path(path).stem
        return tab_io.from_reference(path, Path(notes_dir) / f"{vid}.csv")
    if fmt == "guitarset":
        return tab_io.from_guitarset_jams(path)
    raise SystemExit(f"unknown --ref-format {fmt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref")
    ap.add_argument("--ref-format", default="tab")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--video-id")
    ap.add_argument("--offset", default="auto")
    ap.add_argument("--max-offset", type=float, default=1.0)
    ap.add_argument("--capo", type=int)
    ap.add_argument("--run-gap", type=float, default=tab_io.SCREEN_RUN_GAP_S)
    ap.add_argument("--span-modes")
    ap.add_argument("--out")
    a = ap.parse_args()
    pred = tab_io.load_tab(a.pred)
    if not a.ref:
        res = {"video_id": pred.get("video_id"), "prediction": pred.get("source"), "playability": tab_eval.playability(pred)}
    else:
        ref = load_reference(a.ref, a.ref_format, video_id=a.video_id or pred.get("video_id"), capo=a.capo,
                             run_gap=a.run_gap, span_modes=set(a.span_modes.split(",")) if a.span_modes else None)
        off = a.offset if a.offset == "auto" else float(a.offset)
        res = tab_eval.evaluate(ref, pred, offset=off, max_offset=a.max_offset)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
