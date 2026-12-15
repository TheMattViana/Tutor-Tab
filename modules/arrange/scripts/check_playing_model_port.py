"""Does this worktree's tab_predict.PlayingModel decode like gta-model's (the exporting repo)? -> stdout JSON.

    PYTHONPATH=src .venv/bin/python scripts/check_playing_model_port.py [--video ID] [--n 200] [--model-dir DIR]

Takes the first n Basic Pitch notes of a dev-side lesson (frozen data/eval/split.json), decodes them with
both implementations (gta-model's in a subprocess with its own src/ on the path), same model export, and
reports how many notes get the same (string, fret).
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
MODEL_DIR = GH / "gta-model/models/playing_model"
NOTE_DIRS = [ROOT / "data/notes", GH / "Guitar-Transcript-App/data/notes"]

RUNNER = r'''
import json, sys
from tutortab import tab_predict as tp
a = json.load(open(sys.argv[1]))
tab = tp.PlayingModel(a["model_dir"]).predict(a["notes"], a["audio"], capo=0, tuning="standard")
json.dump([[n.get("string"), n.get("fret")] for n in tab["notes"]], open(sys.argv[2], "w"))
'''


def notes_of(vid, n):
    for d in NOTE_DIRS:
        p = d / f"{vid}.csv"
        if p.exists():
            rows = list(csv.DictReader(open(p)))[:n]
            return [{"t": float(r["start_time_s"]), "dur": float(r["end_time_s"]) - float(r["start_time_s"]),
                     "pitch": int(r["pitch_midi"])} for r in rows if 40 <= int(r["pitch_midi"]) <= 88]
    return None


def pick_video():
    from tutortab import chord_data as cd
    for vid, sd in sorted(cd.splits().items()):
        if sd == "dev" and cd.audio_for(vid) is not None and notes_of(vid, 1):
            return vid
    return None


def compare(vid=None, n=200, model_dir=MODEL_DIR, py=sys.executable):
    from tutortab import chord_data as cd
    from tutortab import tab_predict as tp
    vid = vid or pick_video()
    notes = notes_of(vid, n)
    audio = str(cd.audio_for(vid))
    ours = [[x.get("string"), x.get("fret")] for x in tp.PlayingModel(model_dir).predict(notes, audio)["notes"]]
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps({"model_dir": str(model_dir), "notes": notes, "audio": audio}))
        subprocess.run([py, "-c", RUNNER, str(inp), str(out)], check=True, cwd=str(GH / "gta-model"),
                       env={"PYTHONPATH": str(GH / "gta-model/src"), "OMP_NUM_THREADS": "3", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"})
        theirs = json.loads(out.read_text())
    same = sum(a == b for a, b in zip(ours, theirs))
    return {"video": vid, "model_dir": str(model_dir), "notes": len(ours), "same": same,
            "match": same == len(ours) == len(theirs)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    a = ap.parse_args()
    print(json.dumps(compare(a.video, a.n, Path(a.model_dir))))
