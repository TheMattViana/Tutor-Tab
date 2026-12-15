"""Public pretrained chord recognizer baseline: madmom's CNN chord features + CRF decoder (Korzeniowski & Widmer 2016,
major/minor + N vocabulary). Runs in its own venv (.venv-madmom, madmom from github.com/CPJKU/madmom; the models
ship with madmom under CC BY-NC-SA 4.0, used here for evaluation only).

    .venv-madmom/bin/python scripts/madmom_chords.py jobs.json    # [[audio, out.json], ...]; existing outputs skipped
Output: [[t0, t1, "C:maj"], ...] (madmom's own labels, Harte syntax).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from madmom.features.chords import CNNChordFeatureProcessor, CRFChordRecognitionProcessor


def main(jobs_file):
    jobs = json.loads(Path(jobs_file).read_text())
    feat = CNNChordFeatureProcessor()
    crf = CRFChordRecognitionProcessor()
    for audio, out in jobs:
        if Path(out).exists():
            continue
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", audio, "-ac", "1", "-ar", "44100", str(wav)], check=True)
            segs = crf(feat(str(wav)))
        res = [[float(a), float(b), str(lab)] for a, b, lab in segs]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res))
        print(out, len(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
