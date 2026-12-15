"""Beat This! activations for many files with one model load (same outputs as scripts/beat_activations.py).

    <beats venv>/bin/python scripts/beats_batch.py jobs.json      # [[audio, out.npz], ...]; existing outputs skipped
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from beat_this.inference import Audio2Frames, Audio2Beats


def main(jobs_file):
    jobs = json.loads(Path(jobs_file).read_text())
    torch.set_num_threads(2)
    a2f = Audio2Frames(checkpoint_path="final0", device="cpu")
    a2b = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    for audio, out in jobs:
        if Path(out).exists():
            continue
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", audio, "-ac", "1", "-ar", "22050", str(wav)], check=True)
            sig, sr = sf.read(wav, dtype="float32")
        beat, down = a2f(sig, sr)
        b, d = a2b(sig, sr)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, fps=50, beat=torch.sigmoid(beat).numpy().astype(np.float32),
                            downbeat=torch.sigmoid(down).numpy().astype(np.float32),
                            net_beats=np.asarray(b), net_downbeats=np.asarray(d))
        Path(tmp).rename(out)
        print(out, len(b), len(d), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
