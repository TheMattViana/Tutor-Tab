"""Beat / downbeat activations of a recording from the Beat This! network (CPJKU, ISMIR 2024).

Runs in its own venv (torch + beat_this), see scripts/lesson_chart.py --help:
    python3.11 -m venv .venv-beats
    .venv-beats/bin/pip install torch==2.5.1 torchaudio==2.5.1 soundfile soxr einops rotary-embedding-torch \\
        "git+https://github.com/CPJKU/beat_this.git"
    .venv-beats/bin/python scripts/beat_activations.py <audio> <out.npz>

Writes beat / downbeat probabilities at 50 frames per second, plus the network's own peak-picked
beats and downbeats (for comparison only; scripts/lesson_chart.py does its own decoding).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from beat_this.inference import Audio2Frames, Audio2Beats


def main(audio: str, out: str) -> None:
    with tempfile.TemporaryDirectory() as td:          # decode any container (m4a/webm) with ffmpeg
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", audio, "-ac", "1", "-ar", "22050", str(wav)], check=True)
        sig, sr = sf.read(wav, dtype="float32")
    a2f = Audio2Frames(checkpoint_path="final0", device="cpu")
    beat, down = a2f(sig, sr)
    a2b = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    b, d = a2b(sig, sr)
    np.savez_compressed(out, fps=50, beat=torch.sigmoid(beat).numpy().astype(np.float32),
                        downbeat=torch.sigmoid(down).numpy().astype(np.float32),
                        net_beats=np.asarray(b), net_downbeats=np.asarray(d))
    print(f"{out}: {len(beat)} frames, {len(b)} beats, {len(d)} downbeats")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
