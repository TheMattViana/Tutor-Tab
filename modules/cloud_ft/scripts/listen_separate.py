"""Optional front end: source separation with a public pretrained Demucs model (htdemucs_6s has a guitar stem).

Runs in its own venv (the main env has no torchaudio/demucs):
    python3.11 -m venv .venv && .venv/bin/pip install demucs soundfile
    .venv/bin/python scripts/listen_separate.py <audio-or-video> ... --out outputs/cache/listening/stems
Weights come from Demucs' official release (downloaded by demucs.pretrained on first use, cached under ~/.cache/torch).
Writes <out>/<model>/<stem>/<id>.wav (16 kHz mono float) for the guitar and other stems, and prints the seconds of
compute per minute of audio. Resumable: existing outputs are skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np


SEG_S, PAD_S = 300.0, 5.0     # separate in 5-minute segments with 5 s of context on each side


def load(src: Path, sr: int) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype=np.float32)
    return x.reshape(-1, 2).T.copy()


def to16k_mono(y: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly
    m = y.mean(0)
    g = np.gcd(sr, 16000)
    return resample_poly(m, 16000 // g, sr // g).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="htdemucs_6s")
    ap.add_argument("--stems", default="guitar,other")
    ap.add_argument("--out", default="outputs/cache/listening/stems")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    model = get_model(a.model)
    model.eval()
    stems = a.stems.split(",")
    log = []
    for f in map(Path, a.files):
        vid = f.stem
        outs = {s: Path(a.out) / a.model / s / f"{vid}.wav" for s in stems}
        if all(p.exists() for p in outs.values()):
            continue
        x = load(f, model.samplerate)
        ref = x.mean(0)
        mu, sd = float(ref.mean()), float(ref.std() + 1e-8)
        del ref
        t0 = time.time()
        sr = model.samplerate
        seg, pad = int(SEG_S * sr), int(PAD_S * sr)
        parts = {s: [] for s in stems}
        n = x.shape[1]
        for a0 in range(0, n, seg):           # one segment at a time (+-PAD_S context, trimmed): memory ~ one segment
            lo, hi = max(0, a0 - pad), min(n, a0 + seg + pad)
            with torch.no_grad():
                wav = torch.tensor((x[:, lo:hi] - mu) / sd)[None]
                y = apply_model(model, wav, device=a.device, shifts=1, split=True, overlap=0.25, progress=False)[0]
            y = y.cpu().numpy() * sd + mu
            keep = slice(a0 - lo, a0 - lo + min(seg, n - a0))
            for s in stems:
                parts[s].append(to16k_mono(y[model.sources.index(s)][:, keep], sr))
            del y, wav
        dt = time.time() - t0
        for s, p in outs.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, np.concatenate(parts[s]), 16000, subtype="FLOAT")
        del parts
        mins = x.shape[1] / model.samplerate / 60
        rec = {"id": vid, "audio_min": round(mins, 2), "compute_s": round(dt, 1), "s_per_audio_min": round(dt / mins, 1),
               "device": a.device, "model": a.model}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        lf = Path(a.out) / a.model / "timing.jsonl"
        with lf.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
