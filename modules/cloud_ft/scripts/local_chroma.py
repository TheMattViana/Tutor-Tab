"""LOCAL ONLY (Antigravity / laptop). Beat-synchronous chroma + MFCC for song-structure analysis.

Writes data/chroma/<id>.npz (small, committable) so the cloud side can find repeats
(verse/chorus/solo) without the raw audio.

Usage: python scripts/local_chroma.py <youtube_video_id> [--audio PATH]
(local_features.sh calls this with its temporary WAV)
"""
import argparse
import glob
from pathlib import Path

import librosa
import numpy as np

HOP = 512


def features(video_id: str, audio: str | None = None) -> Path:
    audio = audio or sorted(glob.glob(f"data/audio/{video_id}.*"))[0]
    y, sr = librosa.load(audio, sr=22050, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    y_harm = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)
    chroma_b = librosa.util.sync(chroma, beats, aggregate=np.median)
    mfcc_b = librosa.util.sync(mfcc, beats, aggregate=np.mean)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    out = Path(f"data/chroma/{video_id}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        beat_times=beat_times.astype(np.float32),
        chroma=chroma_b.astype(np.float16),
        mfcc=mfcc_b.astype(np.float16),
        tempo=np.float32(np.atleast_1d(tempo)[0]),
        duration=np.float32(len(y) / sr),
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--audio", default=None)
    a = ap.parse_args()
    print(features(a.video_id, a.audio))
