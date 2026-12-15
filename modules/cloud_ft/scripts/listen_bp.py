"""Basic Pitch notes for every on-screen tab video that has audio (or a downloaded video) but no cached notes.

    python scripts/listen_bp.py [--ids a,b]

Writes outputs/cache/listening/bp_notes/<id>.csv (gitignored) with the same Basic Pitch defaults as
scripts/transcribe_baseline.py. Videos without an audio file are decoded from gta-video/data/video/<id>.mp4 to a
temporary 44.1 kHz WAV first (deleted afterwards). Resumable: ids with a CSV anywhere in listen_data.BP_DIRS are skipped.
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import listen_data as ld  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids")
    a = ap.parse_args()
    from transcribe_baseline import run_basic_pitch
    ids = a.ids.split(",") if a.ids else ld.screen_ids()
    for vid in ids:
        if ld.bp_csv(vid) is not None:
            continue
        src = ld.audio_source(vid)
        if src is None:
            print(f"{vid}: no audio or video, skipped", flush=True)
            continue
        out = ROOT / "outputs/cache/listening/bp_notes" / f"{vid}.csv"
        t0 = time.time()
        if src.suffix.lower() in (".mp4", ".mkv"):
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / f"{vid}.wav"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "44100",
                                str(wav)], check=True)
                run_basic_pitch(wav, out)
        else:
            run_basic_pitch(src, out)
        print(f"{vid}: {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
