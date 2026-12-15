"""Listening-model notes for every screen-labelled lesson and the GuitarSet dev/test files (cached by checkpoint hash
under outputs/cache/notes/, the same cache the pipeline uses). Needed by the arrangement's role model (train lessons)
and by the triad_rule_v1 baseline in scripts/eval_chords.py.

    PYTHONPATH=src .venv/bin/python scripts/detect_lessons.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402


def main():
    import torch
    torch.set_num_threads(2)
    lm = tx.ListeningModel(tx.load_config())
    print(lm.info(), flush=True)
    jobs = [(f"lesson_{v}", cd.audio_for(v)) for v in cd.screen_ids()]
    jobs += [(f"gs_{p.stem}", cd.gs_audio(p.stem)) for p in cd.gs_files()]
    for key, audio in jobs:
        t = time.time()
        n = lm.detect(Path(audio), f"chordeval-{key}")
        print(key, len(n), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    main()
