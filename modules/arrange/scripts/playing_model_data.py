"""Per-file data cache for the playing model (GuitarSet): true notes with exact positions, Basic Pitch notes, and the
string CNN's per-string probabilities for both.

    python scripts/playing_model_data.py [--workers 8] [--limit N]

Writes outputs/cache/playing_model/data/<file>.json (gitignored), one per GuitarSet file; resumable (finished files
are skipped). Basic Pitch notes are read from the eval harness cache (gta-eval/outputs/cache/tab_eval/guitarset_notes,
read only), or recomputed into outputs/cache/playing_model/bp_notes/ when missing.
"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import tab_io  # noqa: E402
from tutortab.tab_eval import positions_for  # noqa: E402

GH = ROOT.parent
GS = GH / "gta-features/data/guitarset"
MODEL = GH / "gta-features/models/string_cnn.pt"
BP_CACHE = GH / "gta-eval/outputs/cache/tab_eval/guitarset_notes"
OUT = ROOT / "outputs/cache/playing_model/data"
MAX_FRET = 22


def bp_notes(stem: str, wav: Path) -> list[dict]:
    f = BP_CACHE / f"{stem}_mic.csv"
    if not f.exists():
        f = ROOT / "outputs/cache/playing_model/bp_notes" / f"{stem}_mic.csv"
        if not f.exists():
            from transcribe_baseline import run_basic_pitch
            run_basic_pitch(wav, f)
    return tab_io.notes_from_basic_pitch_csv(f)


_CNN = None


def _init():
    import torch
    torch.set_num_threads(1)


def job(jams: str):
    global _CNN
    jams = Path(jams)
    out_f = OUT / f"{jams.stem}.json"
    if out_f.exists():
        return jams.stem, 0.0
    t0 = time.time()
    from tutortab.tab_predict import StringCNN
    if _CNN is None:
        _CNN = StringCNN(MODEL, "cpu")
    wav = GS / "audio_mono-mic" / f"{jams.stem}_mic.wav"
    ref = tab_io.from_guitarset_jams(jams)
    true = [{"t": n["t"], "pitch": n["pitch"], "dur": n["dur"], "string": n["string"], "fret": n["fret"]}
            for n in sorted(ref["notes"], key=lambda n: (n["t"], n["pitch"]))]
    bp = bp_notes(jams.stem, wav)
    _CNN._load() if _CNN._model is None else None
    audio = _CNN._tsm.load_audio(wav)
    for ns in (true, bp):
        opts = [positions_for(n["pitch"], "standard", 0, MAX_FRET) for n in ns]
        probs = _CNN.string_probs(ns, opts, wav, audio=audio)
        for n, p in zip(ns, probs):
            n["cnn"] = [round(x, 5) for x in p] if p is not None else None
    rec = {"file": jams.stem, "player": jams.stem[:2], "mode": jams.stem.rsplit("_", 1)[1],
           "style": jams.stem.split("_")[1].split("-")[0], "duration_s": ref["meta"]["duration_s"],
           "true": true, "bp": bp}
    out_f.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(out_f)
    return jams.stem, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    files = sorted((GS / "annotation").glob("*.jams"))[: a.limit]
    todo = [str(f) for f in files if not (OUT / f"{f.stem}.json").exists()]
    print(f"{len(files)} files, {len(todo)} to do", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for i, (stem, dt) in enumerate(pool.imap_unordered(job, todo), 1):
            print(f"{i}/{len(todo)} {stem} {dt:.1f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
