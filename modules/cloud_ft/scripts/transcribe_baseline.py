"""Today's transcription chain as one command: audio -> notes (Basic Pitch) -> positions -> tab.

    python scripts/transcribe_baseline.py <video_id | audio file> [--predictors lowest_fret,nearest_previous,string_cnn]
        [--capo 0] [--tuning standard] [--out-dir outputs/cache/tabs] [--model ../gta-features/models/string_cnn.pt]

Notes: for a manifest video, `data/notes/<id>.csv` (already computed with the Basic Pitch CLI defaults).
For any other file, Basic Pitch is run in-process (python package `basic_pitch`, present in the main
repo's .venv) with the same defaults, and the CSV is cached in outputs/cache/notes/.
Positions: every predictor in tutortab.tab_predict (`predict(notes, audio_path) -> tab`); add a new
model there and name it here. Also available: hmm_hand_set, hmm_learned, playing_model (models/playing_model/).
Notes from the trained listening model instead: --detector listen [--listen-model models/listening/<run>]
(scripts/train_listen.py; CSV cached in outputs/cache/listening/notes_cli/).
Writes <out-dir>/<predictor>/<id>.tab.json (tab format: see tutortab.tab_eval).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import tab_io  # noqa: E402
from tutortab.tab_predict import get_predictor  # noqa: E402

GH = ROOT.parent
AUDIO_DIR = GH / "gta-features/data/audio"
MODEL = GH / "gta-features/models/string_cnn.pt"
AUDIO_EXT = (".m4a", ".webm", ".wav", ".mp3", ".flac", ".ogg", ".opus")


def run_basic_pitch(audio: Path, out_csv: Path) -> Path:
    try:
        from basic_pitch.inference import predict
    except ImportError as e:
        sys.exit(f"Basic Pitch is not importable in this interpreter ({e}). Use "
                 f"{GH / 'Guitar-Transcript-App/.venv/bin/python'} (has basic_pitch + coremltools), or "
                 "`pip install basic-pitch` in a venv.")
    _, _, events = predict(str(audio))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_time_s", "end_time_s", "pitch_midi", "velocity", "pitch_bend"])
        for s, e, p, amp, _ in sorted(events, key=lambda x: (x[0], x[2])):
            w.writerow([s, e, int(p), int(round(127 * amp))])
    return out_csv


def resolve(target: str, audio_dir: Path, notes_dir: Path, cache: Path) -> tuple[str, Path | None, Path]:
    p = Path(target)
    if p.suffix.lower() in AUDIO_EXT and p.exists():
        vid = p.stem
        man_notes = notes_dir / f"{vid}.csv"
        if man_notes.exists():
            return vid, p, man_notes
        csv_path = cache / "notes" / f"{vid}.csv"
        return vid, p, csv_path if csv_path.exists() else run_basic_pitch(p, csv_path)
    vid = target
    audio = next((f for f in sorted(audio_dir.glob(f"{vid}.*")) if f.suffix.lower() in AUDIO_EXT), None)
    notes = notes_dir / f"{vid}.csv"
    if not notes.exists():
        if audio is None:
            sys.exit(f"{vid}: no notes in {notes_dir} and no audio in {audio_dir}")
        csv_path = cache / "notes" / f"{vid}.csv"
        notes = csv_path if csv_path.exists() else run_basic_pitch(audio, csv_path)
    return vid, audio, notes


def listen_notes(target, audio_dir, listen_model, device) -> tuple[str, Path, Path]:
    """Notes from the trained listening model (tutortab.listen_model.detect_file), cached as a Basic-Pitch-format CSV."""
    from tutortab.listen_model import detect_file, write_notes_csv
    p = Path(target)
    if p.suffix.lower() in AUDIO_EXT and p.exists():
        vid, audio = p.stem, p
    else:
        vid = target
        audio = next((f for f in sorted(Path(audio_dir).glob(f"{vid}.*")) if f.suffix.lower() in AUDIO_EXT), None)
        if audio is None:
            sys.exit(f"{vid}: no audio in {audio_dir}")
    out = ROOT / "outputs/cache/listening/notes_cli" / Path(listen_model).name / f"{vid}.csv"
    if not out.exists():
        write_notes_csv(detect_file(audio, listen_model, device), out)
    return vid, audio, out


def transcribe(target, predictors, *, audio_dir=AUDIO_DIR, notes_dir=ROOT / "data/notes", out_dir=ROOT / "outputs/cache/tabs",
               model=MODEL, capo=0, tuning="standard", device="cpu", write=True, detector="basic_pitch",
               listen_model=None) -> dict:
    if detector == "listen":
        vid, audio, notes_csv = listen_notes(str(target), audio_dir, listen_model, device)
    else:
        vid, audio, notes_csv = resolve(str(target), Path(audio_dir), Path(notes_dir), ROOT / "outputs/cache")
    notes = tab_io.notes_from_basic_pitch_csv(notes_csv)
    tabs = {}
    for name in predictors:
        pred = get_predictor(name, model, device)
        if name in ("string_cnn", "playing_model") and audio is None:
            print(f"{vid}: no audio, {name} skipped")
            continue
        tab = pred.predict(notes, audio, capo=capo, tuning=tuning, video_id=vid, source_notes=detector)
        tab["meta"]["notes_csv"] = str(notes_csv)
        tabs[name] = tab
        if write:
            tab_io.save_tab(tab, Path(out_dir) / name / f"{vid}.tab.json")
    return tabs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="manifest video id or path to an audio file")
    ap.add_argument("--predictors", default="lowest_fret,nearest_previous,string_cnn")
    ap.add_argument("--audio-dir", default=str(AUDIO_DIR))
    ap.add_argument("--notes-dir", default=str(ROOT / "data/notes"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/cache/tabs"))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--capo", type=int, default=0)
    ap.add_argument("--tuning", default="standard")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--detector", default="basic_pitch", choices=["basic_pitch", "listen"],
                    help="note detector: Basic Pitch, or the trained listening model (--listen-model)")
    ap.add_argument("--listen-model", default=str(ROOT / "models/listening/gs_aug_screen-s0"))
    a = ap.parse_args()
    tabs = transcribe(a.target, a.predictors.split(","), audio_dir=a.audio_dir, notes_dir=a.notes_dir, out_dir=a.out_dir,
                      model=a.model, capo=a.capo, tuning=a.tuning, device=a.device,
                      detector=a.detector, listen_model=a.listen_model)
    for name, t in tabs.items():
        n = len(t["notes"])
        k = sum(x["string"] is not None for x in t["notes"])
        print(f"{t['video_id']} {name}: {n} notes, {k} with a position -> {Path(a.out_dir) / name / (t['video_id'] + '.tab.json')}")


if __name__ == "__main__":
    main()
