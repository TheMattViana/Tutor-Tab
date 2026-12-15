"""Transcribe one recording with the trained pipeline -> a JSON the app's player loads.

    .venv/bin/python scripts/transcribe.py <youtube url | video id | audio file>
        [--out app/transcriptions/<id>.<detector>.json] [--detector basic_pitch|listening_model] [--fingering playing_model]
        [--beats beat_this] [--chords chord_model|triad_rule|none] [--config config/transcribe.json] [--force] [--progress]

Stages and their settings come from config/transcribe.json (see tutortab.transcribe). Audio already on
disk (data/audio/, ../gta-features/data/audio/) is reused; otherwise yt-dlp downloads it once. If YouTube
answers with its bot check the run stops with exit code 3 and says so; nothing else is tried.

--progress prints machine-readable lines for the app server (@stage / @error / @done; see tutortab.jobs).
Exit codes: 0 done, 2 bad input, 3 YouTube bot check, 4 download failed, 1 any other failure.
"""
import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import transcribe as tx  # noqa: E402
from tutortab import ytsource  # noqa: E402

EXIT = {"bad_source": 2, "bot_check": 3, "download": 4}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out")
    ap.add_argument("--config")
    ap.add_argument("--detector")
    ap.add_argument("--listening-run", help="named run from config listening_model_runs (default: listening_model_run)")
    ap.add_argument("--fingering")
    ap.add_argument("--beats")
    ap.add_argument("--chords")
    ap.add_argument("--title")
    ap.add_argument("--force", action="store_true", help="transcribe again even if the output exists")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    cfg = tx.load_config(a.config, detector=a.detector, listening_run=a.listening_run, fingering=a.fingering, beats=a.beats, chords=a.chords)

    def say(kind, *parts):
        if a.progress:
            print("@" + kind, *[str(p).replace("\n", " ") for p in parts], flush=True)

    p = Path(a.source).expanduser()
    vid = p.stem if (p.suffix.lower() in tx.AUDIO_EXT and p.is_file()) else ytsource.parse_youtube(a.source)
    if vid is None:
        say("error", "bad_source", "Not a YouTube link or 11-character video id.")
        print(f"error: {a.source!r} is not a YouTube link, an 11-character id or an audio file", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else tx.out_path(cfg, vid)
    if out.exists() and not a.force:
        say("done", out)
        print(f"{vid}: already transcribed -> {out} (use --force to redo)")
        return 0
    try:
        res = tx.transcribe(a.source, cfg, progress=lambda st, d="": say("stage", st, d), title=a.title)
    except tx.PipelineError as e:
        say("error", e.code, e)
        print(f"error ({e.code}): {e}", file=sys.stderr)
        return EXIT.get(e.code, 1)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        say("error", "pipeline", f"{type(e).__name__}: {e}")
        return 1
    errs = tx.validate(res)
    if errs:
        say("error", "pipeline", "output failed validation: " + "; ".join(errs[:3]))
        print("invalid output: " + "; ".join(errs), file=sys.stderr)
        return 1
    tx.save(res, out)
    n = len(res["notes"])
    k = sum(x["string"] is not None for x in res["notes"])
    print(f"{vid}: {n} notes ({k} with a position), {len(res['beats'])} beats, {len(res['bars'])} bars, "
          f"{len(res['chords'])} chord spans; pipeline {res['pipeline']['version']}; "
          f"timing {res['pipeline']['timing_s']} -> {out}", flush=True)
    say("done", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
