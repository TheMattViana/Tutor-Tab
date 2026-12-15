"""(Re)build the app's sample transcriptions: the transcribe pipeline on every id in app/samples.json.

    caffeinate -i .venv/bin/python scripts/build_samples.py [--force] [--only ID ...] [--detector D]
        [--listening-run r2-s0 --out-dir outputs/cache/detector_compare/r2-s0]

Same pipeline, same settings as the YouTube box (config/transcribe.json); no per-song input. Output goes
to app/transcriptions/<id>.<detector>.json (gitignored: transcriptions of copyrighted recordings are not committed).
Resumable: ids that already have a transcription are skipped unless --force. Per-sample wall time is
written to outputs/cache/runlogs/build_samples.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import transcribe as tx  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--config")
    ap.add_argument("--detector", help="note detector (default: config/transcribe.json); each detector has its own file")
    ap.add_argument("--listening-run", help="named listening-model run from config listening_model_runs (e.g. r2-s0); "
                                            "use with --out-dir so the app's default files are not overwritten")
    ap.add_argument("--out-dir", help="write transcriptions here instead of config out_dir (app/transcriptions)")
    ap.add_argument("--onset-thr", type=float, help="listening model: decode at this onset threshold (comparison builds; "
                                                     "the shipped point is config listening_model_operating_points)")
    ap.add_argument("--frame-thr", type=float, default=0.2)
    ap.add_argument("--lead-thr", type=float, help="with --onset-thr: the arrangement's lead_conf_thr for that point")
    ap.add_argument("--playing-model-dir", help="override config playing_model_dir (e.g. ../gta-model/models/playing_model_r4)")
    a = ap.parse_args(argv)
    thr = None
    if a.onset_thr is not None:
        thr = {"onset_thr": a.onset_thr, "frame_thr": a.frame_thr, **({"lead_conf_thr": a.lead_thr} if a.lead_thr is not None else {})}
    cfg = tx.load_config(a.config, detector=a.detector, listening_run=a.listening_run, out_dir=a.out_dir, listening_thr=thr,
                         playing_model_dir=a.playing_model_dir)
    samples = json.loads((ROOT / "app/samples.json").read_text())["samples"]
    log_path = ROOT / "outputs/cache/runlogs/build_samples.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    failed = 0
    for s in samples:
        vid = s["id"]
        if a.only and vid not in a.only:
            continue
        out = tx.out_path(cfg, vid)
        key = (f"{vid}.{cfg['detector']}" + (f"@{a.listening_run}" if a.listening_run else "") + (f"@{thr}" if thr else "")
               + (f"->{a.out_dir}" if a.out_dir else ""))
        if out.exists() and not a.force:
            print(f"{vid}: exists, skipped", flush=True)
            continue
        t = time.time()
        print(f"{vid}: transcribing", flush=True)
        try:
            res = tx.transcribe(vid, cfg, progress=lambda st, d="": print(f"  {vid} {st} {d}", flush=True))
        except Exception as e:  # noqa: BLE001 - keep going with the other samples
            failed += 1
            print(f"{vid}: FAILED {type(e).__name__}: {e}", flush=True)
            log[key] = {"error": f"{type(e).__name__}: {e}"}
            continue
        errs = tx.validate(res)
        if errs:
            failed += 1
            print(f"{vid}: INVALID {errs}", flush=True)
            continue
        tx.save(res, out)
        wall = round(time.time() - t, 1)
        log[key] = {"wall_s": wall, "timing_s": res["pipeline"]["timing_s"], "notes": len(res["notes"]),
                    "duration": res["duration"], "pipeline": res["pipeline"]["version"]}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(log, indent=1))
        print(f"{vid}: {len(res['notes'])} notes, {len(res['bars'])} bars, {wall} s -> {out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
