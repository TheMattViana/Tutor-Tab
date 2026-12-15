"""Baseline numbers for the tab harness -> results/tab-eval-baseline.json.

    python scripts/run_tab_baseline.py [--parts lessons,rq3,guitarset] [--workers 4] [--limit N]

Parts:
  lessons    today's chain (Basic Pitch notes -> lowest_fret / nearest_previous / string_cnn) on every lesson with
             video labels (gta-video/data/video_labels, kept rows); position accuracy + playability.
  rq3        the same chain on the 8 lessons of the 266 held-out RQ3 notes (lesson capo/tuning hypothesis).
  guitarset  GuitarSet (gta-features/data/guitarset): Basic Pitch note detection vs exact annotations, the full chain
             end to end, the position step alone on the true notes, and playability of human vs predicted tabs.
Per-file results go to outputs/cache/tab_eval/ (gitignored); pooled numbers to the results file.
Resumable: per-file results are cached and reused.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import tab_eval as te  # noqa: E402
from tutortab import tab_io  # noqa: E402

GH = ROOT.parent
VIDEO_LABELS = GH / "gta-video/data/video_labels"
AUDIO_DIR = GH / "gta-features/data/audio"
MODEL = GH / "gta-features/models/string_cnn.pt"
GS = GH / "gta-features/data/guitarset"
CACHE = ROOT / "outputs/cache/tab_eval"
PREDICTORS = ["lowest_fret", "nearest_previous", "string_cnn"]


def chance(ref_tab, capo=0, tuning="standard"):
    ns = [n for n in ref_tab["notes"] if n.get("string") is not None]
    opts = [len(te.positions_for(n["pitch"], tuning, capo, 22)) for n in ns]
    return round(sum(1 / o for o in opts if o) / len(ns), 4) if ns else None


def compact(res: dict) -> dict:
    """The parts of an evaluate() result worth keeping per file."""
    nd = res["note_detection"]["by_tol"]
    return {"offset_s": res["offset"]["offset_s"], "n_ref": res["reference"]["n_notes"], "n_pred": res["prediction"]["n_notes"],
            "recall_50": nd["50ms"]["recall"], "precision_50": nd["50ms"]["precision"],
            "recall_100": nd["100ms"]["recall"], "precision_100": nd["100ms"]["precision"],
            "octave_50": nd["50ms"]["octave_errors"]["count"],
            "position": {k: res["position"][k] for k in ("exact", "same_string", "fret_within_2")},
            "e2e_recall": res["end_to_end"]["recall"], "e2e_precision": res["end_to_end"]["precision"],
            "chords": res["chords"], "playability_pred": res["playability"]["prediction"],
            "playability_ref": res["playability"]["reference"]}


def pool_compact(rows: list[dict]) -> dict:
    def acc(get):
        k = n = 0
        for r in rows:
            x = get(r)
            if x:
                k += x["k"]; n += x["n"]
        return te.prop(k, n) if n else None
    out = {"files": len(rows),
           "recall_50ms": acc(lambda r: r["recall_50"]), "precision_50ms": acc(lambda r: r["precision_50"]),
           "recall_100ms": acc(lambda r: r["recall_100"]), "precision_100ms": acc(lambda r: r["precision_100"]),
           "octave_errors_50ms": sum(r["octave_50"] for r in rows),
           "position_exact": acc(lambda r: r["position"]["exact"]),
           "position_same_string": acc(lambda r: r["position"]["same_string"]),
           "position_fret_within_2": acc(lambda r: r["position"]["fret_within_2"]),
           "e2e_recall": acc(lambda r: r["e2e_recall"]), "e2e_precision": acc(lambda r: r["e2e_precision"])}
    for side in ("pred", "ref"):
        pl = [r[f"playability_{side}"] for r in rows if r[f"playability_{side}"].get("n_notes")]
        if not pl:
            continue
        sh = [p["position_shifts"] for p in pl]
        t = sum(s["playing_time_s"] for s in sh)
        n = sum(p["n_notes"] for p in pl)
        out[f"playability_{side}"] = {
            "notes": n,
            "max_fret_span": max(p["fret_span"]["max"] for p in pl),
            "median_of_file_p95_span": sorted(p["fret_span"]["p95"] for p in pl)[len(pl) // 2],
            "span_gt4": acc(lambda r, s=side: r[f"playability_{s}"].get("fret_span", {}).get("share_gt4")),
            "shifts_per_second": round(sum(s["count"] for s in sh) / t, 4) if t else None,
            "shifts_per_100_notes": round(100 * sum(s["count"] for s in sh) / n, 2) if n else None,
            "hard_jump_notes": acc(lambda r, s=side: r[f"playability_{s}"].get("hard_jump_notes")),
            "impossible_same_string": acc(lambda r, s=side: r[f"playability_{s}"].get("impossible_same_string")),
        }
    chords = [r["chords"] for r in rows if r.get("chords") and r["chords"].get("seconds")]
    if chords:
        tot = sum(c["seconds"] for c in chords)
        out["chords"] = {"seconds": round(tot, 1), "root": round(sum(c["root"] * c["seconds"] for c in chords) / tot, 4),
                         "root_quality": round(sum(c["root_quality"] * c["seconds"] for c in chords) / tot, 4)}
    return out


# ------------------------------------------------------------------ worker: one lesson
def _init_worker():
    try:
        import torch
        torch.set_num_threads(2)
    except ImportError:
        pass


def lesson_job(job):
    kind, vid, ref_path, capo, tuning = job
    out_f = CACHE / kind / f"{vid}.json"
    if out_f.exists():
        return json.loads(out_f.read_text())
    from transcribe_baseline import transcribe
    if kind == "lessons":
        ref = tab_io.from_video_labels(ref_path)
    else:
        ref = tab_io.from_rq3_notes(ref_path, vid)
    tabs = transcribe(vid, PREDICTORS, model=MODEL, capo=capo, tuning=tuning, write=False)
    res = {"video_id": vid, "capo": capo, "tuning": tuning, "n_ref": len(ref["notes"]), "chance": chance(ref, capo, tuning),
           "ref_duplicates_dropped": ref["meta"].get("duplicates_dropped", 0), "by_predictor": {}}
    # notes the CNN trained on: silver labels of this lesson (same pitch within 0.3 s)
    sil = [json.loads(l) for l in (ROOT / "data/silver/fewshot.jsonl").read_text().splitlines() if l.strip()]
    sil = [s for s in sil if s["video_id"] == vid]
    unseen = [n for n in ref["notes"] if not any(s["midi"] == n["pitch"] and abs(s["time"] - n["t"]) <= 0.3 for s in sil)]
    ref_unseen = dict(ref, notes=unseen)
    res["n_ref_not_in_silver"] = len(unseen)
    for name, tab in tabs.items():
        r = te.evaluate(ref, tab, offset=0.0)
        c = compact(r)
        c["position_not_in_silver"] = te.evaluate(ref_unseen, tab, offset=0.0)["position"]["exact"] if unseen else None
        res["by_predictor"][name] = c
    if kind == "rq3":   # check the plumbing: the CNN here vs the CNN predictions stored with the 266 notes
        rows = [json.loads(l) for l in open(ref_path) if json.loads(l)["video_id"] == vid]
        cnn = tabs.get("string_cnn")
        if cnn:
            pairs = te.match_notes([{"t": r["time"], "pitch": r["midi"]} for r in rows], cnn["notes"], 0.002)
            agree = sum(cnn["notes"][j]["string"] == rows[i]["cnn_pred"] for i, j in pairs)
            res["cnn_matches_stored_predictions"] = {"agree": agree, "matched": len(pairs), "rows": len(rows)}
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(res))
    return res


def run_lessons(kind: str, workers: int, limit: int | None) -> dict:
    jobs = []
    if kind == "lessons":
        files = sorted(f for f in VIDEO_LABELS.glob("*.jsonl") if f.name != "_summary.jsonl" and not f.name.startswith("."))
        for f in files:
            rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            if not any(r.get("keep") and r.get("string") is not None for r in rows):
                continue
            jobs.append((kind, rows[0]["video_id"], str(f), 0, "standard"))
    else:
        rows = [json.loads(l) for l in open(ROOT / "results/rq3-test-notes.jsonl")]
        hyp = defaultdict(Counter)
        for r in rows:
            hyp[r["video_id"]][(r["capo"], r["tuning"])] += 1
        for vid, c in sorted(hyp.items()):
            (capo, tuning), _ = c.most_common(1)[0]
            jobs.append((kind, vid, str(ROOT / "results/rq3-test-notes.jsonl"), capo, tuning))
    if limit:
        jobs = jobs[:limit]
    print(f"{kind}: {len(jobs)} lessons", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        per = []
        for i, r in enumerate(pool.imap_unordered(lesson_job, jobs), 1):
            per.append(r)
            print(f"  {i}/{len(jobs)} {r['video_id']}", flush=True)
    per.sort(key=lambda r: r["video_id"])
    out = {"lessons": len(per), "ref_notes": sum(r["n_ref"] for r in per),
           "ref_duplicates_dropped": sum(r.get("ref_duplicates_dropped", 0) for r in per),
           "ref_notes_not_in_silver": sum(r["n_ref_not_in_silver"] for r in per),
           "chance_mean_over_notes": round(sum(r["chance"] * r["n_ref"] for r in per if r["chance"]) / max(1, sum(r["n_ref"] for r in per)), 4),
           "by_predictor": {}}
    for name in PREDICTORS:
        rows_ = [r["by_predictor"][name] for r in per if name in r["by_predictor"]]
        pc = pool_compact(rows_)
        k = sum(r["position_not_in_silver"]["k"] for r in rows_ if r.get("position_not_in_silver"))
        n = sum(r["position_not_in_silver"]["n"] for r in rows_ if r.get("position_not_in_silver"))
        pc["position_exact_not_in_silver"] = te.prop(k, n)
        pc["per_lesson_position_exact"] = {r["video_id"]: r["by_predictor"][name]["position"]["exact"]["p"] for r in per
                                           if name in r["by_predictor"]}
        out["by_predictor"][name] = pc
    if kind == "rq3":
        out["cnn_matches_stored_predictions"] = {k: sum(r.get("cnn_matches_stored_predictions", {}).get(k, 0) for r in per)
                                                 for k in ("agree", "matched", "rows")}
    out["capo_tuning"] = {r["video_id"]: [r["capo"], r["tuning"]] for r in per}
    return out


# ------------------------------------------------------------------ GuitarSet
def gs_notes(wav: Path) -> list[dict]:
    f = CACHE / "guitarset_notes" / f"{wav.stem}.csv"
    if not f.exists():
        from transcribe_baseline import run_basic_pitch
        run_basic_pitch(wav, f)
    return tab_io.notes_from_basic_pitch_csv(f)


def gs_job(jams: str):
    jams = Path(jams)
    out_f = CACHE / "guitarset" / f"{jams.stem}.json"
    if out_f.exists():
        return json.loads(out_f.read_text())
    from tutortab.tab_predict import get_predictor
    wav = GS / "audio_mono-mic" / f"{jams.stem}_mic.wav"
    ref = tab_io.from_guitarset_jams(jams)
    bp = gs_notes(wav)
    res = {"file": jams.stem, "style": jams.stem.split("_")[1].split("-")[0], "mode": jams.stem.rsplit("_", 1)[1],
           "player": jams.stem[:2], "n_ref": len(ref["notes"]), "negative_frets": ref["meta"]["negative_frets"],
           "chain": {}, "oracle_notes": {}}
    oracle_in = [{"t": n["t"], "pitch": n["pitch"], "dur": n["dur"]} for n in ref["notes"]]
    for name in PREDICTORS:
        p = get_predictor(name, MODEL, "cpu")
        tab = p.predict(bp, wav, video_id=jams.stem, source_notes="basic_pitch")
        res["chain"][name] = compact(te.evaluate(ref, tab, offset="auto"))
        tab_o = p.predict(oracle_in, wav, video_id=jams.stem, source_notes="reference_notes")
        r_o = te.evaluate(ref, tab_o, offset=0.0)
        res["oracle_notes"][name] = {"position": r_o["position"], "playability_pred": r_o["playability"]["prediction"],
                                     "playability_ref": r_o["playability"]["reference"]}
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(res))
    return res


def run_guitarset(workers: int, limit: int | None) -> dict:
    files = sorted((GS / "annotation").glob("*.jams"))
    if not files:
        return {"status": "GuitarSet not found in " + str(GS)}
    if limit:
        files = files[:limit]
    # Basic Pitch first, in this process (CoreML), cached
    for i, f in enumerate(files, 1):
        gs_notes(GS / "audio_mono-mic" / f"{f.stem}_mic.wav")
        if i % 30 == 0:
            print(f"  basic pitch {i}/{len(files)}", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        per = []
        for i, r in enumerate(pool.imap_unordered(gs_job, [str(f) for f in files]), 1):
            per.append(r)
            if i % 30 == 0:
                print(f"  guitarset {i}/{len(files)}", flush=True)
    per.sort(key=lambda r: r["file"])
    out = {"files": len(per), "ref_notes": sum(r["n_ref"] for r in per),
           "ref_negative_fret_notes": sum(r["negative_frets"] for r in per), "chain": {}, "oracle_notes": {}, "by_mode": {}}
    for name in PREDICTORS:
        out["chain"][name] = pool_compact([r["chain"][name] for r in per])
        rows = [r["oracle_notes"][name] for r in per]
        k = lambda key: te.prop(sum(x["position"][key]["k"] for x in rows), sum(x["position"][key]["n"] for x in rows))  # noqa: E731
        out["oracle_notes"][name] = {"position_exact": k("exact"), "position_same_string": k("same_string"),
                                     "position_fret_within_2": k("fret_within_2"),
                                     "playability_pred": pool_compact([{"recall_50": None, "precision_50": None, "recall_100": None,
                                                                        "precision_100": None, "octave_50": 0,
                                                                        "position": x["position"], "e2e_recall": None,
                                                                        "e2e_precision": None, "chords": None,
                                                                        "playability_pred": x["playability_pred"],
                                                                        "playability_ref": x["playability_ref"]} for x in rows])}
        for mode in ("comp", "solo"):
            sub = [r for r in per if r["mode"] == mode]
            out["by_mode"].setdefault(mode, {})[name] = {
                "e2e_recall": pool_compact([r["chain"][name] for r in sub])["e2e_recall"],
                "oracle_position_exact": te.prop(sum(r["oracle_notes"][name]["position"]["exact"]["k"] for r in sub),
                                                 sum(r["oracle_notes"][name]["position"]["exact"]["n"] for r in sub))}
    offs = sorted(r["chain"]["lowest_fret"]["offset_s"] for r in per)
    out["offset_s"] = {"median": offs[len(offs) // 2], "min": offs[0], "max": offs[-1],
                       "nonzero_files": sum(abs(o) > 1e-9 for o in offs)}
    # human reference playability, once (identical across predictors)
    out["playability_reference_human"] = out["chain"]["lowest_fret"].get("playability_ref")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="lessons,rq3,guitarset")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(ROOT / "results/tab-eval-baseline.json"))
    a = ap.parse_args()
    out_f = Path(a.out)
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for part in a.parts.split(","):
        if part in ("lessons", "rq3"):
            res[part] = run_lessons(part, a.workers, a.limit)
        elif part == "guitarset":
            res[part] = run_guitarset(a.workers, a.limit)
        res["about"] = ABOUT
        res = {"about": res.pop("about"), **res}
        out_f.write_text(json.dumps(res, indent=1))
        print(f"{part} done", flush=True)


ABOUT = {
    "created_by": "scripts/run_tab_baseline.py (tutortab.tab_eval)",
    "chain": "Basic Pitch notes (CLI defaults; data/notes/<id>.csv) -> position step: lowest_fret | nearest_previous | "
             "string_cnn (gta-features/models/string_cnn.pt, the 57.5% model trained on silver)",
    "definitions": {
        "note recall/precision": "one-to-one same-pitch matching within +-50 ms (also 100 ms) after a per-file constant "
                                 "offset (estimated, or fixed 0 where reference onsets are Basic Pitch onsets); precision only "
                                 "inside fully labeled reference spans",
        "position_exact / same_string / fret_within_2": "among pitch-matched notes with a position on both sides",
        "e2e_recall (headline)": "reference notes matched one-to-one by a predicted note with same pitch, string and fret within "
                                 "+-50 ms; e2e_precision the same over predicted notes inside fully labeled spans",
        "playability": "fret span of notes struck within 150 ms (plus notes still sounding); hand position = lowest fretted "
                       "fret of a 50 ms event, shift = change > 2 frets, shifts per second of playing time (gaps capped at "
                       "2 s); hard jumps = notes > 4 frets from the previous event within 150 ms; impossible = a second note "
                       "on the same string within 50 ms",
        "ci95": "Wilson interval on pooled counts (notes are not independent within a lesson, so intervals are optimistic)",
    },
    "caveats": [
        "lessons/rq3 references take their onsets and pitches from Basic Pitch itself, so note detection there is circular "
        "(recall is 100% by construction) and only the position step is measured; precision is not computed (sparse).",
        "lessons part: all video-labeled lessons are silver lessons the string CNN was trained on (it saw their spoken "
        "notes); position_exact_not_in_silver excludes reference notes within 0.3 s of a silver label of the same pitch, "
        "but the lesson audio was still seen. Video labels are the local CV labeler's kept rows (about 98% right on "
        "held-out lessons), not human labels.",
        "rq3: the 266 notes contain 11 duplicates (two spoken mentions grounded to the same onset), so 255 distinct notes.",
        "Playability of sparse references (video labels, rq3) is not 'human' playing statistics: their notes are far apart. "
        "Human statistics come from GuitarSet.",
    ],
}


if __name__ == "__main__":
    main()
