"""Score detectors on separated stems vs the mix (Three Kings dev + test by default).

    python scripts/listen_stems.py bp   [--ids ...]                    # Basic Pitch on every stem (cached)
    python scripts/listen_stems.py score --runs r2-s0 [--ids ...]      # detection + end to end, mix vs stems

Stems come from scripts/listen_separate.py (outputs/cache/listening/stems/htdemucs_6s/<stem>/<id>.wav). The listening
model runs with its dev-tuned thresholds. End to end uses the exported playing model; its string CNN listens to the
same audio as the detector (mix or stem). References and scoring are the harness's (same as the main report).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

STEMS = ld.CACHE / "stems" / "htdemucs_6s"
OUT = ld.CACHE / "stems_scores.json"
DEFAULT_IDS = ("BHag2JvVdME", "NVsGibLBLQU", "RYLKmM84WjQ", "fIOY4Or9wT0", "AITckgMMddI", "VrqfnaAwC7Y")


def items(ids):
    """Usable items by id: on-screen / GZ2H lessons, GuitarSet files; 'test' / 'dev' expand to every test / lesson-dev item."""
    want = set(ids)
    gs_test, sc_test = TL.test_items()
    _, tk_dev, gz_dev = TL.dev_items(with_gz=True)
    pool = {d["id"]: d for d in TL.screen_items() + TL.gs_items()}
    out = []
    if "test" in want:
        out += gs_test + sc_test
    if "dev" in want:
        out += tk_dev + gz_dev
    out += [pool[v] for v in ids if v in pool]
    seen, res = set(), []
    for it in out:
        if it["id"] not in seen:
            seen.add(it["id"])
            res.append(it)
    return res


def stem_name(it):
    return Path(it["audio_src"]).stem


def stem_item(it, stem):
    if stem == "mix":
        return it
    return dict(it, audio_src=str(STEMS / stem / f"{stem_name(it)}.wav"))


def cmd_bp(a):
    from transcribe_baseline import run_basic_pitch
    for it in items(a.ids.split(",")):
        v = stem_name(it)
        for stem in a.stems.split(","):
            src = STEMS / stem / f"{v}.wav"
            out = ld.CACHE / "stems" / "bp" / stem / f"{v}.csv"
            if src.exists() and not out.exists():
                run_basic_pitch(src, out)
                print(v, stem, "done", flush=True)


_MODELS = {}


F1_SELECT = ld.CACHE / "select_f1.json"


def op_threshold(run):
    """'run@0.9' -> (run, 0.9); 'run@f1' -> (run, its round-6 F1-rule threshold); 'run' -> (run, None)."""
    if "@" not in run:
        return run, None
    base, t = run.split("@", 1)
    if t == "f1":
        return base, float(json.loads(F1_SELECT.read_text())["runs"][base]["onset_thr_f1rule"])
    return base, float(t)


def _probs_any(run, it, stem, dev):
    """Model onset/frame probabilities of one item, cached (any earlier split directory, else mix_all)."""
    for sp in ("mix_dev", "mix_test", "mix_all", "dev"):
        f = TL.probs_path(run, sp if stem == "mix" else f"{stem}_{sp}", it["id"])
        if f.exists() and (stem == "mix" or not sp == "dev"):
            z = np.load(f)
            return z["on"].astype(np.float32), z["fr"].astype(np.float32), z["ws"].tolist()
    from tutortab.listen_model import load
    si = stem_item(it, stem)
    x = ld.cached_audio("stem_" + stem + "_" + it["id"], Path(si["audio_src"])) if stem != "mix" else TL.audio_of(it)
    if run not in _MODELS:
        _MODELS[run] = load(TL.CK / run / "best.pt", dev)[0]
    orig = TL.audio_of
    TL.audio_of = lambda _it: x        # predict_item reads audio through TL.audio_of
    try:
        on, fr, ws = TL.predict_item(_MODELS[run], si, dev)
    finally:
        TL.audio_of = orig
    f = TL.probs_path(run, "mix_all" if stem == "mix" else f"{stem}_all", it["id"])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, on=on.astype(np.float16), fr=fr.astype(np.float16), ws=np.array(ws))
    return on.astype(np.float32), fr.astype(np.float32), ws


def model_notes(run, it, stem, dev):
    from tutortab.listen_model import decode, load, write_notes_csv
    if "@" in run:                      # round 6: an explicit operating point, decoded from cached probabilities
        base, t = op_threshold(run)
        thr = json.loads((TL.CK / base / "thresholds.json").read_text())
        f = ld.CACHE / "stems" / ld.tagged("notes") / f"{base}@{t:g}" / stem / f"{it['id']}.csv"
        if not f.exists():
            on, fr, ws = _probs_any(base, it, stem, dev)
            f.parent.mkdir(parents=True, exist_ok=True)
            write_notes_csv(TL.notes_in_windows(decode(on, fr, t, thr["frame_thr"]), ws), f)
        return notes_from_basic_pitch_csv(f)
    if not (TL.CK / run / "thresholds.json").exists() or run.startswith("gs"):
        # round-1 runs: their own round-1 / listen_r1_notes.py CSVs (frozen round-1 code, mix only)
        f = ld.CACHE / "notes" / run / f"{it['id']}.csv"
        if stem != "mix" or not f.exists():
            return None
        return notes_from_basic_pitch_csv(f)
    thr = json.loads((TL.CK / run / "thresholds.json").read_text())
    f = ld.CACHE / "stems" / ld.tagged("notes") / run / stem / f"{it['id']}.csv"
    if thr.get("fusion"):                    # late fusion: notes written by scripts/listen_fusion.py
        return notes_from_basic_pitch_csv(f) if f.exists() else None
    if not f.exists():
        si = stem_item(it, stem)
        key = "stem_" + stem + "_" + it["id"]
        x = ld.cached_audio(key, Path(si["audio_src"])) if stem != "mix" else TL.audio_of(it)
        if run not in _MODELS:
            _MODELS[run] = load(TL.CK / run / "best.pt", dev)[0]
        model = _MODELS[run]
        orig = TL.audio_of
        TL.audio_of = lambda _it: x        # predict_item reads audio through TL.audio_of
        try:
            on, fr, ws = TL.predict_item(model, si, dev)
        finally:
            TL.audio_of = orig
        write_notes_csv(TL.notes_in_windows(decode(on.astype(np.float32), fr.astype(np.float32), thr["onset_thr"],
                                                   thr["frame_thr"]), ws), f)
    return notes_from_basic_pitch_csv(f)


def ref_tab_clean(it, standard_pitch=False):
    """Cleaned reference of an on-screen item (scripts/listen_clean.py; settings fixed on GuitarSet before any test
    video was scored): kept labels only, at their aligned times. GuitarSet references are exact and stay as they are."""
    if it["kind"] == "guitarset":
        return TL.ref_tab(it, standard_pitch)
    from tutortab import tab_eval as te
    cl = json.loads((TL.CLEAN_DIR / f"{it['id']}.json").read_text())["notes"]
    assert len(cl) == len(it["notes"]), it["id"]
    notes = [{"t": c["t"], "pitch": (n["tab_pitch"] if standard_pitch else n["pitch"]), "string": n.get("string"),
              "fret": n.get("fret"), "dur": None} for n, c in zip(it["notes"], cl) if c["keep"]]
    return te.make_tab(notes, video_id=it["id"], source=it["kind"], full_spans=it["spans"], sparse=False)


def cmd_score(a):
    import listen_e2e as E
    import report_listen as RL
    its = items(a.ids.split(","))
    roles = TL.screen_roles(TL.screen_items())
    dev = TL.device()
    res = {}
    dets = ["basic_pitch"] + [r for r in a.runs.split(",") if r]
    refs = {"raw": TL.ref_tab, "clean": ref_tab_clean}
    for stem, ref in [(st, rf) for st in ["mix"] + [x for x in a.stems.split(",") if x] for rf in a.refs.split(",")]:
        pool = E.Pool(cnn_tag=stem)
        ref_fn = refs[ref]
        for det0 in dets:
            det = det0 if ref == "raw" else f"{det0}@clean"
            per_d, per_e = [], []
            for it in its:
                if stem != "mix" and not (STEMS / stem / f"{stem_name(it)}.wav").exists():
                    continue
                if det == "basic_pitch":
                    if stem == "mix":
                        notes = RL.bp_notes(it)
                    else:
                        f = ld.CACHE / "stems" / "bp" / stem / f"{stem_name(it)}.csv"
                        if not f.exists():
                            continue
                        notes = notes_from_basic_pitch_csv(f)
                else:
                    notes = model_notes(det0, it, stem, dev)
                    if notes is None:
                        continue
                if it["kind"] == "screen":
                    notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
                d = TL.detect_scores([it], {it["id"]: notes}, ref_fn=ref_fn)[0]
                d["role"] = "test" if it["kind"] == "guitarset" else roles.get(it["id"])
                per_d.append(d)
                e = E.e2e_file(pool, stem_item(it, stem), notes, ref_fn)
                e["role"] = d["role"]
                per_e.append(e)
            rj = json.loads((ROOT / "results/listening-model.json").read_text())
            r1 = set(rj.get("round_1", rj)["ids"]["screen"]["test"])
            groups = {}
            for p, q in zip(per_d, per_e):
                for g in (f"{p['role']}/{p['mode']}",) + ((f"{p['role']}/{p['mode']}_round1_videos",) if p["file"] in r1 else ()):
                    groups.setdefault(g, ([], []))
                    groups[g][0].append(p)
                    groups[g][1].append(q)
            for gname, (pd, pe) in groups.items():
                role, ch = gname.split("/", 1)
                res.setdefault(role, {}).setdefault(ch, {}).setdefault(stem, {})[det] = {
                    "files": [p["file"] for p in pd],
                    "recall_50": RL.bootstrap(pd, "recall_50ms"), "precision_50": RL.bootstrap(pd, "precision_50ms"),
                    "f1_50": RL.f1_boot(pd, "50ms"), "e2e_recall": RL.bootstrap(pe, "e2e_recall"),
                    "e2e_precision": RL.bootstrap(pe, "e2e_precision"),
                    "per_file": {p["file"]: {"recall_50": p["recall_50ms"]["p"], "precision_50": (p["precision_50ms"] or {}).get("p"),
                                             "e2e_recall": q["e2e_recall"]["p"]} for p, q in zip(pd, pe)}}
                r = res[role][ch][stem][det]
                print(role, ch, stem, det, "R", r["recall_50"]["p"], "P", r["precision_50"]["p"], "F1", r["f1_50"]["f1"],
                      "e2e R", r["e2e_recall"]["p"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("bp", "score"))
    ap.add_argument("--ids", default=",".join(DEFAULT_IDS))
    ap.add_argument("--runs", default="")
    ap.add_argument("--stems", default="guitar,other")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--refs", default="raw", help="raw and/or clean (comma separated)")
    a = ap.parse_args()
    {"bp": cmd_bp, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
