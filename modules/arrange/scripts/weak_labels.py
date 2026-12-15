"""Weak chord labels for full-band originals from their lessons (tutortab.weak_align).

    PYTHONPATH=src .venv/bin/python scripts/weak_labels.py tune     # aligner settings on dev only (GuitarSet player 04)
    PYTHONPATH=src .venv/bin/python scripts/weak_labels.py run      # every lesson/original pair that exists now

tune: GuitarSet dev comp takes have a known chord sequence; cut it into 4-chord phrases, shuffle their order (as a
lesson teaches sections out of order), transpose by a random key, align back to the audio and score the kept beats
against the annotation (accuracy, coverage). The setting maximizes correct - 3 x wrong labelled seconds.
run: pairs from ../gta-data/data/registry/song_pairs.csv when it exists, else data/manifest.csv (same song_id,
kind original vs tutorial); a pair is usable when the lesson has chord labels (outputs/cache/chords/labels).
Writes outputs/cache/chords/weak/orig_<id>.json (spans; gitignored) and results/weak-labels.json (counts only).
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_eval as ce  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import weak_align as wa  # noqa: E402

GH = ROOT.parent
WEAK = cd.CACHE / "weak"
BEATS = ROOT / "outputs/cache/beats_eval"
PARAMS = ROOT / "models/chords/weak_align.json"
BEATS_PY = [ROOT / ".venv-beats/bin/python", GH / "gta-app/.venv-beats/bin/python"]


def beats_for(key: str, audio: Path):
    f = BEATS / f"{key}.npz"
    if not f.exists():
        py = next((p for p in BEATS_PY if p.exists()), None)
        jobs = WEAK / f"beats_{key}.json"
        jobs.parent.mkdir(parents=True, exist_ok=True)
        jobs.write_text(json.dumps([[str(audio), str(f)]]))
        subprocess.run([str(py), str(ROOT / "scripts/beats_batch.py"), str(jobs)], check=True, capture_output=True)
    z = np.load(f)
    return [float(x) for x in z["net_beats"]]


def gs_phrases(spans, rng, k=4):
    seq = []
    for s in spans:
        ch = tuple(s["chord"])
        if ch[0] is None:
            continue
        if not seq or seq[-1] != ch:
            seq.append(ch)
    chunks = [seq[i:i + k] for i in range(0, len(seq), k)]
    chunks = [c for c in chunks if len(set(c)) >= 2]
    rng.shuffle(chunks)
    return [{"chords": c, "t": 0.0, "mode": "lesson"} for c in chunks]


def tune():
    grid = {"beta": (10.0, 20.0, 40.0), "log_kappa": (0.0, 1.0, 2.0), "stay": (0.8, 0.9), "conf": (0.9, 0.95)}
    items = []
    for f in sorted((cd.CACHE / "labels").glob("gs_04_*_comp.json")):
        lab = json.loads(f.read_text())
        key = f.stem
        if not (BEATS / f"{key}.npz").exists():
            continue
        items.append((key, lab, cd.features(key), beats_for(key, None)))
    rows = []
    for vals in itertools.product(*grid.values()):
        prm = dict(zip(grid, vals))
        rng = np.random.default_rng(0)
        good = bad = lab_s = tot = 0.0
        for key, lab, C, beats in items:
            k = int(rng.integers(12))
            phs = [{**ph, "chords": [cv.transpose(c, k) for c in ph["chords"]]} for ph in gs_phrases(lab["spans"], rng)]
            if not phs:
                continue
            dur = len(C) / cd.FPS
            r = wa.weak_labels(C, beats, dur, None, prm, seed=0, phs=phs)
            ref = [(s["t"], s["t_end"], tuple(s["chord"])) for s in lab["spans"] if s["chord"][0] is not None]
            tot += sum(b - a for a, b, _ in ref)
            if r["spans"]:
                hit = _labelled_hit(ref, r["spans"])
                good += hit[0]
                bad += hit[1] - hit[0]
                lab_s += hit[1]
        rows.append({**prm, "labelled_s": round(lab_s, 1), "acc": round(good / max(lab_s, 1e-9), 4),
                     "coverage": round(lab_s / max(tot, 1e-9), 4), "objective": round(good - 3 * bad, 1)})
        print(rows[-1], flush=True)
    best = max(rows, key=lambda r: r["objective"])
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps({"params": {k: best[k] for k in grid}, "dev": best, "trials": rows,
                                  "rule": "max correct - 3 x wrong labelled seconds on GuitarSet player 04 comp"}, indent=1))
    print("best", best)


def _labelled_hit(ref, est):
    """Seconds of est spans that overlap a reference span, and how many of those have the same root and the same
    maj/min class (mir_eval majmin reduction)."""
    hit = tot = 0.0
    for a, b, c in est:
        for ra, rb, rc in ref:
            o = min(b, rb) - max(a, ra)
            if o > 0:
                tot += o
                if c[0] == rc[0] and cv.majmin_class(c[1]) == cv.majmin_class(rc[1]):
                    hit += o
    return hit, tot


VERIFY_TOP1 = 0.5
VERIFY_MARGIN = 0.02
TRAIN_CONF = {"manifest", "high", "medium"}   # all pass the alignment check first; medium allowed by the data
# builder after its by-eye check (29/30 titles right), only when verified


def pairs():
    sp = GH / "gta-data/data/registry/song_pairs.csv"
    if sp.exists():
        rows = list(csv.DictReader(open(sp)))
        for r in rows:
            PAIR_SOURCE[(r["lesson_id"], r["original_id"])] = r.get("source") or "labelled_lesson"
        return [(r["lesson_id"], r["original_id"], r.get("side") or r.get("split"), r.get("confidence")) for r in rows], str(sp)
    rows = list(csv.DictReader(open(ROOT / "data/manifest.csv")))
    out = []
    for o in rows:
        if o["kind"] != "original":
            continue
        for r in rows:
            if r["kind"] == "tutorial" and r["song_id"] == o["song_id"]:
                out.append((r["video_id"], o["video_id"], None, "manifest"))
    return out, "data/manifest.csv"


MODEL_RUN = "c4-notab"        # labels lesson audio in the model route (trained on lessons + GuitarSet only)
WHISPER_CACHE = cd.CACHE / "whisper"      # gitignored; transcripts made here for lessons that have none
WHISPER_DIRS = [ROOT / "data/transcripts/whisperx", GH / "Guitar-Transcript-App/data/transcripts/whisperx", WHISPER_CACHE]
MLX_WHISPER = GH / "Guitar-Transcript-App/.venv/bin/mlx_whisper"
PAIR_SOURCE = {}                          # (lesson, original) -> song_pairs.csv source column


def ensure_transcript(vid: str, audio: Path) -> bool:
    """MLX Whisper (large-v3-turbo, word timestamps; the repo's local_features.sh settings) for a lesson with no
    transcript, so the model route can keep speech-free spans only. Returns whether a transcript now exists."""
    if speech_intervals(vid) is not None:
        return True
    if not MLX_WHISPER.exists():
        return False
    WHISPER_CACHE.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(MLX_WHISPER), str(audio), "--model", "mlx-community/whisper-large-v3-turbo", "--language", "en",
                    "--word-timestamps", "True", "--condition-on-previous-text", "False",
                    "--hallucination-silence-threshold", "2", "--output-format", "json", "--output-dir", str(WHISPER_CACHE)],
                   capture_output=True)
    out = WHISPER_CACHE / f"{audio.stem}.json"
    if out.exists() and audio.stem != vid:
        out.rename(WHISPER_CACHE / f"{vid}.json")
    return speech_intervals(vid) is not None


def speech_intervals(vid: str, pad: float = 0.3):
    """Word intervals from a WhisperX / MLX Whisper transcript of the lesson, if one exists (None otherwise)."""
    for d in WHISPER_DIRS:
        f = d / f"{vid}.json"
        if f.exists():
            js = json.loads(f.read_text())
            out = []
            for sg in js.get("segments", []):
                for w in sg.get("words", []):
                    if w.get("start") is not None and w.get("end") is not None:
                        out.append((w["start"] - pad, w["end"] + pad))
            return out
    return None


_NET = {}


def model_lesson_spans(vid: str, conf_thr: float, min_dur: float = 1.0) -> tuple[list[dict], dict]:
    """Model route: the chord model (MODEL_RUN) decodes the lesson audio (frame Viterbi, the run's dev-tuned
    settings); spans whose mean state probability is >= conf_thr and that last >= min_dur s are kept, minus any span
    overlapping speech (WhisperX words) when a transcript exists. Returns lesson-style spans and stats."""
    from tutortab import chord_model as cm
    audio = cd.audio_for(vid)
    if audio is None:
        return [], {"error": "no lesson audio"}
    if "net" not in _NET:
        _NET["net"], _ = cm.load(ROOT / "models/chords" / MODEL_RUN / "best.pt")
        dp = ROOT / "models/chords" / MODEL_RUN / "decode.json"
        _NET["pf"] = json.loads(dp.read_text())["params"]["p_change_frame"] if dp.exists() else 0.02
    pc = cd.CACHE / "post" / MODEL_RUN / f"lesson_{vid}.npz"
    if pc.exists():
        z = np.load(pc)
        post = {k: z[k] for k in ("root", "qual", "bass")}
    else:
        C = cd.features(f"lesson_{vid}", audio)
        post = cm.posteriors(_NET["net"], C)
        pc.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pc, **{k: v.astype(np.float32) for k, v in post.items()})
    S = cm.chord_loglik(post)
    segs = cm.decode_frames(post, p_change=_NET["pf"])
    if not ensure_transcript(vid, audio):     # no speech map -> no labels (talk-through lessons must be gated)
        return [], {"segments": len(segs), "error": "no transcript", "whisper": False}
    sp = speech_intervals(vid)
    out, st = [], {"segments": len(segs), "low_conf": 0, "short": 0, "speech": 0, "whisper": sp is not None}
    for a, b, ch in segs:
        if ch[0] is None:
            continue
        if b - a < min_dur:
            st["short"] += 1
            continue
        i0, i1 = int(a * cd.FPS), max(int(a * cd.FPS) + 1, int(b * cd.FPS))
        conf = float(np.exp(S[i0:i1, cm.state_of((ch[0], ch[1], None))]).mean())
        if conf < conf_thr:
            st["low_conf"] += 1
            continue
        if sp and any(x < b and y > a for x, y in sp):
            st["speech"] += 1
            continue
        out.append({"t": a, "t_end": b, "chord": list(ch), "mode": "model"})
    st["kept"] = len(out)
    st["kept_s"] = round(sum(s["t_end"] - s["t"] for s in out), 1)
    return out, st


def run(route: str = "screen", conf_thr: float = 0.6, only=None):
    out_dir = WEAK if route == "screen" else cd.CACHE / "weak_model"
    res_path = ROOT / ("results/weak-labels.json" if route == "screen" else "results/weak-labels-model.json")
    prm = json.loads(PARAMS.read_text())["params"] if PARAMS.exists() else {}
    prs, src = pairs()
    test = json.dumps(json.loads((GH / "gta-data/data/eval/split_v2.json").read_text())["test"])
    import subprocess as _sp
    rev = _sp.run(["git", "-C", str(GH / "gta-data"), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    ver = json.loads((GH / "gta-data/data/eval/split_v2.json").read_text()).get("version")
    summary = {"pairs_source": src, "pairs_rev": rev, "split_version": ver, "route": route,
               "model_run": MODEL_RUN if route == "model" else None, "conf_thr": conf_thr if route == "model" else None,
               "pairs_listed": len(prs), "params": {**wa.DEFAULTS, **prm}, "songs": {},
               "side_rule": "an original is test if any of its lessons is test (pairs file or data/eval/split.json), "
                            "else dev if any is dev, else train; with several labelled lessons the one giving the most "
                            "kept seconds is used"}
    rank = {"test": 0, "dev": 1, "train": 2}
    frozen = cd.splits()
    sides = {}
    for lesson, orig, split, _ in prs:
        for sd in (split, frozen.get(lesson), "test" if (orig in test or lesson in test) else None):
            if sd in rank and rank[sd] < rank.get(sides.get(orig), 9):
                sides[orig] = sd
    best_s = {}
    screen_ok = {json.loads(p.read_text())["original"] for p in WEAK.glob("orig_*.json")
                 if json.loads(p.read_text()).get("verified")} if route == "model" else set()
    for lesson, orig, split, conf in prs:
        if conf not in ("manifest", "high", "medium") or (only and orig not in only):
            continue
        if route == "model" and sides.get(orig, "test") == "test" and orig not in screen_ok:
            continue    # model route on test-side originals only to validate it against the on-screen route
        lf = cd.CACHE / "labels" / f"lesson_{lesson}.json"
        audio = cd.audio_for(orig)
        if audio is None:
            continue
        if route == "screen":
            if not lf.exists():
                continue
            lab = json.loads(lf.read_text())
            lst = None
        else:
            spans, lst = model_lesson_spans(lesson, conf_thr)
            if not spans:
                continue
            lab = {"spans": spans}
        key = f"rec_{orig}"
        C = cd.features(key, audio)
        beats = beats_for(key, audio)
        r = wa.weak_labels(C, beats, len(C) / cd.FPS, lab["spans"], prm)
        vocab = sorted({cv.transpose(tuple(s["chord"]), r["shift"] or 0) for s in lab["spans"] if s["chord"][0] is not None}, key=str)
        chk = wa.label_check(C, r["spans"], vocab)
        side = sides.get(orig, "test")
        lab_s = sum(b - a for a, b, _ in r["spans"])
        if orig in best_s and best_s[orig] >= lab_s:
            continue
        best_s[orig] = lab_s
        # alignment check (automatic pair search can return another version, key or a live take): the kept spans
        # must fit the recording's chroma (label_check top-1 >= 0.5 over >= 5 spans) with a clear transposition
        verified = bool(chk.get("n", 0) >= 5 and chk["top1"] >= VERIFY_TOP1 and (r.get("shift_margin") or 0) >= VERIFY_MARGIN)
        use = verified and conf in TRAIN_CONF
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"orig_{orig}.json").write_text(json.dumps({"original": orig, "lesson": lesson, "split": side,
                                                            "route": route, "lesson_route_stats": lst,
                                                            "source": PAIR_SOURCE.get((lesson, orig), "manifest"),
                                                            "pair_confidence": conf, "verified": verified,
                                                            "use_for_training": use,
                                                            "spans": [(a, b, list(c)) for a, b, c in r["spans"]],
                                                            "shift": r["shift"], "occurrences": r["occurrences"]}, default=float))
        summary["songs"][orig] = {"lesson": lesson, "source": PAIR_SOURCE.get((lesson, orig), "manifest"), "split": side, "pair_confidence": conf, "verified": verified,
                                  "use_for_training": use, "phrases": r["phrases"], "shift": r["shift"],
                                  "shift_margin": r.get("shift_margin"), "coverage": r["coverage"],
                                  "labelled_s": round(sum(b - a for a, b, _ in r["spans"]), 1),
                                  "occurrences": len(r["occurrences"]), "kept": sum(o["kept"] for o in r["occurrences"]),
                                  "label_check": chk, "lesson_route_stats": lst}
        print(orig, summary["songs"][orig], flush=True)
    ss = summary["songs"].values()
    summary["counts"] = {"originals_aligned": len(ss),
                         "with_kept_spans": sum(1 for x in ss if x["labelled_s"] > 0),
                         "verified": sum(1 for x in ss if x["verified"]),
                         "dropped_by_alignment_check": sum(1 for x in ss if x["labelled_s"] > 0 and not x["verified"]),
                         "medium_confidence_not_used": sum(1 for x in ss if x["verified"] and x["pair_confidence"] not in TRAIN_CONF),
                         "labelled_min_used_by_split": {sd: round(sum(x["labelled_s"] for x in ss if x["verified"] and x["split"] == sd
                                                                      and (sd != "train" or x["use_for_training"])) / 60, 2)
                                                        for sd in ("train", "dev", "test")}}
    if only and res_path.exists():     # partial rerun (--only): merge into the existing summary
        prev = json.loads(res_path.read_text())
        prev["songs"].update(json.loads(json.dumps(summary["songs"], default=float)))
        prev.setdefault("partial_runs", []).append({k: summary[k] for k in ("pairs_rev", "split_version", "conf_thr")}
                                                   | {"only": sorted(only)})
        ss = prev["songs"].values()
        summary = {**prev, "counts": {**summary["counts"], **{
            "originals_aligned": len(ss), "with_kept_spans": sum(1 for x in ss if x["labelled_s"] > 0),
            "verified": sum(1 for x in ss if x["verified"]),
            "dropped_by_alignment_check": sum(1 for x in ss if x["labelled_s"] > 0 and not x["verified"]),
            "labelled_min_used_by_split": {sd: round(sum(x["labelled_s"] for x in ss if x["verified"] and x["split"] == sd
                                                         and (sd != "train" or x["use_for_training"])) / 60, 2)
                                           for sd in ("train", "dev", "test")}}}}
    res_path.write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run"])
    ap.add_argument("--route", default="screen", choices=["screen", "model"])
    ap.add_argument("--conf-thr", type=float, default=0.6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--only-file", help="file of original ids, one per line (ids may start with '-')")
    a = ap.parse_args()
    if a.only_file:
        a.only = [x.strip() for x in open(a.only_file) if x.strip()]
    tune() if a.cmd == "tune" else run(a.route, a.conf_thr, a.only)
