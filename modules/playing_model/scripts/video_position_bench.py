"""Benchmark the local video position labeler (tutortab.video_position).

Default benchmarks (already labeled, nothing is relabeled here), all 10 lessons = development:
  v3: data/video_pilot/tasks_v3.jsonl + key_v3.jsonl (kind == "real", 275 tasks)
  v5: data/video_pilot/tasks_v5.jsonl + key_v5.jsonl (266 tasks)

Any other task set:
  --tasks <jsonl> --key <jsonl> --name <label>
  tasks: {task_id, images: [frame paths relative to the repo], options: {letter: {string, fret}}}
  key:   {task_id, video_id, answer, n_options, lowest_fret} (video_id groups frames into lessons;
         the answer is only used for scoring)

Pipeline per lesson: every frame gets neck candidates (validated by physical checks), the
fretting hand is looked for on the best few, the lesson's dominant neck (camera and layout are
static) is found without labels and used to pick each frame's neck, then each task is decided
from its two frames. The confidence is a logistic model on label-free features. On the default
benchmarks it is evaluated leave-one-lesson-out (fit on 9 lessons, scored on the 10th, threshold
also picked on the 9); `--fit-confidence` prints the weights fitted on all 10 for
tutortab.video_position.CONF_COEF. New task sets use the shipped weights and threshold.

Usage (venv with opencv + mediapipe, see requirements-local.txt):
  PYTHONPATH=src .venv/bin/python scripts/video_position_bench.py                 # v3 + v5
  PYTHONPATH=src .venv/bin/python scripts/video_position_bench.py \\
      --tasks data/video_pilot/tasks_X.jsonl --key data/video_pilot/key_X.jsonl --name X

Writes results/video-position-local[-<name>].json and data/video_pilot/predictions_local/<name>.jsonl.
Per-frame analysis is cached in outputs/cache/video_position/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tutortab import video_position as vp

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "video_pilot"
CACHE = ROOT / "outputs" / "cache" / "video_position"
HAND_MODEL = ROOT / ".venv" / "models" / "hand_landmarker.task"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")

THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
LESSON_TARGET = 0.90  # ... and in every lesson that keeps a handful (>= 6) of tasks
TARGET_ACC = 0.93  # pooled accuracy on kept tasks required when picking a threshold (margin over 0.90)
CACHE_VERSION = "v4"
TOP_CANDS = 2
RATIO_SIGMA_CAL = 0.18    # spacing/spread cue width once the lesson's foreshortening is calibrated
RATIO_SIGMA_UNCAL = 0.35  # ... and before (camera angle unknown)
CAL_MIN_P = 0.8
CAL_MIN_N = 6
LESSON_NUMBERING = True
NUT_SIGMA_REL = 0.3
DECIDE_KW = {}
OFF_MODE_SUPPORT = 0.5  # lesson support above which frames off the lesson's neck abstain


# ------------------------------------------------------------------ data

def load_set(tasks_path, key_path, real_only=True):
    key = {}
    for line in open(key_path):
        k = json.loads(line)
        key[k["task_id"]] = k
    rows = []
    for line in open(tasks_path):
        t = json.loads(line)
        k = key.get(t["task_id"])
        if k is None:
            continue
        if real_only and k.get("kind", "real") != "real":
            continue
        rows.append((t, k))
    return rows


def load_sonnet(path):
    out = {}
    if path and Path(path).exists():
        for line in open(path):
            r = json.loads(line)
            out[r["task_id"]] = r
    return out


# ------------------------------------------------------------------ per-frame analysis

_MODEL = None


def _init_worker():
    global _MODEL
    import cv2

    cv2.setNumThreads(1)
    _MODEL = vp.load_hand_model(HAND_MODEL)


def analyse_path(img_path):
    """Candidates + finalized geometry for the top few candidates of one frame (cached)."""
    import cv2

    rel = Path(img_path)
    cp = CACHE / f"{CACHE_VERSION}_{rel.parent.name}_{rel.stem}.pkl"
    if cp.exists():
        try:
            return pickle.load(open(cp, "rb")), 0.0
        except Exception:
            pass
    t0 = time.time()
    img = cv2.imread(str(ROOT / img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    cands = [c for c in vp.frame_candidates(img) if c.grid is not None]
    hands = vp.detect_hands(_MODEL, img)
    geoms = []
    for c in cands[:TOP_CANDS]:
        if c.val < 0.2 and geoms:
            break
        g = vp.finalize(img, c, hands=hands, hand_model=_MODEL)
        geoms.append(g)
    res = {"geoms": geoms}
    dt = time.time() - t0
    res["seconds"] = dt
    pickle.dump(res, open(cp, "wb"))
    return res, dt


def analyse_all(paths, workers, use_cache=True):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not use_cache:
        for p in paths:
            rel = Path(p)
            cp = CACHE / f"{CACHE_VERSION}_{rel.parent.name}_{rel.stem}.pkl"
            if cp.exists():
                cp.unlink()
    out, fresh = {}, []
    if workers <= 1:
        _init_worker()
        for p in paths:
            out[p], dt = analyse_path(p)
            if dt:
                fresh.append(dt)
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
            for p, (r, dt) in zip(paths, ex.map(analyse_path, paths, chunksize=4)):
                out[p] = r
                if dt:
                    fresh.append(dt)
    return out, fresh


# ------------------------------------------------------------------ lesson level

def frame_score(g):
    return g.feats.get("val", 0.0) * (0.4 + 0.6 * vp.hand_score(g.feats))


def choose_frames(frames_by_lesson, analysed):
    """Per lesson: dominant neck (no labels), then each frame's geometry consistent with it."""
    chosen, lesson_info = {}, {}
    for vid, paths in frames_by_lesson.items():
        sigs, ws = [], []
        for p in paths:
            gs = [g for g in analysed[p]["geoms"] if g.ok]
            if not gs:
                continue
            g = max(gs, key=frame_score)
            sigs.append(vp.neck_signature(g.neck, g.grid))
            ws.append(frame_score(g))
        mode, support = vp.lesson_mode(sigs, ws)
        # which end of the neck the body is at is fixed for a static camera: majority vote
        ov = sum(w * s[4] for s, w in zip(sigs, ws) if mode is not None and vp.same_neck(mode, s))
        orient = float(np.sign(ov)) if ov else 0.0
        n_ok = 0
        for p in paths:
            gs = [g for g in analysed[p]["geoms"] if g.ok]
            if not gs:
                chosen[p] = (vp.FrameGeom(ok=False, reason="no neck"), False)
                continue

            def on_mode(g):
                sg = vp.neck_signature(g.neck, g.grid)
                return mode is not None and vp.same_neck(mode, sg) and (orient == 0 or sg[4] == orient)

            g = max(gs, key=lambda g: frame_score(g) * (1.0 if on_mode(g) or mode is None else 0.4))
            on = on_mode(g)
            if not on and mode is not None and support >= OFF_MODE_SUPPORT:
                # the lesson has a clear neck and this frame did not find it: abstain
                g = vp.FrameGeom(ok=False, reason="off lesson neck", neck=g.neck)
            chosen[p] = (g, on)
            if on and g.feats.get("val", 0) >= 0.5:
                n_ok += 1
        lesson_info[vid] = {"support": round(support, 3), "ok_share": round(n_ok / max(1, len(paths)), 3),
                            "mode": [round(v, 1) for v in mode] if mode else None, "n_frames": len(paths),
                            "mode_sig": mode}
    return chosen, lesson_info


def calibrate_lessons(frames_by_lesson, chosen, min_p=None, min_n=None):
    """Per-lesson log correction of the spacing/spread ratio, from frames whose numbering is
    already confident without the ratio cue (nut + inlays). Uses no labels."""
    min_p = CAL_MIN_P if min_p is None else min_p
    min_n = CAL_MIN_N if min_n is None else min_n
    rho = {}
    for vid, paths in frames_by_lesson.items():
        vals = []
        for p in paths:
            g, _ = chosen[p]
            if not g.ok or not g.cues.get("ratio"):
                continue
            post = vp.numbering_posterior(g.cues, w_ratio=0.0)
            k = max(post, key=post.get)
            if post[k] < min_p:
                continue
            for m, r in g.cues["ratio"]:
                n = m + k
                if n >= 1:
                    vals.append(math.log(r) - math.log(float(vp._expected_ratio(n))))
        rho[vid] = (float(np.median(vals)), len(vals)) if len(vals) >= min_n else (0.0, len(vals))
    return rho


def predict(rows, analysed, no_calib=False):
    frames_by_lesson = defaultdict(list)
    for t, k in rows:
        for p in t["images"]:
            if p not in frames_by_lesson[k["video_id"]]:
                frames_by_lesson[k["video_id"]].append(p)
    chosen, info = choose_frames(frames_by_lesson, analysed)
    rho = {} if no_calib else calibrate_lessons(frames_by_lesson, chosen)
    for vid, ps in frames_by_lesson.items():
        lr = rho.get(vid, (0.0, 0))[0]
        for p in ps:
            g = chosen[p][0]
            if g.ok and g.cues:
                g.k_post = vp.numbering_posterior(g.cues, log_rho=lr, ratio_sigma=RATIO_SIGMA_CAL if lr else RATIO_SIGMA_UNCAL)
        mode = info[vid]["mode_sig"]
        info[vid]["nut_agree"] = 0.0
        if mode is not None:
            gs = [chosen[p][0] for p in ps if chosen[p][1] and chosen[p][0].ok]
            posts, agree, share = vp.lesson_numbering(gs, mode, sigma_rel=NUT_SIGMA_REL, return_agreement=True)
            info[vid]["nut_agree"] = round(share, 3)
            for g, post, a in zip(gs, posts, agree):
                g.feats["nut_agree"] = a
                if LESSON_NUMBERING:
                    g.k_post = post
    preds = []
    for t, k in rows:
        gs = [chosen[p][0] for p in t["images"]]
        on = [chosen[p][1] for p in t["images"]]
        d = vp.decide(t["options"], gs, **DECIDE_KW)
        f = dict(d.get("feats") or {})
        if f:
            f["two_frames"] = float(sum(g.ok for g in gs) == 2)
            f["on_mode"] = float(np.mean([o for g, o in zip(gs, on) if g.ok])) if any(g.ok for g in gs) else 0.0
            f["lesson_support"] = info[k["video_id"]]["support"]
            f["lesson_ok"] = info[k["video_id"]]["ok_share"]
            f["lesson_nut_agree"] = info[k["video_id"]]["nut_agree"]
            f["nut_agree"] = float(np.mean([g.feats.get("nut_agree", 0.0) for g in gs if g.ok])) if any(g.ok for g in gs) else 0.0
        preds.append({
            "task_id": t["task_id"], "video_id": k["video_id"], "choice": d["choice"],
            "p_raw": d["confidence"], "feats": f, "answer": k.get("answer"),
            "n_options": len(t["options"]),
            "lowest_fret": k.get("lowest_fret") or vp.lowest_fret_letter(t["options"]),
            "why": d.get("why", ""),
        })
    return preds, info, rho


# ------------------------------------------------------------------ confidence + scoring

OPEN_DIST_GRID = [0.3, 0.6, 1.0, 1.6]


def lolo_tune_open_dist(sets, analysed, no_calib=False):
    """Leave-one-lesson-out check of the open-string distance: for each lesson pick the grid
    value best on the other lessons and score it on the held-out one."""
    global DECIDE_KW
    keep = DECIDE_KW
    right = {}  # value -> {vid: [n_right, n]}
    for od in OPEN_DIST_GRID:
        DECIDE_KW = dict(keep, open_dist=od)
        acc = defaultdict(lambda: [0, 0])
        for _, rows, _ in sets:
            preds, _, _ = predict(rows, analysed, no_calib)
            for p in preds:
                acc[p["video_id"]][0] += p["choice"] == p["answer"]
                acc[p["video_id"]][1] += 1
        right[od] = dict(acc)
    DECIDE_KW = keep
    lessons = sorted(right[OPEN_DIST_GRID[0]])
    out = {"grid": OPEN_DIST_GRID, "per_lesson": {}}
    tot_r = tot_n = 0
    for vid in lessons:
        def train_acc(od):
            r = sum(v[0] for k, v in right[od].items() if k != vid)
            n = sum(v[1] for k, v in right[od].items() if k != vid)
            return r / n
        best = max(OPEN_DIST_GRID, key=train_acc)
        r, n = right[best][vid]
        tot_r += r
        tot_n += n
        out["per_lesson"][vid] = {"chosen_on_other_9": best, "heldout_acc": round(r / n, 3), "n": n}
    out["heldout_acc_pooled"] = round(tot_r / tot_n, 3)
    out["acc_by_value_all_lessons"] = {od: round(sum(v[0] for v in right[od].values()) /
                                                 sum(v[1] for v in right[od].values()), 3) for od in OPEN_DIST_GRID}
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def pick_threshold(preds, target=TARGET_ACC, lesson_target=LESSON_TARGET, min_kept=10, min_lesson=6):
    """Lowest threshold (>= 0.5) whose kept tasks reach ``target`` pooled accuracy AND
    ``lesson_target`` accuracy (or at most one error) in every lesson that keeps at least
    ``min_lesson`` tasks."""
    cov = [p for p in preds if p["choice"] != "X"]
    # start at 0.5: below it, tasks that fail the consistency checks would be kept
    for th in np.arange(0.5, 0.991, 0.01):
        kept = [p for p in cov if p["confidence"] >= th]
        if len(kept) < min_kept:
            break
        if sum(p["choice"] == p["answer"] for p in kept) / len(kept) < target:
            continue
        by = defaultdict(list)
        for p in kept:
            by[p["video_id"]].append(p["choice"] == p["answer"])
        # a single error in a small lesson is tolerated (noise of the reference labels)
        if all(np.mean(v) >= lesson_target or len(v) - sum(v) <= 1 for v in by.values() if len(v) >= min_lesson):
            return round(float(th), 2)
    return 0.99


def lolo_confidence(preds):
    """Leave-one-lesson-out: fit on 9 lessons, score the 10th; threshold also picked on the 9."""
    lessons = sorted({p["video_id"] for p in preds})
    usable = [p for p in preds if p["choice"] != "X" and p["answer"] is not None]
    out = {}
    for vid in lessons:
        tr = [p for p in usable if p["video_id"] != vid]
        X = [vp.conf_vector(p["feats"]) for p in tr]
        y = [p["choice"] == p["answer"] for p in tr]
        coef = vp.fit_logistic(X, y)
        for p in tr:
            p["_c"] = vp.confidence(p["feats"], coef)
        th = pick_threshold([dict(p, confidence=p["_c"]) for p in tr])
        for p in preds:
            if p["video_id"] == vid:
                p["confidence_lolo"] = vp.confidence(p["feats"], coef) if p["choice"] != "X" else 0.0
                p["threshold_lolo"] = th
        out[vid] = th
    for p in preds:
        p.pop("_c", None)
    return out


def metrics(preds, threshold, conf_key="confidence", th_key=None):
    n = len(preds)
    if n == 0:
        return {"n": 0}
    cov = [p for p in preds if p["choice"] != "X"]
    right = sum(p["choice"] == p["answer"] for p in preds)
    out = {
        "n": n,
        "coverage": round(len(cov) / n, 3),
        "acc_overall": round(right / n, 3),
        "acc_overall_ci": wilson(right, n),
        "acc_covered": round(right / len(cov), 3) if cov else None,
        "acc_covered_ci": wilson(right, len(cov)),
        "chance": round(float(np.mean([1.0 / p["n_options"] for p in preds])), 3),
        "lowest_fret": round(sum(p["lowest_fret"] == p["answer"] for p in preds) / n, 3),
    }

    def th_of(p):
        return p[th_key] if th_key else threshold

    kept = [p for p in cov if p[conf_key] >= th_of(p)]
    kr = sum(p["choice"] == p["answer"] for p in kept)
    out["kept_at_threshold"] = {"threshold": threshold if not th_key else "per-fold", "kept": len(kept),
                                "share_kept": round(len(kept) / n, 3),
                                "acc": round(kr / len(kept), 3) if kept else None, "acc_ci": wilson(kr, len(kept))}
    rc = []
    for th in THRESHOLDS:
        k2 = [p for p in cov if p[conf_key] >= th]
        rc.append({"threshold": th, "kept": len(k2), "share_kept": round(len(k2) / n, 3),
                   "acc": round(sum(p["choice"] == p["answer"] for p in k2) / len(k2), 3) if k2 else None})
    out["risk_coverage"] = rc
    son = [p for p in preds if p.get("sonnet") is not None]
    if son:
        out["sonnet_acc"] = round(sum(p["sonnet"] == p["answer"] for p in son) / len(son), 3)
        sk = [p for p in kept if p.get("sonnet") is not None]
        out["sonnet_acc_on_kept"] = round(sum(p["sonnet"] == p["answer"] for p in sk) / len(sk), 3) if sk else None
    by = defaultdict(list)
    for p in preds:
        by[p["video_id"]].append(p)
    out["per_lesson"] = {}
    for vid, ps in sorted(by.items()):
        c = [p for p in ps if p["choice"] != "X"]
        hi = [p for p in c if p[conf_key] >= th_of(p)]
        out["per_lesson"][vid] = {
            "n": len(ps), "coverage": round(len(c) / len(ps), 3),
            "acc_overall": round(sum(p["choice"] == p["answer"] for p in ps) / len(ps), 3),
            "acc_covered": round(sum(p["choice"] == p["answer"] for p in c) / len(c), 3) if c else None,
            "kept": len(hi), "share_kept": round(len(hi) / len(ps), 3),
            "acc_kept": round(sum(p["choice"] == p["answer"] for p in hi) / len(hi), 3) if hi else None,
            "lowest_fret": round(sum(p["lowest_fret"] == p["answer"] for p in ps) / len(ps), 3),
            "sonnet_acc": round(sum(p["sonnet"] == p["answer"] for p in ps if p.get("sonnet")) /
                                max(1, sum(1 for p in ps if p.get("sonnet"))), 3),
        }
    return out


def print_table(title, m):
    print(f"\n{title}: n={m['n']} cov={m['coverage']} acc={m['acc_overall']} acc|cov={m['acc_covered']} "
          f"kept={m['kept_at_threshold']}")
    print(f"  {'lesson':12s} {'n':>4s} {'cov':>5s} {'acc':>5s} {'kept':>5s} {'acc_kept':>8s} {'lowest':>6s}")
    for vid, r in m["per_lesson"].items():
        print(f"  {vid:12s} {r['n']:4d} {r['coverage']:5.2f} {r['acc_overall']:5.2f} {r['share_kept']:5.2f} "
              f"{(r['acc_kept'] if r['acc_kept'] is not None else float('nan')):8.2f} {r['lowest_fret']:6.2f}")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", help="task jsonl (frames + options); default: v3 + v5 benchmarks")
    ap.add_argument("--key", help="key jsonl (task_id, video_id, answer, n_options, lowest_fret)")
    ap.add_argument("--name", help="label for outputs (required with --tasks)")
    ap.add_argument("--sonnet", help="optional Sonnet predictions jsonl for comparison")
    ap.add_argument("--final", action="store_true", help="(kept for compatibility; all lessons are scored)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-calib", action="store_true", help="skip per-lesson ratio calibration")
    ap.add_argument("--fit-confidence", action="store_true",
                    help="print confidence weights fitted on all scored tasks (for CONF_COEF)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    if not HAND_MODEL.exists():
        raise SystemExit(f"MediaPipe hand model missing: download {HAND_URL} to {HAND_MODEL}")

    if args.tasks:
        if not (args.key and args.name):
            raise SystemExit("--tasks needs --key and --name")
        sets = [(args.name, load_set(ROOT / args.tasks, ROOT / args.key, real_only=True), args.sonnet)]
        out_json = ROOT / "results" / f"video-position-local-{args.name}.json"
        own_conf = False
    else:
        sets = [(b, load_set(PILOT / f"tasks_{b}.jsonl", PILOT / f"key_{b}.jsonl"),
                 PILOT / f"predictions_{b}" / "sonnet.jsonl") for b in ("v3", "v5")]
        out_json = ROOT / "results" / "video-position-local.json"
        own_conf = True

    paths = sorted({p for _, rows, _ in sets for t, _ in rows for p in t["images"]})
    t0 = time.time()
    analysed, fresh = analyse_all(paths, args.workers, use_cache=not args.no_cache)
    print(f"analysed {len(paths)} frames in {time.time() - t0:.0f}s ({len(fresh)} fresh)")

    all_preds = {}
    infos = {}
    for name, rows, son_path in sets:
        preds, info, rho = predict(rows, analysed, args.no_calib)
        son = load_sonnet(son_path)
        for p in preds:
            s = son.get(p["task_id"])
            p["sonnet"] = s["choice"] if s else None
        all_preds[name] = preds
        infos[name] = {"lessons": {v: {a: b for a, b in d.items() if a != "mode_sig"} for v, d in info.items()}, "lesson_log_rho": {v: [round(a, 3), b] for v, (a, b) in rho.items()}}

    pooled = [p for ps in all_preds.values() for p in ps]
    lolo_od = lolo_tune_open_dist(sets, analysed, args.no_calib) if own_conf else None
    if lolo_od:
        print("open-string distance, leave-one-lesson-out:", lolo_od["heldout_acc_pooled"],
              {v: d["chosen_on_other_9"] for v, d in lolo_od["per_lesson"].items()}, lolo_od["acc_by_value_all_lessons"])
    results = {
        "labeler": "tutortab.video_position pass 2 (validated neck candidates, board-type aware wires/skin, "
                   "MediaPipe on neck crops, lesson consensus, logistic confidence)",
        "confidence_features": vp.CONF_FEATURES,
        "benchmarks": {},
    }
    if lolo_od:
        results["lolo_open_string_distance"] = lolo_od
    if own_conf:
        lolo_th = lolo_confidence(pooled)
        coef = vp.fit_logistic([vp.conf_vector(p["feats"]) for p in pooled if p["choice"] != "X"],
                               [p["choice"] == p["answer"] for p in pooled if p["choice"] != "X"])
        for p in pooled:
            p["confidence"] = vp.confidence(p["feats"], coef) if p["choice"] != "X" else 0.0
        threshold = pick_threshold(pooled)
        results["confidence_coef_all10"] = coef
        results["lolo_thresholds"] = lolo_th
        if args.fit_confidence:
            print("CONF_COEF =", [round(c, 4) for c in coef], "threshold", threshold)
    else:
        if vp.CONF_COEF is None:
            raise SystemExit("tutortab.video_position.CONF_COEF is not set; run the default bench with --fit-confidence")
        for p in pooled:
            p["confidence"] = vp.confidence(p["feats"]) if p["choice"] != "X" else 0.0
        threshold = vp.CONF_THRESHOLD
    results["recommended_threshold"] = threshold
    results["recommended_threshold_note"] = (
        f"keep a label when confidence >= {threshold}; chosen as the lowest threshold with >= {TARGET_ACC} "
        "pooled accuracy on kept tasks of the development lessons")

    out_dir = PILOT / "predictions_local"
    out_dir.mkdir(exist_ok=True)
    for name, preds in all_preds.items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps({"task_id": p["task_id"], "video_id": p["video_id"], "choice": p["choice"],
                                    "confidence": round(p["confidence"], 3),
                                    "keep": bool(p["choice"] != "X" and p["confidence"] >= threshold)}) + "\n")
        b = dict(infos[name])
        if all(p["answer"] is not None for p in preds):
            b["all"] = metrics(preds, threshold)
            print_table(f"{name} (shipped confidence, threshold {threshold})", b["all"])
            if own_conf:
                b["lolo"] = metrics(preds, None, conf_key="confidence_lolo", th_key="threshold_lolo")
                print_table(f"{name} leave-one-lesson-out", b["lolo"])
        results["benchmarks"][name] = b
    if own_conf:
        results["pooled_lolo"] = metrics(pooled, None, conf_key="confidence_lolo", th_key="threshold_lolo")
        print_table("pooled v3+v5 leave-one-lesson-out", results["pooled_lolo"])
    secs = [a.get("seconds") for a in analysed.values() if a.get("seconds")]
    results["seconds_per_frame"] = {
        "mean_cpu_seconds_per_frame": round(float(np.mean(secs)), 3) if secs else None,
        "n_frames_timed": len(secs),
        "note": ("time per frame inside one of several parallel worker processes (OpenCV + MediaPipe, CPU, "
                 "M4 Pro), inflated by contention; a single process measured 0.31 s/frame (0.61 s/task) "
                 "on 40 random frames. 2 frames per task"),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(results, open(out_json, "w"), indent=1)
    print("wrote", out_json)


if __name__ == "__main__":
    main()
