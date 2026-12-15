"""Dense string labels from video for training lessons (RQ3 distillation experiment).

For a training lesson (manifest `kind=tutorial`, `status=features`, `split` in {silver, fewshot})
with video in data/video/, take Basic Pitch notes (data/notes/<id>.csv) that pass a quality filter,
grab two frames per note, run the local video position labeler (tutortab.video_position, lesson-level
steps over all of the lesson's frames together) and write one line per note to
data/video_labels/<id>.jsonl: time, midi, string, fret, confidence, keep (+ choice, duration, velocity).

Note filter: duration >= 0.12 s; velocity >= the lesson's median velocity; at least 2 playable
positions in standard tuning (no capo); onset >= 0.25 s after the previously selected onset (notes
scanned in time order, the loudest of simultaneous onsets first); then at most --cap notes by seeded
sampling. Frames at onset + 0.15 s and + 0.6 s (same as the RQ3 video tasks).

Lessons are skipped when the lesson may not be in standard tuning without capo: any silver row with
a hypothesis other than (0, standard), any grounded event with such a hypothesis, or any extracted
event whose context names a capo or a non-standard tuning. TEST lessons (split gold/ref) are never
touched.

Resumable: a lesson whose output exists is skipped; frames are written atomically and deleted after
the lesson is labeled; per-frame analysis is cached in outputs/cache/video_position/ (gitignored).

  PYTHONPATH=src .venv/bin/python scripts/dense_video_labels.py plan            # eligible / skipped lessons
  PYTHONPATH=src .venv/bin/python scripts/dense_video_labels.py label [IDS...]   # label lessons with video
  PYTHONPATH=src .venv/bin/python scripts/dense_video_labels.py label --follow data/video_labels/.downloads_done
  PYTHONPATH=src .venv/bin/python scripts/dense_video_labels.py download         # fetch video for the plan
  PYTHONPATH=src .venv/bin/python scripts/dense_video_labels.py sanity [IDS...]  # dense vs silver agreement
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import train_string_model as tsm  # noqa: E402  (numpy only at import time)

OUT = ROOT / "data" / "video_labels"
FRAMES = ROOT / "data" / "video_labels_frames"
VIDEO = ROOT / "data" / "video"
FRAME_OFFSETS = (("a", 0.15), ("b", 0.6))
MIN_DUR = 0.12
MIN_GAP = 0.25
LETTERS = "ABCDEF"
YTDLP = "/opt/homebrew/Cellar/yt-dlp/2026.10.26/bin/yt-dlp"
TRAIN_SPLITS = {"silver", "fewshot"}
TEST_SPLITS = {"gold", "ref"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ lesson selection

def manifest() -> dict:
    return {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}


def silver_rows() -> list[dict]:
    return [json.loads(l) for l in open(ROOT / "data/silver/fewshot.jsonl") if l.strip()]


def nonstandard_reason(vid: str, silver_by_vid: dict) -> str | None:
    for r in silver_by_vid.get(vid, []):
        if tuple(r.get("hypothesis") or (0, "standard")) != (0, "standard"):
            return f"silver hypothesis {r['hypothesis']}"
    f = ROOT / "outputs/grounding/fewshot" / f"{vid}.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            e = json.loads(line)
            h = (e.get("grounded") or {}).get("hypothesis")
            if h is not None and tuple(h) != (0, "standard"):
                return f"grounding hypothesis {h}"
            c = e.get("context") or {}
            if (c.get("capo") or 0) > 0 or c.get("tuning") not in (None, "standard"):
                return f"context capo={c.get('capo')} tuning={c.get('tuning')}"
    return None


def plan() -> tuple[list[str], dict]:
    """Eligible training lessons with silver labels (by silver count, descending) and skip reasons."""
    man = manifest()
    sil = collections.defaultdict(list)
    for r in silver_rows():
        sil[r["video_id"]].append(r)
    train = [v for v, r in man.items() if r["kind"] == "tutorial" and r["status"] == "features"
             and r["split"] in TRAIN_SPLITS and sil.get(v)]
    skipped, ok = {}, []
    for v in train:
        why = nonstandard_reason(v, sil)
        if why:
            skipped[v] = why
        else:
            ok.append(v)
    ok.sort(key=lambda v: (-len(sil[v]), v))
    return ok, skipped


def video_path(vid: str) -> Path | None:
    for ext in ("mp4", "webm", "mkv"):
        p = VIDEO / f"{vid}.{ext}"
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------ notes

def select_notes(vid: str, cap: int, seed: int, max_time: float) -> tuple[list[dict], dict]:
    rows = []
    with open(ROOT / "data/notes" / f"{vid}.csv") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            rows.append((float(r[0]), float(r[1]), int(r[2]), float(r[3])))
    stats = {"notes_total": len(rows)}
    if not rows:
        return [], stats
    med = statistics.median(v for *_, v in rows)
    cand = [r for r in rows if r[1] - r[0] >= MIN_DUR and r[3] >= med
            and len(tsm.valid_strings(r[2], "standard", 0)) >= 2
            and r[0] + FRAME_OFFSETS[-1][1] < max_time - 0.1 and r[0] - tsm.PRE_S >= 0]
    stats["notes_quality"] = len(cand)
    cand.sort(key=lambda r: (r[0], -r[3], r[2]))
    sel, last = [], -1e9
    for r in cand:
        if r[0] - last >= MIN_GAP:
            sel.append(r)
            last = r[0]
    stats["notes_spaced"] = len(sel)
    if len(sel) > cap:
        sel = sorted(random.Random(f"dense:{seed}:{vid}").sample(sel, cap))
    stats["notes_selected"] = len(sel)
    stats["velocity_median"] = med
    return [{"time": round(s, 4), "duration": round(e - s, 4), "midi": m, "velocity": v} for s, e, m, v in sel], stats


def options_for(midi: int) -> dict:
    vs = tsm.valid_strings(midi, "standard", 0)
    return {LETTERS[j]: {"string": s, "fret": midi - tsm.OPEN["standard"][s]} for j, s in enumerate(sorted(vs))}


def duration_of(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def grab(video: Path, t: float, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    tmp = path.with_name(path.stem + ".tmp.jpg")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video),
                    "-frames:v", "1", "-q:v", "2", str(tmp)], check=True)
    os.replace(tmp, path)


# ------------------------------------------------------------------ labeling

def label_lesson(vid: str, a) -> dict:
    import video_position_bench as vpb
    from tutortab import video_position as vp

    vid_path = video_path(vid)
    dur = duration_of(vid_path)
    notes, stats = select_notes(vid, a.cap, a.seed, dur)
    fdir = FRAMES / vid
    fdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs, rows = [], []
    for i, n in enumerate(notes):
        tid = f"{vid}_n{i:04d}"
        imgs = []
        for tag, dt in FRAME_OFFSETS:
            p = fdir / f"n{i:04d}_{tag}.jpg"
            jobs.append((n["time"] + dt, p))
            imgs.append(str(p.relative_to(ROOT)))
        rows.append(({"task_id": tid, "images": imgs, "options": options_for(n["midi"])},
                     {"task_id": tid, "video_id": vid}))
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: grab(vid_path, j[0], j[1]), jobs))
    t1 = time.time()
    paths = [p for t, _ in rows for p in t["images"]]
    analysed, _ = vpb.analyse_all(paths, a.workers)
    t2 = time.time()
    preds, info, _ = vpb.predict(rows, analysed)
    out_rows = []
    for n, (t, _), p in zip(notes, rows, preds):
        assert p["task_id"] == t["task_id"]
        conf = vp.confidence(p["feats"]) if p["choice"] != "X" else 0.0
        o = t["options"].get(p["choice"])
        out_rows.append({"video_id": vid, "time": n["time"], "midi": n["midi"],
                         "string": o["string"] if o else None, "fret": o["fret"] if o else None,
                         "confidence": round(conf, 4), "keep": bool(o is not None and conf >= vp.CONF_THRESHOLD),
                         "choice": p["choice"], "n_options": len(t["options"]),
                         "duration": n["duration"], "velocity": n["velocity"]})
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f".{vid}.jsonl.tmp"
    with open(tmp, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, OUT / f"{vid}.jsonl")
    shutil.rmtree(fdir, ignore_errors=True)
    kept = sum(r["keep"] for r in out_rows)
    summ = {"video_id": vid, **stats, "covered": sum(r["choice"] != "X" for r in out_rows), "kept": kept,
            "lesson_support": info.get(vid, {}).get("support"), "frames_s": round(t1 - t0), "analyse_s": round(t2 - t1)}
    with open(OUT / "_summary.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")
    return summ


def cmd_label(a) -> None:
    ok, _ = plan()
    eligible = set(ok)
    while True:
        todo = a.ids or ok
        bad = [v for v in todo if v not in eligible]
        if bad:
            sys.exit(f"not eligible (test lesson, capo/tuning skip, or no silver): {bad}")
        pending = [v for v in todo if video_path(v) and not (OUT / f"{v}.jsonl").exists()]
        for v in pending:
            log(f"label {v} start")
            s = label_lesson(v, a)
            log(f"label {v} done: selected {s['notes_selected']} covered {s['covered']} kept {s['kept']} "
                f"(frames {s['frames_s']} s, analysis {s['analyse_s']} s)")
        if not a.follow:
            break
        if Path(a.follow).exists() and not [v for v in todo if video_path(v) and not (OUT / f"{v}.jsonl").exists()]:
            log("follow: downloads finished and every lesson with video is labeled")
            break
        if not pending:
            time.sleep(30)
    have = [v for v in (a.ids or ok) if (OUT / f"{v}.jsonl").exists()]
    log(f"labeled lessons: {len(have)}")


# ------------------------------------------------------------------ download

def cmd_download(a) -> None:
    ok, _ = plan()
    fail_path = OUT / "download_failures.jsonl"
    failed = set()
    if fail_path.exists():
        failed = {json.loads(l)["video_id"] for l in fail_path.read_text().splitlines() if l.strip()}
    todo = [v for v in ok if not video_path(v) and v not in failed]
    log(f"download: {len(ok)} eligible, {len(ok) - len(todo) - len(failed & set(ok))} have video, "
        f"{len(failed & set(ok))} recorded failures, {len(todo)} to fetch")
    consecutive = 0
    for i, v in enumerate(todo, 1):
        err = ""
        for attempt in (1, 2):
            cmd = [YTDLP, "--remote-components", "ejs:github", "-f", "bestvideo[height<=720][ext=mp4]/best[height<=720]",
                   "-o", "data/video/%(id)s.%(ext)s", "--no-progress", "--", f"https://www.youtube.com/watch?v={v}"]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if p.returncode == 0 and video_path(v):
                break
            err = (p.stderr or p.stdout).strip().splitlines()[-3:]
            log(f"download {v} attempt {attempt} failed rc={p.returncode}: {' | '.join(err)}")
            time.sleep(5)
        if video_path(v):
            consecutive = 0
            log(f"download {i}/{len(todo)} {v} ok ({video_path(v).stat().st_size / 1e6:.0f} MB)")
        else:
            consecutive += 1
            OUT.mkdir(parents=True, exist_ok=True)
            with open(fail_path, "a") as f:
                f.write(json.dumps({"video_id": v, "error": err, "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
            if consecutive >= 5:
                log("download: 5 consecutive failures, stopping downloads")
                break
        time.sleep(a.pause)
    if a.done_marker:
        Path(a.done_marker).parent.mkdir(parents=True, exist_ok=True)
        Path(a.done_marker).write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log("download: finished")


# ------------------------------------------------------------------ plan / sanity

def cmd_plan(a) -> None:
    ok, skipped = plan()
    sil = collections.Counter(r["video_id"] for r in silver_rows())
    print(f"eligible training lessons with silver labels: {len(ok)} ({sum(sil[v] for v in ok)} silver rows)")
    print(f"  with video: {sum(1 for v in ok if video_path(v))}; labeled: {sum(1 for v in ok if (OUT / f'{v}.jsonl').exists())}")
    print(f"skipped for capo / non-standard tuning: {len(skipped)} lessons ({sum(sil[v] for v in skipped)} silver rows)")
    reasons = collections.Counter(w.split()[0] for w in skipped.values())
    print("  by first reason:", dict(reasons))
    if a.verbose:
        for v, w in skipped.items():
            print("  ", v, w)


def load_labels(vid: str) -> list[dict]:
    return [json.loads(l) for l in open(OUT / f"{vid}.jsonl") if l.strip()]


def sanity(ids: list[str]) -> dict:
    sil = collections.defaultdict(list)
    for r in silver_rows():
        sil[r["video_id"]].append(r)
    per, agree_k, n_k, agree_all, n_all = {}, 0, 0, 0, 0
    dist_kept, dist_sil = collections.Counter(), collections.Counter()
    for v in ids:
        lab = load_labels(v)
        k = [r for r in lab if r["keep"]]
        m_k = m_kr = m_a = m_ar = 0
        for s in sil[v]:
            near = [r for r in lab if r["midi"] == s["midi"] and abs(r["time"] - s["time"]) <= 0.3 and r["string"] is not None]
            if not near:
                continue
            r = min(near, key=lambda r: abs(r["time"] - s["time"]))
            m_a += 1
            m_ar += r["string"] == s["string"]
            if r["keep"]:
                m_k += 1
                m_kr += r["string"] == s["string"]
        agree_k += m_kr; n_k += m_k; agree_all += m_ar; n_all += m_a
        dist_kept.update(r["string"] for r in k)
        dist_sil.update(s["string"] for s in sil[v])
        per[v] = {"notes": len(lab), "covered": sum(r["choice"] != "X" for r in lab), "kept": len(k),
                  "silver": len(sil[v]), "matched_kept": m_k, "agree_kept": m_kr, "matched_any": m_a, "agree_any": m_ar}
    def share(c):
        t = sum(c.values()) or 1
        return {str(s): round(c[s] / t, 3) for s in range(1, 7)}
    return {"lessons": ids, "per_lesson": per,
            "kept_agreement_with_silver": {"k": agree_k, "n": n_k, "acc": round(agree_k / n_k, 3) if n_k else None},
            "all_covered_agreement_with_silver": {"k": agree_all, "n": n_all, "acc": round(agree_all / n_all, 3) if n_all else None},
            "string_share_kept": share(dist_kept), "string_share_silver": share(dist_sil),
            "n_kept": sum(dist_kept.values()), "n_silver": sum(dist_sil.values())}


def cmd_sanity(a) -> None:
    ok, _ = plan()
    ids = a.ids or [v for v in ok if (OUT / f"{v}.jsonl").exists()]
    res = sanity(ids)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "label", "download", "sanity"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--cap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--follow", help="label: keep waiting for new videos until this marker file exists")
    ap.add_argument("--done-marker", help="download: write this file when finished")
    ap.add_argument("--pause", type=float, default=4.0, help="download: seconds between videos")
    ap.add_argument("--out", help="sanity: also write the result here")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    {"plan": cmd_plan, "label": cmd_label, "download": cmd_download, "sanity": cmd_sanity}[a.cmd](a)


if __name__ == "__main__":
    main()
