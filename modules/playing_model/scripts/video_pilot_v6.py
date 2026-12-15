"""Video dense-labeling pilot v6: can video place notes the teacher plays WITHOUT naming them?

v3 tested video only at onsets inside a spoken mention's window (utterance_start - 2 s to
utterance_end + 4 s). Here frames come from onsets outside every such window, so no position is
being spoken. There is no ground truth for unspoken notes, so two groups are built:

  near  (proxy truth): a later onset of the same pitch as an explicit reference event E, in
        (utterance_end + 4 s, utterance_end + 25 s], outside the mention window of ANY reference
        event of that pitch. Proxy truth = E's position (the teacher likely repeats what was just
        explained). The gap from the mention is recorded.
  far   (no truth): random onsets at least 30 s from any reference event of the same pitch. Only
        answer shares (N = none fits, X = not visible) and confidence are compared.

Task format, frames and options follow v3 (`video_pilot_v3.py`, `labeler_brief.md`): opaque shuffled
ids, two 720p frames at onset + 0.15 s and + 0.6 s, options = every position of the pitch.

  python scripts/video_pilot_v6.py build   # tasks_v6.jsonl, key_v6.jsonl, parts_v6/, frames_v6/
  python scripts/video_pilot_v6.py score   # predictions_v6/*.jsonl -> results/video-dense.json
"""
import collections, csv, json, math, pathlib, random, statistics, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data/video_pilot"
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
MAX_FRET = 19
LETTERS = "ABCDEF"
SEED = 6
N_NEAR, N_FAR, PART_SIZE = 105, 63, 21
MIN_DUR, MIN_SEP = 0.12, 0.3
NEAR_LO, NEAR_HI, FAR_MIN = 4.0, 25.0, 30.0
MAX_PER_EVENT = 2


def positions(midi):
    return [(s, midi - OPEN[s]) for s in range(1, 7) if 0 <= midi - OPEN[s] <= MAX_FRET]


def grab(video, t, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(ROOT / f"data/video/{video}.mp4"),
                    "-frames:v", "1", "-q:v", "2", str(path)], check=True)


def duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(ROOT / f"data/video/{video}.mp4")], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def event_pitches(e):
    """Pitches a reference event with string and fret could refer to (capo-adjusted too, to be safe)."""
    if e.get("string") is None or e.get("fret") is None or e["string"] not in OPEN:
        return set()
    base = OPEN[e["string"]] + e["fret"]
    capo = (e.get("context") or {}).get("capo") or 0
    return {base, base + capo} if isinstance(capo, int) else {base}


def eligible(e):
    ctx = e.get("context") or {}
    return (e.get("string") is not None and e.get("fret") is not None and (e.get("reference") or {}).get("kind") == "explicit"
            and not ctx.get("capo") and ctx.get("tuning") in (None, "standard", "unknown"))


def load_lesson(v):
    notes = []
    for r in csv.DictReader(open(ROOT / f"data/notes/{v}.csv")):
        s, e = float(r["start_time_s"]), float(r["end_time_s"])
        notes.append({"t": s, "dur": e - s, "midi": int(r["pitch_midi"]), "vel": float(r["velocity"])})
    med = statistics.median(n["vel"] for n in notes)
    good = sorted((n for n in notes if n["dur"] >= MIN_DUR and n["vel"] >= med), key=lambda n: n["t"])
    events = [json.loads(l) for l in open(ROOT / f"annotations/reference/{v}.jsonl")]
    return notes, good, med, events


def round_robin(per_lesson, target, rng):
    """Take items lesson by lesson (shuffled lesson order each round) until target is reached."""
    queues = {v: list(items) for v, items in per_lesson.items() if items}
    out = []
    while len(out) < target and queues:
        order = sorted(queues)
        rng.shuffle(order)
        for v in order:
            if len(out) >= target:
                break
            out.append(queues[v].pop(0))
            if not queues[v]:
                del queues[v]
    return out


def build():
    rng = random.Random(SEED)
    stats = collections.Counter()
    near_by_lesson, far_by_lesson, dur_by_lesson = {}, {}, {}
    for rf in sorted((ROOT / "annotations/reference").glob("*.jsonl")):
        v = rf.stem
        if not (ROOT / f"data/video/{v}.mp4").exists():
            continue
        dur_by_lesson[v] = duration(v)
        notes, good, med, events = load_lesson(v)
        good = [n for n in good if n["t"] + 0.7 < dur_by_lesson[v] and len(positions(n["midi"])) >= 2]
        stats["notes_total"] += len(notes)
        stats["notes_quality_ok"] += len(good)
        # mention windows per pitch, over ALL reference events with string and fret
        windows = collections.defaultdict(list)
        for e in events:
            for p in event_pitches(e):
                windows[p].append((e["utterance_start"], e["utterance_end"]))

        def in_any_window(n):
            return any(us - 2 <= n["t"] <= ue + NEAR_LO for us, ue in windows[n["midi"]])

        # --- near group candidates
        elig = []
        for e in events:
            if not eligible(e):
                continue
            midi = OPEN[e["string"]] + e["fret"]
            if len(positions(midi)) < 2 or (e["string"], e["fret"]) not in positions(midi):
                continue
            elig.append((e, midi))
        stats["eligible_events"] += len(elig)
        per_event = []
        for e, midi in elig:
            lo, hi = e["utterance_end"] + NEAR_LO, e["utterance_end"] + NEAR_HI
            cands = [n for n in good if n["midi"] == midi and lo < n["t"] <= hi]
            stats["near_raw"] += len(cands)
            cands = [n for n in cands if not in_any_window(n)]
            stats["near_outside_windows"] += len(cands)
            # proxy conflict: another eligible event of the same pitch, different position, whose near window holds t
            clean = []
            for n in cands:
                rivals = {(o["string"], o["fret"]) for o, m in elig if m == midi and o["event_id"] != e["event_id"]
                          and o["utterance_end"] + NEAR_LO < n["t"] <= o["utterance_end"] + NEAR_HI}
                if rivals - {(e["string"], e["fret"])}:
                    stats["near_conflict_dropped"] += 1
                    continue
                clean.append(n)
            rng.shuffle(clean)
            if clean:
                per_event.append((e, midi, clean))
        stats["events_with_near_cand"] += len(per_event)
        rng.shuffle(per_event)
        # one list per lesson: events interleaved, up to MAX_PER_EVENT onsets each, deduped in time
        items = []
        for k in range(MAX_PER_EVENT):
            for e, midi, clean in per_event:
                if len(clean) > k:
                    n = clean[k]
                    items.append({"group": "near", "video_id": v, "time": n["t"], "midi": midi,
                                  "source_event_id": e["event_id"], "proxy": [e["string"], e["fret"]],
                                  "gap_s": round(n["t"] - e["utterance_end"], 3), "duration_s": round(n["dur"], 3),
                                  # other reference mentions (any pitch) starting between E and the onset
                                  "intervening": sum(o["event_id"] != e["event_id"] and e["utterance_end"] < o["utterance_start"] < n["t"]
                                                     for o in events),
                                  "velocity": n["vel"]})
        near_by_lesson[v] = items
        stats["near_candidates"] += len(items)
        # --- far group candidates
        far = []
        for n in good:
            if all(n["t"] < us - FAR_MIN or n["t"] > ue + FAR_MIN for us, ue in windows[n["midi"]]):
                far.append({"group": "far", "video_id": v, "time": n["t"], "midi": n["midi"],
                            "duration_s": round(n["dur"], 3), "velocity": n["vel"]})
        rng.shuffle(far)
        far_by_lesson[v] = far
        stats["far_candidates"] += len(far)

    # time dedup (0.3 s) applied as items are taken, across both groups, per lesson
    taken = collections.defaultdict(list)

    def dedup(per_lesson):
        out = {}
        for v, items in per_lesson.items():
            keep = []
            for it in items:
                if any(abs(it["time"] - u) < MIN_SEP for u in taken[v] + [k["time"] for k in keep]):
                    continue
                keep.append(it)
            out[v] = keep
        return out

    near_pool = dedup(near_by_lesson)
    near = round_robin(near_pool, N_NEAR, rng)
    for it in near:
        taken[it["video_id"]].append(it["time"])
    far_pool = dedup(far_by_lesson)
    far = round_robin(far_pool, N_FAR, rng)
    # each queue is 0.3 s-separated internally and from taken near items, so any prefix the round robin takes is too
    stats["near_after_dedup"] = sum(map(len, near_pool.values()))
    stats["far_after_dedup"] = sum(map(len, far_pool.values()))

    allt = near + far
    rng.shuffle(allt)
    (P / "frames_v6").mkdir(parents=True, exist_ok=True)
    (P / "parts_v6").mkdir(parents=True, exist_ok=True)
    for old in (P / "parts_v6").glob("p*.jsonl"):
        old.unlink()
    tasks = []
    with open(P / "tasks_v6.jsonl", "w") as ft, open(P / "key_v6.jsonl", "w") as fk:
        for i, r in enumerate(allt, 1):
            tid = f"d{i:04d}"
            imgs = []
            for tag, dt in (("a", 0.15), ("b", 0.6)):
                path = P / "frames_v6" / f"{tid}_{tag}.jpg"
                grab(r["video_id"], r["time"] + dt, path)
                imgs.append(str(path.relative_to(ROOT)))
            opts = positions(r["midi"])
            options = {LETTERS[j]: {"string": s, "fret": f} for j, (s, f) in enumerate(opts)}
            task = {"task_id": tid, "images": imgs, "options": options}
            tasks.append(task)
            ft.write(json.dumps(task) + "\n")
            key = {"task_id": tid, **{k: r[k] for k in ("group", "video_id", "time", "midi")}, "n_options": len(opts),
                   "lowest_fret": LETTERS[min(range(len(opts)), key=lambda j: opts[j][1])],
                   "duration_s": r["duration_s"], "velocity": r["velocity"]}
            if r["group"] == "near":
                key.update(answer=LETTERS[opts.index(tuple(r["proxy"]))], proxy=r["proxy"],
                           source_event_id=r["source_event_id"], gap_s=r["gap_s"], intervening=r["intervening"])
            fk.write(json.dumps(key) + "\n")
    for j in range(0, len(tasks), PART_SIZE):
        with open(P / "parts_v6" / f"p{j // PART_SIZE:02d}.jsonl", "w") as fp:
            for t in tasks[j:j + PART_SIZE]:
                fp.write(json.dumps(t) + "\n")
    gaps = [r["gap_s"] for r in near]
    summary = {"stats": dict(stats), "near": len(near), "far": len(far),
               "near_by_lesson": dict(sorted(collections.Counter(r["video_id"] for r in near).items())),
               "far_by_lesson": dict(sorted(collections.Counter(r["video_id"] for r in far).items())),
               "near_events_used": len({r["source_event_id"] for r in near}),
               "gap_buckets": {"4-10": sum(g <= 10 for g in gaps), "10-25": sum(g > 10 for g in gaps)},
               "gap_quantiles": [round(q, 1) for q in statistics.quantiles(gaps, n=4)] if len(gaps) > 3 else gaps,
               "parts": math.ceil(len(tasks) / PART_SIZE)}
    json.dump(summary, open(P / "build_v6.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def agree(ks, pred):
    n = len(ks)
    k = sum(pred[x["task_id"]]["choice"] == x["answer"] for x in ks)
    return {"n": n, "agree": k, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n),
            "chance": round(sum(1 / x["n_options"] for x in ks) / n, 3) if n else None,
            "lowest_fret_rule": round(sum(x["lowest_fret"] == x["answer"] for x in ks) / n, 3) if n else None}


def conf_shares(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    c = [float(r.get("confidence") or 0) for r in rows]
    return {"n": n, "share_N": round(sum(r["choice"] == "N" for r in rows) / n, 3),
            "share_X": round(sum(r["choice"] == "X" for r in rows) / n, 3),
            "mean_conf": round(sum(c) / n, 3), "share_conf>=0.5": round(sum(x >= 0.5 for x in c) / n, 3)}


def score():
    key = {r["task_id"]: r for r in map(json.loads, open(P / "key_v6.jsonl"))}
    out = {}
    v3key = {r["task_id"]: r for r in map(json.loads, open(P / "key_v3.jsonl"))}
    v3pred = [json.loads(l) for l in open(P / "predictions_v3/sonnet.jsonl")]
    out["v3_real_reference"] = conf_shares([p for p in v3pred if v3key.get(p["task_id"], {}).get("kind") == "real"])
    for pf in sorted((P / "predictions_v6").glob("*.jsonl")):
        pred = {}
        for line in open(pf):
            if line.strip():
                r = json.loads(line)
                pred[r["task_id"]] = r
        near = [k for k in key.values() if k["group"] == "near" and k["task_id"] in pred]
        res = {"near": agree(near, pred)}
        hi = [k for k in near if float(pred[k["task_id"]].get("confidence") or 0) >= 0.5]
        res["near"]["conf>=0.5"] = agree(hi, pred)
        res["near"]["by_gap"] = {"4-10s": agree([k for k in near if k["gap_s"] <= 10], pred),
                                 "10-25s": agree([k for k in near if k["gap_s"] > 10], pred)}
        res["near"]["by_intervening_mention"] = {"none": agree([k for k in near if k["intervening"] == 0], pred),
                                                 "some": agree([k for k in near if k["intervening"] > 0], pred)}
        res["near"]["by_lesson"] = {v: agree([k for k in near if k["video_id"] == v], pred)
                                    for v in sorted({k["video_id"] for k in near})}
        for g in ("near", "far"):
            res.setdefault("shares", {})[g] = conf_shares([pred[k["task_id"]] for k in key.values()
                                                            if k["group"] == g and k["task_id"] in pred])
        res["shares"]["v3_real"] = out["v3_real_reference"]
        res["missing_tasks"] = len(key) - sum(t in pred for t in key)
        out[pf.stem] = res
        print(pf.stem, json.dumps(res, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results/video-dense.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
