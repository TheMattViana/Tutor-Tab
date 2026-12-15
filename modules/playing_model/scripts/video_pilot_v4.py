"""Video filter v4: does a video check filter out WRONG extractions made by our system?

v3 asked video to pick the position of a reference event. v4 runs the same task on the system's own
output (fewshot_ctx, grounded by audio): options are every position of the CLAIMED pitch, and "video
agrees" means the labeler picked the claimed position. Each system event is labeled against the
Opus reference with the pairing in `tutortab.evaluate.pair`:
  sys_correct         paired with a reference event of the same string and fret
  sys_wrong_position  paired with a reference event, but string or fret differ
  sys_unmatched       no reference counterpart (spurious)
All non-correct events are kept; correct events are subsampled, and the sampling weights are stored
in the key so `score` can report numbers at the true class proportions.

  PYTHONPATH=src python scripts/video_pilot_v4.py build   # tasks_v4.jsonl, key_v4.jsonl, frames_v4/, parts_v4/
  PYTHONPATH=src python scripts/video_pilot_v4.py score   # predictions_v4/*.jsonl -> results/video-filter.json
"""
import collections, csv, json, math, pathlib, random, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from video_pilot_v3 import OPEN, LETTERS, positions, grab  # noqa: E402
from tutortab.evaluate import is_position, pair  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data/video_pilot"
SYSTEM = "fewshot_ctx"
TOTAL = 315
MAX_NONCORRECT = 200
PART = 21
CATS = ("sys_correct", "sys_wrong_position", "sys_unmatched")


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def build():
    rng = random.Random(4)
    pool, skipped, before = [], [], collections.Counter()
    missing = []
    for rf in sorted((ROOT / "annotations/reference").glob("*.jsonl")):
        v = rf.stem
        if not (ROOT / f"data/video/{v}.mp4").exists():
            continue
        sf = ROOT / f"outputs/grounding/{SYSTEM}/{v}.jsonl"
        if not sf.exists():
            missing.append(v)
            continue
        ref, sysev = load(rf), load(sf)
        # same pools as evaluate.evaluate(): position events, reference minus out_of_schema
        g_pos = [g for g in ref if is_position(g) and not g.get("out_of_schema")]
        p_pos = [p for p in sysev if is_position(p)]
        match = {p["event_id"]: g for g, p in pair(g_pos, p_pos)}
        notes = [(float(r["start_time_s"]), int(r["pitch_midi"])) for r in csv.DictReader(open(ROOT / f"data/notes/{v}.csv"))]
        for e in p_pos:
            ctx = e.get("context") or {}
            if e.get("string") is None or e.get("fret") is None:
                continue
            if ctx.get("capo") or ctx.get("tuning") not in (None, "standard"):
                continue
            midi = OPEN[e["string"]] + e["fret"]
            opts = positions(midi)
            if len(opts) < 2 or (e["string"], e["fret"]) not in opts:
                continue
            g = match.get(e["event_id"])
            if g is None:
                cat = "sys_unmatched"
            elif (g.get("string"), g.get("fret")) == (e["string"], e["fret"]):
                cat = "sys_correct"
            else:
                cat = "sys_wrong_position"
            before[(v, cat, "eligible")] += 1
            if e.get("played_time") is not None:
                t, src = float(e["played_time"]), "played_time"
            else:
                hits = sorted(t for t, m in notes if m == midi and e["utterance_start"] - 2 <= t <= e["utterance_end"] + 4)
                if not hits:
                    before[(v, cat, "no_time")] += 1
                    skipped.append({"video_id": v, "event_id": e["event_id"], "category": cat, "verified": e.get("verified")})
                    continue
                t, src = hits[0], "onset_fallback"
            row = {"video_id": v, "event_id": e["event_id"], "category": cat, "string": e["string"], "fret": e["fret"],
                   "midi": midi, "t": round(t, 3), "time_source": src, "verified": e.get("verified"),
                   "utterance_start": e["utterance_start"], "utterance_end": e["utterance_end"], "text": e.get("text"),
                   "ref_event_id": g["event_id"] if g else None,
                   "ref_string": g.get("string") if g else None, "ref_fret": g.get("fret") if g else None,
                   "ref_text": g.get("text") if g else None,
                   # reference names only one of string/fret: evaluate.py still counts this as wrong
                   "ref_partial": bool(g) and (g.get("string") is None or g.get("fret") is None)}
            pool.append(row)

    by_cat = {c: [r for r in pool if r["category"] == c] for c in CATS}
    noncorrect = by_cat["sys_wrong_position"] + by_cat["sys_unmatched"]
    nc_weight = 1.0
    if len(noncorrect) > MAX_NONCORRECT:
        print(f"NOTE: {len(noncorrect)} non-correct events > {MAX_NONCORRECT}; sampling down to {MAX_NONCORRECT}")
        nc_weight = len(noncorrect) / MAX_NONCORRECT
        noncorrect = rng.sample(noncorrect, MAX_NONCORRECT)
    n_correct = min(TOTAL - len(noncorrect), len(by_cat["sys_correct"]))
    # spread the correct sample across lessons: round-robin over shuffled per-lesson lists
    per_v = collections.defaultdict(list)
    for r in by_cat["sys_correct"]:
        per_v[r["video_id"]].append(r)
    for lst in per_v.values():
        rng.shuffle(lst)
    correct, vids = [], sorted(per_v)
    while len(correct) < n_correct:
        for v in vids:
            if per_v[v] and len(correct) < n_correct:
                correct.append(per_v[v].pop())
    c_weight = len(by_cat["sys_correct"]) / n_correct if n_correct else 0.0
    for r in correct:
        r["weight"] = round(c_weight, 6)
    for r in noncorrect:
        r["weight"] = round(nc_weight, 6)
    allt = correct + noncorrect
    rng.shuffle(allt)

    (P / "frames_v4").mkdir(parents=True, exist_ok=True)
    parts = P / "parts_v4"
    parts.mkdir(parents=True, exist_ok=True)
    for old in parts.glob("p*.jsonl"):
        old.unlink()
    task_lines = []
    with open(P / "key_v4.jsonl", "w") as fk:
        for i, r in enumerate(allt, 1):
            tid = f"w{i:04d}"
            imgs = []
            for tag, dt in (("a", 0.15), ("b", 0.6)):
                path = P / "frames_v4" / f"{tid}_{tag}.jpg"
                if not path.exists():
                    grab(r["video_id"], r["t"] + dt, path)
                imgs.append(str(path.relative_to(ROOT)))
            opts = positions(r["midi"])
            options = {LETTERS[j]: {"string": s, "fret": f} for j, (s, f) in enumerate(opts)}
            task_lines.append(json.dumps({"task_id": tid, "images": imgs, "options": options}))
            refpos = (r["ref_string"], r["ref_fret"])
            fk.write(json.dumps({"task_id": tid, **r, "n_options": len(opts),
                                 "claimed": LETTERS[opts.index((r["string"], r["fret"]))],
                                 "ref_letter": LETTERS[opts.index(refpos)] if refpos in opts else None,
                                 "lowest_fret": LETTERS[min(range(len(opts)), key=lambda j: opts[j][1])],
                                 "sampling": {"pool_correct": len(by_cat["sys_correct"]), "sampled_correct": n_correct,
                                              "pool_noncorrect": len(by_cat["sys_wrong_position"]) + len(by_cat["sys_unmatched"]),
                                              "sampled_noncorrect": len(noncorrect)}}) + "\n")
    (P / "tasks_v4.jsonl").write_text("\n".join(task_lines) + "\n")
    for k in range(0, len(task_lines), PART):
        (parts / f"p{k // PART:02d}.jsonl").write_text("\n".join(task_lines[k:k + PART]) + "\n")

    summary = {"pool": collections.Counter(r["category"] for r in pool),
               "pool_verified": collections.Counter(f'{r["category"]}|{r["verified"]}' for r in pool),
               "skipped_no_time": skipped, "missing_system_output": missing,
               "weights": {"sys_correct": c_weight, "noncorrect": nc_weight}}
    json.dump(summary, open(P / "build_v4.json", "w"), indent=1)
    if missing:
        print("MISSING system output for:", missing)
    print(f"{len(allt)} tasks, {math.ceil(len(task_lines) / PART)} part files; weights correct={c_weight:.3f} noncorrect={nc_weight:.3f}")
    print("per lesson: eligible (no_time skipped) -> pool -> selected")
    sel = collections.Counter((r["video_id"], r["category"]) for r in allt)
    pl = collections.Counter((r["video_id"], r["category"]) for r in pool)
    for v in sorted({r["video_id"] for r in pool} | {k[0] for k in before}):
        print(" ", v, {c: f"{before[(v, c, 'eligible')]} ({before[(v, c, 'no_time')]}) -> {pl[(v, c)]} -> {sel[(v, c)]}" for c in CATS})
    print("totals pool:", {c: len(by_cat[c]) for c in CATS}, "selected:", dict(collections.Counter(r["category"] for r in allt)))
    print("time source selected:", dict(collections.Counter(r["time_source"] for r in allt)),
          "pool:", dict(collections.Counter(r["time_source"] for r in pool)))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


def filter_stats(rows, flagged):
    """rows: key rows; flagged(r) -> True if the check rejects r. Wrong = not sys_correct."""
    out = {}
    for name, w in (("sample", lambda r: 1.0), ("reweighted", lambda r: r["weight"])):
        tp = sum(w(r) for r in rows if flagged(r) and r["category"] != "sys_correct")
        fp = sum(w(r) for r in rows if flagged(r) and r["category"] == "sys_correct")
        wrong = sum(w(r) for r in rows if r["category"] != "sys_correct")
        tot = sum(w(r) for r in rows)
        kept = tot - tp - fp
        kept_correct = sum(w(r) for r in rows if not flagged(r) and r["category"] == "sys_correct")
        rnd = lambda x: round(x, 3) if x is not None else None
        out[name] = {"flag_precision": rnd(tp / (tp + fp) if tp + fp else None),
                     "flag_recall": rnd(tp / wrong if wrong else None),
                     "kept_precision_before": rnd((tot - wrong) / tot if tot else None),
                     "kept_precision_after": rnd(kept_correct / kept if kept else None),
                     "kept_share": rnd(kept / tot if tot else None),
                     "flagged_wrong": rnd(tp), "flagged_correct": rnd(fp), "total": rnd(tot)}
        if name == "sample":
            out[name]["flag_precision_ci95"] = wilson(int(tp), int(tp + fp)) if tp + fp else None
            out[name]["flag_recall_ci95"] = wilson(int(tp), int(wrong)) if wrong else None
    return out


def score():
    key = {r["task_id"]: r for r in map(json.loads, open(P / "key_v4.jsonl"))}
    pred = {}
    for pf in sorted((P / "predictions_v4").glob("*.jsonl")):
        for r in load(pf):
            if r["task_id"] in pred:
                print("WARNING duplicate prediction", r["task_id"], "in", pf.name)
            pred[r["task_id"]] = r
    rows = [{**k, "choice": pred[t]["choice"], "confidence": pred[t].get("confidence")} for t, k in key.items() if t in pred]
    agree = lambda r: r["choice"] == r["claimed"]
    res = {"n_tasks": len(key), "n_predicted": len(rows), "unknown_task_ids": sorted(set(pred) - set(key))}
    res["agreement"] = {c: rate(sum(agree(r) for r in rows if r["category"] == c), sum(r["category"] == c for r in rows)) for c in CATS}
    res["agreement"]["chance_mean"] = round(sum(1 / r["n_options"] for r in rows) / len(rows), 3) if rows else None
    audio_rows = [r for r in rows if r["verified"] is not None]
    res["filters"] = {
        "video": filter_stats(rows, lambda r: not agree(r)),
        "audio": {**filter_stats(audio_rows, lambda r: not r["verified"]), "n_with_verified": len(audio_rows)},
        "audio_and_video": {**filter_stats(audio_rows, lambda r: not (agree(r) and r["verified"])), "n_with_verified": len(audio_rows)},
        "note": "wrong = not sys_correct; flagged = check rejects; reweighted uses key weight (pool/sample per class)",
    }
    wpos = [r for r in rows if r["category"] == "sys_wrong_position"]
    res["wrong_position_split"] = {
        "ref_partial (ref names only string or fret)": rate(sum(agree(r) for r in wpos if r["ref_partial"]), sum(r["ref_partial"] for r in wpos)),
        "ref_full (string and fret both differ-checkable)": rate(sum(agree(r) for r in wpos if not r["ref_partial"]), sum(not r["ref_partial"] for r in wpos))}
    strict = [r for r in rows if not (r["category"] == "sys_wrong_position" and r["ref_partial"])]
    res["filters_strict"] = {"note": "same as filters.video but dropping sys_wrong_position rows whose reference is partial",
                             "video": filter_stats(strict, lambda r: not agree(r))}
    # the audio check on the whole eligible pool, including events skipped for lack of a frame time
    bs = json.load(open(P / "build_v4.json"))
    pool_rows = [{"category": k.split("|")[0], "verified": k.split("|")[1] == "True", "weight": 1.0}
                 for k, n in bs["pool_verified"].items() for _ in range(n)]
    pool_rows += [{"category": r["category"], "verified": bool(r["verified"]), "weight": 1.0} for r in bs["skipped_no_time"]]
    res["audio_full_pool"] = {"note": "audio check over every eligible system event (no video), incl. those with no frame time",
                              **filter_stats(pool_rows, lambda r: not r["verified"])["sample"]}
    wp = [r for r in wpos if r["ref_letter"] is not None]
    res["wrong_position_picked_reference"] = rate(sum(r["choice"] == r["ref_letter"] for r in wp), len(wp))
    res["by_time_source"] = {s: {c: rate(sum(agree(r) for r in rows if r["category"] == c and r["time_source"] == s),
                                         sum(r["category"] == c and r["time_source"] == s for r in rows)) for c in CATS}
                             for s in sorted({r["time_source"] for r in rows})}
    print(json.dumps(res, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results/video-filter.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
