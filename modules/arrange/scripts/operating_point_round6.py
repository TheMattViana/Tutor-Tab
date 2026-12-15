"""Round 6: the listening model's pipeline operating point, chosen end to end on dev -> results/detector-round6-operating-point.json.

    PYTHONPATH=src .venv/bin/python scripts/operating_point_round6.py devset    # list the dev lessons (ids, channels, counts)
    PYTHONPATH=src .venv/bin/python scripts/operating_point_round6.py sweep     # resumable; cached per (setting, lesson)
    PYTHONPATH=src .venv/bin/python scripts/operating_point_round6.py select    # fixed rule -> results (+ the chosen point)

Dev set: the listening model's round-6 dev lessons (export r6 thresholds.json dev_ids: 18 printed-tab + 6 GZ2H), kept
when registry label_grade is A or B (../gta-data data/registry/videos.csv, label audit v2), label_usable = 1, dev in
../gta-data/data/eval/split_v2.json, labels and audio on disk, and the reader shift is >= 0 (a capo; a down-tuned
lesson has no correct standard-neck position, and the pipeline assumes standard tuning).
Reference per lesson: gta-data tutortab.label_fix rules (attacked tab notes, runs of >= 8 notes with gaps <= 2 s, GZ2H
conf >= .6 cursor/highlight timing, printed playhead timing, tied and 30 ms repeats dropped) with the audit-v2 time
offset of the reader meta file applied (label_fix.label_notes; checked note for note), string as written and absolute
fret = fret + reader shift (capo), pitch = open + absolute fret. Fully labelled spans = the runs. Scored at offset 0
(the references are offset-corrected) with tutortab.tab_eval: end to end = pitch + string + fret + onset +-50 ms,
precision inside the spans.

Sweep (everything else fixed: playing model, Beat This!, chord model c8-s1 @ .75, arrangement params in
models/arrange/params.json): detector onset threshold x the arrangement's lead_conf_thr, frame threshold fixed at .2.
r6 and r2-s0 decode cached network probabilities (transcribe.ListeningModel.probabilities); Basic Pitch at its
library setting with its own lead-confidence sweep.
Selection rule (fixed by the coordinator before the sweep): highest mean-over-lessons end-to-end F1; among settings
within .005 of the best, the higher mean recall. Intervals: lesson bootstrap (2000 draws, seed 0) of the mean.
Only aggregate counts are written, no reference notes.
"""
import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

ONSETS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95)
FRAME = 0.2
LEADS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95)
BP_LEADS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
RUNS = ("r6", "r2-s0")
CACHE = tx.CACHE / "operating_point_round6"
REGISTRY = GH / "gta-data/data/registry/videos.csv"
SPLIT_V2 = GH / "gta-data/data/eval/split_v2.json"
DEV_IDS = GH / "gta-listen/models/listening/export/r6/thresholds.json"
LABEL_DIRS = (GH / "gta-printed/data/screen_labels", GH / "gta-video/data/screen_labels")
AUDIO_DIRS = (GH / "gta-features/data/audio", ROOT / "data/audio")


def label_fix():
    """gta-data's tutortab.label_fix, loaded from its file (read only; not this repo's tutortab package)."""
    name = "gta_data_label_fix"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, GH / "gta-data/src/tutortab/label_fix.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def find(vid, dirs, exts):
    for d in dirs:
        for e in exts:
            p = d / f"{vid}{e}"
            if p.exists():
                return p
    return None


def devset():
    LF = label_fix()
    th = json.loads(DEV_IDS.read_text())
    ids = [(v, g) for g in ("three_kings", "gz2h") for v in th["dev_ids"][g]]
    reg = {r["video_id"]: r for r in csv.DictReader(open(REGISTRY))}
    v2 = json.loads(SPLIT_V2.read_text())
    dev, test = set(v2["dev"]), set(v2["test"])
    keep, skipped = [], []
    for vid, grp in ids:
        r = reg.get(vid) or {}
        why = None
        lab = find(vid, LABEL_DIRS, (".jsonl",))
        audio = find(vid, AUDIO_DIRS, tx.AUDIO_EXT)
        if r.get("label_grade") not in ("A", "B"):
            why = f"grade {r.get('label_grade') or 'none'}"
        elif str(r.get("label_usable")) != "1":
            why = "label_usable != 1"
        elif vid not in dev or vid in test:
            why = "not dev in split_v2"
        elif lab is None or audio is None:
            why = "labels or audio missing"
        else:
            _, shift, _ = LF.label_notes(lab, "gta-video" in str(lab))
            if shift is not None and shift < 0:
                why = f"reader shift {shift} (down-tuned)"
        row = {"id": vid, "group": grp, "channel": r.get("channel"), "grade": r.get("label_grade")}
        (skipped if why else keep).append({**row, **({"skipped": why} if why else {})})
    return keep, skipped


def reference(vid):
    """Offset-corrected reference tab (see module doc); asserted equal to label_fix.label_notes in time and pitch."""
    LF = label_fix()
    lab = find(vid, LABEL_DIRS, (".jsonl",))
    gz = "gta-video" in str(lab)
    canon, shift, base = LF.label_notes(lab, gz)
    rows = [json.loads(x) for x in lab.read_text().splitlines() if x.strip()]
    meta_f = lab.with_name(lab.name.replace(".jsonl", ".meta.json"))
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    tun = sorted((r for r in rows if r.get("kind") == "tuning"), key=lambda r: r["t"])

    def gz_shift(t):
        for r in tun:
            if r["t"] - 1e-6 <= t <= r.get("t_end", 1e9) + 1e-6:
                s = r.get("tab_shift")
                return int(s if s is not None else (r.get("speech_capo") or 0))
        return 0
    if gz:
        keep = lambda r: (r.get("conf") or 0) >= LF.GZ_MIN_CONF and r.get("timing_source") in LF.GZ_TIMING  # noqa: E731
        sh_of = gz_shift
    else:
        keep = lambda r: r.get("timing_source") == "playhead"  # noqa: E731
        sh_of = lambda t: int(shift or 0)  # noqa: E731
    out, last = [], {}
    for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
        s, f = r.get("string"), r.get("fret")
        if s is None or f is None or int(s) not in LF.OPEN_MIDI or r.get("technique") == "tied" or not keep(r):
            continue
        k = (int(s), int(f))
        if k in last and r["t"] - last[k] <= LF.DEDUPE_S:
            continue
        last[k] = r["t"]
        sh = sh_of(r["t"])
        out.append({"t": float(r["t"]), "string": int(s), "fret": int(f) + sh, "pitch": LF.OPEN_MIDI[int(s)] + int(f) + sh,
                    "label_pitch": LF.OPEN_MIDI[int(s)] + int(f) + (sh if gz else 0)})
    out.sort(key=lambda n: (n["t"], n["label_pitch"]))
    out = LF.in_runs(out)
    if meta.get("time_offset_s") or meta.get("time_drift_s_per_s"):
        for n in out:
            n["t"] = LF.audio_time(n["t"], meta)
    assert [(round(n["t"], 6), n["label_pitch"]) for n in out] == [(round(n["t"], 6), n["pitch"]) for n in canon], vid
    notes = [{"t": n["t"], "pitch": n["pitch"], "string": n["string"], "fret": n["fret"], "dur": None} for n in out]
    spans = te.runs_to_spans(sorted(n["t"] for n in notes), LF.RUN_GAP_S) if notes else []
    return te.make_tab(notes, video_id=vid, source="screen_labels(label_fix v2, offset-corrected)", full_spans=spans,
                       sparse=False, pitch_from_detector=False), {"gz": gz, "shift": shift, "time_offset_s": meta.get("time_offset_s")}


def counts(ref, notes, base=None):
    """tab_eval's end_to_end and note_detection (+-50 ms, offset 0) only: the same numbers as tab_eval.evaluate,
    without its chord and playability blocks (which dominate its run time on long lessons)."""
    pred = te.make_tab(notes, video_id=ref.get("video_id"), source="pipeline")
    e2e = te.end_to_end(ref, pred, 0.0, 0.05)
    r, p = e2e["recall"], e2e.get("precision") or {}
    nd = te.note_detection(ref, pred, 0.0, tols=(0.05,))["by_tol"]["50ms"]
    return [r.get("k", 0), r.get("n", 0), p.get("k", 0), p.get("n", 0),
            nd["recall"]["k"], nd["recall"]["n"], (nd.get("precision") or {}).get("k", 0), (nd.get("precision") or {}).get("n", 0),
            len(notes)]


def settings():
    for run in RUNS:
        for on in ONSETS:
            yield run, on
    yield "basic_pitch", None


def cfg_for(run, on):
    if run == "basic_pitch":
        return tx.load_config(detector="basic_pitch")
    return tx.load_config(detector="listening_model", listening_run=run, listening_thr={"onset_thr": on, "frame_thr": FRAME})


def tag(run, on):
    return run if on is None else f"{run}@{on:g}"


def memo_string_features():
    """The string CNN's per-note CQT features depend only on the note's 0.5 s audio clip, and they are ~93 % of the
    playing model's run time. Memoise them by the clip's bytes (exact), so the same onset at another threshold
    is not recomputed. Returns the memo (clear it per lesson)."""
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import hashlib
    import train_string_model as tsm
    memo = {}
    if not getattr(tsm.features, "_memo", None):
        orig = tsm.features

        def feats(clip):
            k = hashlib.blake2b(np.ascontiguousarray(clip).tobytes(), digest_size=16).digest()
            if k not in memo:
                memo[k] = orig(clip)
            return memo[k]
        feats._memo = memo
        tsm.features = feats
    return tsm.features._memo


def run_sweep(only=None, shard=None):
    from tutortab import meter
    lessons, skipped = devset()
    if shard:                       # "i/n": lessons split by duration so two processes take similar time
        i, n = map(int, shard.split("/"))
        lessons = [L for k, L in enumerate(sorted(lessons, key=lambda L: -lesson_minutes(L["id"]))) if k % n == i]
    print(f"dev lessons {len(lessons)} ({[L['id'] for L in lessons]}); skipped {len(skipped)}", flush=True)
    role, shape, prm = ar.load_models(ROOT / "models/arrange")
    CACHE.mkdir(parents=True, exist_ok=True)
    memo = memo_string_features()
    sets = [(r, o) for r, o in settings() if not only or r in only]
    cm = tx.ChordModel(tx.load_config())
    dec = cm.decode_params()
    for li, L in enumerate(lessons):
        vid = L["id"]
        todo = [(r, o) for r, o in sets if not (CACHE / f"{tag(r, o)}.{vid}.json").exists()]
        if not todo:
            continue
        memo.clear()
        ref = reference(vid)[0]
        audio = find(vid, AUDIO_DIRS, tx.AUDIO_EXT)
        key = f"{vid}-{tx.sha256_file(audio)[:16]}"
        for si, (run, on) in enumerate(todo):
            cfg = cfg_for(run, on)
            base_p = {k: v for k, v in prm.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on")} | \
                {k: v for k, v in ((prm.get("by_detector") or {}).get(cfg["detector"], {})).items() if k != "dev_f1"}
            leads = BP_LEADS if run == "basic_pitch" else LEADS
            res = tx.transcribe(str(audio), {**cfg, "chords": "none"})     # notes + beats; the arrangement is built below
            z = np.load(tx.CACHE / "beats" / f"{key}.npz")
            dact = meter.downbeat_activation(res["beats"], z["downbeat"])
            post = cm.posteriors(audio, key)
            extra = cm.template_frames(audio, key, float(dec["params"].get("tmpl_beta", 20.0))) if dec["params"].get("w_fuse", 0) > 0 else None
            row = {"raw": counts(ref, res["raw_notes"]), "duration": res["duration"], "by_lead": {},
                   "timing_s": res["pipeline"]["timing_s"]}
            kw = dict(role=role, shape=shape, chord_params=dec["params"], prior=tx.state_prior(dec.get("transitions")),
                      meter_params=cm.meter_params(), extra=extra)
            by_lead = lead_sweep(res, dact, post, base_p, kw, leads, check=(li == 0 and si < 2))
            for lead, notes in by_lead.items():
                row["by_lead"][str(lead)] = counts(ref, notes)
            (CACHE / f"{tag(run, on)}.{vid}.json").write_text(json.dumps(row))
            b = row["by_lead"].get(str(base_p.get("lead_conf_thr", 0.0)), row["raw"])
            print(tag(run, on), vid, "e2e k/n", b[0], b[1], "pred-in-spans", b[3], "notes", b[8],
                  "fingering s", res["pipeline"]["timing_s"].get("fingering"), flush=True)


def lesson_minutes(vid):
    import subprocess
    a = find(vid, AUDIO_DIRS, tx.AUDIO_EXT)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0) / 60


def lead_sweep(res, dact, post, base_p, kw, leads, check=False):
    """Arrangement notes for each lead_conf_thr from ONE arrangement build. lead_conf_thr is used only inside
    arrange.clean_lead on the lead bars (and shape-less rhythm bars with no_shape=keep); roles, chords, shapes and
    rhythm-bar notes do not depend on it. So the build runs once with clean_lead recorded, and each threshold
    re-runs clean_lead on the recorded bars. check=True also runs one real build per threshold set member .9 and
    asserts the notes are identical."""
    calls, orig = [], ar.clean_lead

    def rec(ns, beats, conf_thr=0.0, **k):
        out = orig(ns, beats, 0.0, **k)
        calls.append((ns, beats, k, None))
        return out
    ar.clean_lead = rec
    try:
        arr = ar.build(res["raw_notes"], res["beats"], dact, res["duration"], post, params={**base_p, "lead_conf_thr": 0.0}, **kw)
    finally:
        ar.clean_lead = orig
    lead_keys = set()
    for ns, beats, k, _ in calls:
        for n in orig(ns, beats, 0.0, **k):
            lead_keys.add((round(n["t"], 6), n["pitch"]))
    fixed =[n for n in arr["notes"] if (round(n["t"], 6), n["pitch"]) not in lead_keys]
    out = {}
    for lead in leads:
        ns = list(fixed)
        for c_ns, beats, k, _ in calls:
            ns += [dict(n) for n in orig(c_ns, beats, lead, **k)]
        out[lead] = sorted(ns, key=lambda n: (n["t"], n["pitch"]))
    if check:
        lead = 0.9 if 0.9 in leads else leads[len(leads) // 2]
        real = ar.build(res["raw_notes"], res["beats"], dact, res["duration"], post, params={**base_p, "lead_conf_thr": lead}, **kw)["notes"]
        key = lambda n: (round(n["t"], 6), n["pitch"], n["string"], n["fret"])  # noqa: E731
        assert sorted(map(key, real)) == sorted(map(key, out[lead])), "lead sweep shortcut differs from a real build"
    return out


# --------------------------------------------------------------------------- selection
def prf(c):
    R = c[0] / c[1] if c[1] else 0.0
    P = c[2] / c[3] if c[3] else 0.0
    return R, P, (2 * P * R / (P + R) if P + R else 0.0)


def load_grid():
    lessons, skipped = devset()
    vids = [L["id"] for L in lessons]
    grid = {}
    for run, on in settings():
        rows = []
        for vid in vids:
            f = CACHE / f"{tag(run, on)}.{vid}.json"
            if not f.exists():
                raise SystemExit(f"missing {f}: run `sweep` first")
            rows.append(json.loads(f.read_text()))
        for lead in rows[0]["by_lead"]:
            grid[(run, on, float(lead))] = {"per": [r["by_lead"][lead] for r in rows], "dur": [r["duration"] for r in rows]}
        grid[(run, on, "raw")] = {"per": [r["raw"] for r in rows], "dur": [r["duration"] for r in rows]}
    return lessons, skipped, grid


def summary(per, dur, draws):
    m = np.array([prf(c) for c in per])                 # per lesson R, P, F1
    mean = m.mean(0)
    bs = np.array([m[d].mean(0) for d in draws])
    pooled = prf([sum(c[i] for c in per) for i in range(4)])
    nd = prf([sum(c[i] for c in per) for i in range(4, 8)])
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
    return {"mean_recall": round(float(mean[0]), 4), "mean_recall_ci95": ci(bs[:, 0]),
            "mean_precision": round(float(mean[1]), 4), "mean_precision_ci95": ci(bs[:, 1]),
            "mean_f1": round(float(mean[2]), 4), "mean_f1_ci95": ci(bs[:, 2]),
            "pooled": {"recall": round(pooled[0], 4), "precision": round(pooled[1], 4), "f1": round(pooled[2], 4)},
            "note_detection_50ms_pooled": {"recall": round(nd[0], 4), "precision": round(nd[1], 4), "f1": round(nd[2], 4)},
            "notes_per_s": round(sum(c[8] for c in per) / sum(dur), 3)}, m


def choose(cands):
    """cands: {name: summary}. Highest mean F1; within .005 of it, the higher mean recall (then the higher F1)."""
    best = max(v["mean_f1"] for v in cands.values())
    near = [k for k, v in cands.items() if v["mean_f1"] >= best - 0.005]
    return max(near, key=lambda k: (cands[k]["mean_recall"], cands[k]["mean_f1"])), best, near


def select(write_config=True):
    lessons, skipped, grid = load_grid()
    n = len(lessons)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(2000)]
    table, mats = {}, {}
    for (run, on, lead), g in grid.items():
        name = f"{tag(run, on)}|lead{lead}" if lead != "raw" else f"{tag(run, on)}|raw"
        table[name], mats[name] = summary(g["per"], g["dur"], draws)
    out = {"what": __doc__.split("\n\n")[0].strip(), "rule": "highest mean-over-lessons end-to-end F1 (+-50 ms, exact string+fret, "
           "precision inside labelled spans, offset 0); among settings within .005 of the best, the higher mean recall",
           "dev_lessons": [{k: L[k] for k in ("id", "group", "channel", "grade")} for L in lessons], "skipped": skipped,
           "n_lessons": n, "channels": {}, "grid": table, "chosen": {}}
    for L in lessons:
        out["channels"][L["channel"]] = out["channels"].get(L["channel"], 0) + 1
    for run in RUNS + ("basic_pitch",):
        cands = {k: v for k, v in table.items() if k.split("|")[0].split("@")[0] == run and not k.endswith("|raw")}
        pick, best, near = choose(cands)
        on = None if run == "basic_pitch" else float(pick.split("|")[0].split("@")[1])
        lead = float(pick.split("|lead")[1])
        out["chosen"][run] = {"setting": pick, "onset_thr": on, "frame_thr": None if on is None else FRAME, "lead_conf_thr": lead,
                              "best_mean_f1": best, "within_005": near, **table[pick]}
    # the reference points: r6 as exported (.93, lead .9 from params) and r2-s0 / Basic Pitch at the shipped settings
    prm = json.loads((ROOT / "models/arrange/params.json").read_text())
    bd = prm.get("by_detector") or {}
    lm_lead, bp_lead = float(bd.get("listening_model", {}).get("lead_conf_thr", prm["lead_conf_thr"])), float(bd.get("basic_pitch", {}).get("lead_conf_thr", 0.5))
    out["shipped_before"] = {"r6@0.93": f"r6@0.93|lead{lm_lead}", "r2-s0@0.8": f"r2-s0@0.8|lead{lm_lead}", "basic_pitch": f"basic_pitch|lead{bp_lead}"}
    out["shipped_before_scores"] = {k: table.get(v) for k, v in out["shipped_before"].items()}
    paired = {}
    for a, b in ((out["chosen"]["r6"]["setting"], out["chosen"]["r2-s0"]["setting"]),
                 (out["chosen"]["r6"]["setting"], out["chosen"]["basic_pitch"]["setting"]),
                 (out["chosen"]["r6"]["setting"], out["shipped_before"]["r6@0.93"])):
        if a not in mats or b not in mats:
            continue
        d = mats[a] - mats[b]
        bs = np.array([d[x].mean(0) for x in draws])
        paired[f"{a} - {b}"] = {m: {"diff": round(float(d[:, i].mean()), 4),
                                    "ci95": [round(float(np.percentile(bs[:, i], 2.5)), 4), round(float(np.percentile(bs[:, i], 97.5)), 4)]}
                                for i, m in enumerate(("recall", "precision", "f1"))}
    out["paired"] = paired
    out["curves"] = {run: {str(on): {"best_lead": max((k for k in table if k.startswith(f"{tag(run, on)}|lead")), key=lambda k: table[k]["mean_f1"]).split("lead")[1],
                                     "mean_f1": max(table[k]["mean_f1"] for k in table if k.startswith(f"{tag(run, on)}|lead")),
                                     "mean_f1_at_lead0": table[f"{tag(run, on)}|lead0.0"]["mean_f1"],
                                     "mean_recall_at_best": table[max((k for k in table if k.startswith(f"{tag(run, on)}|lead")), key=lambda k: table[k]["mean_f1"])]["mean_recall"]}
                           for on in ONSETS} for run in RUNS}
    p = ROOT / "results/detector-round6-operating-point.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    out.update({k: v for k, v in old.items() if k in ("arrange_retune", "after")})
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)
    for run in RUNS:
        print(run, json.dumps(out["curves"][run]))
    for k, v in out["chosen"].items():
        print("chosen", k, v["setting"], "meanF1", v["mean_f1"], v["mean_f1_ci95"], "meanR", v["mean_recall"], "meanP", v["mean_precision"], "nps", v["notes_per_s"])
    for k, v in out["shipped_before_scores"].items():
        print("before", k, v and (v["mean_f1"], v["mean_recall"], v["mean_precision"]))
    print(json.dumps(paired, indent=1))
    if write_config:
        c = out["chosen"]["r6"]
        cp = ROOT / "config/transcribe.json"
        cfg = json.loads(cp.read_text())
        cfg["listening_model_operating_points"] = {"r6": {
            "onset_thr": c["onset_thr"], "frame_thr": c["frame_thr"], "lead_conf_thr": c["lead_conf_thr"],
            "rule": "round 6 (scripts/operating_point_round6.py): onset x lead_conf_thr swept end to end on " + str(n) +
                    " dev lessons (grade A/B, split_v2 dev); highest mean-over-lessons end-to-end F1, ties within .005 -> higher "
                    "recall; mean F1 " + str(c["mean_f1"]) + " " + str(c["mean_f1_ci95"]) +
                    ". Overrides the export's thresholds.json (onset .93) in this pipeline only; gta-listen is unchanged."}}
        cp.write_text(json.dumps(cfg, indent=1) + "\n")
        print("config: listening_model_operating_points.r6 =", cfg["listening_model_operating_points"]["r6"])


AFTER = {"r6_chosen": ROOT / "app/transcriptions/{id}.listening_model.json",
         "r6_export_0.93": ROOT / "outputs/cache/detector_compare/r6-export/{id}.listening_model.json",
         "r2-s0_best": ROOT / "outputs/cache/detector_compare/r2-s0-best/{id}.listening_model.json",
         "basic_pitch": ROOT / "app/transcriptions/{id}.basic_pitch.json"}


def after():
    """After the choice is frozen and the samples are rebuilt: Layla (test, report only) and notes per second."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import detector_round6 as d6
    import model_app_eval as mae
    samples = [x["id"] for x in json.loads((ROOT / "app/samples.json").read_text())["samples"]]
    res = {"what": "Layla (Q_L-0Ryhmic, test, report only; looked at only after the dev choice was frozen) and notes per "
                   "second in the six app samples, for the chosen r6 point vs r6 at its export point (.93, lead .9), r2-s0 at "
                   "its best dev point and Basic Pitch", "layla": {}, "notes_per_second": {}, "builds": {}}
    for var, pat in AFTER.items():
        t = json.loads(Path(str(pat).format(id=mae.LAYLA[0])).read_text())
        st = t["pipeline"]["stages"]
        res["builds"][var] = {"detector": {k: st["detector"].get(k) for k in ("name", "run", "weights_sha256", "onset_thr", "frame_thr", "version")},
                              "lead_conf_thr": ((st.get("arrangement") or {}).get("params") or {}).get("lead_conf_thr")}
        lk = mae.layla(t)["lesson_licks_sparse"]
        ph = d6.phrase_precision(t["notes"])["50ms"]
        res["layla"][var] = {"note_recall_50ms": lk["note_recall_50ms"], "precision_in_lick_phrases_50ms": ph["precision_in_phrases"],
                             "f1_in_lick_phrases_50ms": ph["f1"], "position_exact_on_matched": lk["position_exact_on_matched"],
                             "end_to_end_exact_string_fret": lk["end_to_end_recall"], "notes": len(t["notes"])}
    for vid in samples:
        row = {}
        for var, pat in AFTER.items():
            f = Path(str(pat).format(id=vid))
            if f.exists():
                t = json.loads(f.read_text())
                row[var] = {"notes": len(t["notes"]), "notes_per_s": round(len(t["notes"]) / float(t["duration"]), 3)}
        res["notes_per_second"][vid] = row
    p = ROOT / "results/detector-round6-operating-point.json"
    out = json.loads(p.read_text())
    out["after"] = res
    p.write_text(json.dumps(out, indent=1))
    for var, v in res["layla"].items():
        print("layla", var, "R", v["note_recall_50ms"]["p"], "P", v["precision_in_lick_phrases_50ms"].get("p"), "F1", v["f1_in_lick_phrases_50ms"],
              "e2e", v["end_to_end_exact_string_fret"]["p"], v["end_to_end_exact_string_fret"]["ci95"], res["builds"][var])
    for vid, r in res["notes_per_second"].items():
        print(vid, {k: x["notes_per_s"] for k, x in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("devset", "sweep", "select", "after"))
    ap.add_argument("--only", help="comma list of r6,r2-s0,basic_pitch")
    ap.add_argument("--no-config", action="store_true")
    ap.add_argument("--shard", help="i/n: this process takes every n-th lesson by duration (two processes: 0/2 and 1/2)")
    a = ap.parse_args(argv)
    if a.cmd == "devset":
        keep, skipped = devset()
        from collections import Counter
        print(len(keep), "kept", dict(Counter(L["channel"] for L in keep)))
        for L in keep:
            ref, info = reference(L["id"])
            print(" ", L["id"], L["channel"], L["grade"], len(ref["notes"]), "ref notes", info)
        print("skipped:", [(s["id"], s["skipped"]) for s in skipped])
    elif a.cmd == "sweep":
        run_sweep(a.only.split(",") if a.only else None, a.shard)
    elif a.cmd == "after":
        after()
    else:
        select(write_config=not a.no_config)


if __name__ == "__main__":
    main()
