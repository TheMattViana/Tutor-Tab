"""Separation front end for the note detector (round 6): mix vs guitar_stem vs guitar_plus_other -> results/separation-frontend.json.

    PYTHONPATH=src .venv/bin/python scripts/separation_frontend.py separate            # stems for the 13 dev lessons + Layla, timed
    PYTHONPATH=src .venv/bin/python scripts/separation_frontend.py sweep [--shard i/n] # r6 onset x lead per input (resumable)
    PYTHONPATH=src .venv/bin/python scripts/separation_frontend.py decide              # fixed rule -> results (+ config)
    PYTHONPATH=src .venv/bin/python scripts/separation_frontend.py layla               # after the freeze: Layla, r6 and Basic Pitch per input

Dev set, references, scoring, sweep grid, lead-threshold shortcut and per-input selection rule are those of
scripts/operating_point_round6.py (13 grade-A/B dev lessons, offset-corrected screen-tab references, end to end exact
string+fret +-50 ms, mean over lessons; per input the r6 onset threshold and lead_conf_thr re-chosen by: highest mean F1,
ties within .005 -> higher recall). The "mix" rows are that script's cached sweep.
Decision rule (fixed by the coordinator before the run): a separated input becomes the default if its best mean F1 is
not more than .005 below the mix's best; if both qualify, the higher mean F1. Only the note detector gets the stem.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import operating_point_round6 as op  # noqa: E402
from tutortab import arrange as ar  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

INPUTS = ("guitar_stem", "guitar_plus_other")
CACHE = tx.CACHE / "separation_frontend"
RES = ROOT / "results/separation-frontend.json"
LAYLA = "Q_L-0Ryhmic"


def minutes(audio):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(audio)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0) / 60


def cmd_separate():
    lessons, _ = op.devset()
    ids = [L["id"] for L in lessons] + [LAYLA]
    CACHE.mkdir(parents=True, exist_ok=True)
    tf = CACHE / "timing.json"
    timing = json.loads(tf.read_text()) if tf.exists() else {}
    cfg = tx.load_config()
    for vid in ids:
        audio = op.find(vid, op.AUDIO_DIRS, tx.AUDIO_EXT)
        sha = tx.sha256_file(audio)[:16]
        t = time.time()
        _, info = tx.detector_input_audio(audio, sha, dict(cfg, detector_input="guitar_stem"))
        sec = time.time() - t
        tx.detector_input_audio(audio, sha, dict(cfg, detector_input="guitar_plus_other"))
        if not info.get("cached"):
            timing[vid] = {"audio_min": round(minutes(audio), 2), "separation_s": round(sec, 1)}
            tf.write_text(json.dumps(timing, indent=1))
        print(vid, "cached" if info.get("cached") else f"{sec:.0f} s", flush=True)


def tag(inp, on):
    return f"r6+{inp}@{on:g}"


def run_sweep(shard=None):
    from tutortab import meter
    lessons, _ = op.devset()
    if shard:
        i, n = map(int, shard.split("/"))
        lessons = [L for k, L in enumerate(sorted(lessons, key=lambda L: -op.lesson_minutes(L["id"]))) if k % n == i]
    print("lessons", [L["id"] for L in lessons], flush=True)
    role, shape, prm = ar.load_models(ROOT / "models/arrange")
    memo = op.memo_string_features()     # the string CNN reads the mix in every case, so features are shared across inputs
    cm = tx.ChordModel(tx.load_config())
    dec = cm.decode_params()
    CACHE.mkdir(parents=True, exist_ok=True)
    for li, L in enumerate(lessons):
        vid = L["id"]
        todo = [(inp, on) for inp in INPUTS for on in op.ONSETS if not (CACHE / f"{tag(inp, on)}.{vid}.json").exists()]
        if not todo:
            continue
        memo.clear()
        ref = op.reference(vid)[0]
        audio = op.find(vid, op.AUDIO_DIRS, tx.AUDIO_EXT)
        key = f"{vid}-{tx.sha256_file(audio)[:16]}"
        for si, (inp, on) in enumerate(todo):
            cfg = dict(op.cfg_for("r6", on), detector_input=inp, chords="none")
            base_p = {k: v for k, v in prm.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on")} | \
                {k: v for k, v in ((prm.get("by_detector") or {}).get("listening_model", {})).items() if k != "dev_f1"}
            res = tx.transcribe(str(audio), cfg)
            z = np.load(tx.CACHE / "beats" / f"{key}.npz")
            dact = meter.downbeat_activation(res["beats"], z["downbeat"])
            post = cm.posteriors(audio, key)
            extra = cm.template_frames(audio, key, float(dec["params"].get("tmpl_beta", 20.0))) if dec["params"].get("w_fuse", 0) > 0 else None
            kw = dict(role=role, shape=shape, chord_params=dec["params"], prior=tx.state_prior(dec.get("transitions")),
                      meter_params=cm.meter_params(), extra=extra)
            by_lead = op.lead_sweep(res, dact, post, base_p, kw, op.LEADS, check=(li == 0 and si == 0))
            row = {"raw": op.counts(ref, res["raw_notes"]), "duration": res["duration"],
                   "by_lead": {str(k): op.counts(ref, v) for k, v in by_lead.items()}, "timing_s": res["pipeline"]["timing_s"]}
            (CACHE / f"{tag(inp, on)}.{vid}.json").write_text(json.dumps(row))
            b = row["by_lead"]["0.0"]
            print(tag(inp, on), vid, "e2e", b[0], b[1], "in-spans", b[3], "notes", b[8], flush=True)


def per_lesson_rows(fmt, vids):
    """{(onset, lead): [per-lesson counts]} for one input; fmt(on) -> cache file prefix."""
    grid = {}
    for on in op.ONSETS:
        rows = [json.loads((fmt(on).parent / f"{fmt(on).name}.{v}.json").read_text()) for v in vids]
        for lead in rows[0]["by_lead"]:
            grid[(on, float(lead))] = ([r["by_lead"][lead] for r in rows], [r["duration"] for r in rows])
    return grid


def cmd_decide(write_config=True):
    lessons, skipped = op.devset()
    vids = [L["id"] for L in lessons]
    n = len(vids)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(2000)]
    sources = {"mix": lambda on: op.CACHE / f"r6@{on:g}", **{inp: (lambda on, inp=inp: CACHE / tag(inp, on)) for inp in INPUTS}}
    out = {"what": __doc__.split("\n\n")[0].strip(), "rule": "per input: highest mean-over-lessons end-to-end F1 over onset x "
           "lead (ties within .005 -> higher recall); a separated input is adopted if its best is >= mix best - .005 "
           "(both qualify: the higher mean F1)", "dev_lessons": [{k: L[k] for k in ("id", "group", "channel", "grade")} for L in lessons],
           "inputs": {}, "curves": {}, "per_lesson": {}, "paired_vs_mix": {}}
    mats = {}
    for inp, fmt in sources.items():
        grid = per_lesson_rows(fmt, vids)
        table = {}
        for (on, lead), (per, dur) in grid.items():
            name = f"{inp}@{on:g}|lead{lead}"
            table[name], mats[name] = op.summary(per, dur, draws)
        pick, best, near = op.choose(table)
        out["inputs"][inp] = {"setting": pick, "best_mean_f1": best, "within_005": near, **table[pick]}
        out["curves"][inp] = {str(on): max(table[k]["mean_f1"] for k in table if k.startswith(f"{inp}@{on:g}|")) for on in op.ONSETS}
    mix = out["inputs"]["mix"]
    for inp in INPUTS:
        a, b = out["inputs"][inp]["setting"], mix["setting"]
        d = mats[a] - mats[b]
        bs = np.array([d[x].mean(0) for x in draws])
        out["paired_vs_mix"][inp] = {m: {"diff": round(float(d[:, i].mean()), 4),
                                         "ci95": [round(float(np.percentile(bs[:, i], 2.5)), 4), round(float(np.percentile(bs[:, i], 97.5)), 4)]}
                                     for i, m in enumerate(("recall", "precision", "f1"))}
        out["per_lesson"][inp] = {v: {"f1_diff": round(float(d[k, 2]), 4), "recall_diff": round(float(d[k, 0]), 4),
                                      "precision_diff": round(float(d[k, 1]), 4), "f1_mix": round(float(mats[b][k, 2]), 4)}
                                  for k, v in enumerate(vids)}
    ok = [inp for inp in INPUTS if out["inputs"][inp]["best_mean_f1"] >= mix["best_mean_f1"] - 0.005]
    chosen = max(ok, key=lambda i: out["inputs"][i]["best_mean_f1"]) if ok else "mix"
    c = out["inputs"][chosen]
    on, lead = float(c["setting"].split("@")[1].split("|")[0]), float(c["setting"].split("|lead")[1])
    out["decision"] = {"detector_input": chosen, "qualifying": ok, "onset_thr": on, "lead_conf_thr": lead,
                       "mix_best": mix["best_mean_f1"], "chosen_best": c["best_mean_f1"]}
    old = json.loads(RES.read_text()) if RES.exists() else {}
    out.update({k: v for k, v in old.items() if k in ("separate_timing", "layla", "samples", "chords")})
    RES.write_text(json.dumps(out, indent=1))
    for inp, v in out["inputs"].items():
        print(inp, v["setting"], "F1", v["mean_f1"], v["mean_f1_ci95"], "R", v["mean_recall"], "P", v["mean_precision"], "nps", v["notes_per_s"])
    print("curves", json.dumps(out["curves"]))
    print("paired", json.dumps(out["paired_vs_mix"]))
    print("decision", out["decision"])
    if write_config:
        cp = ROOT / "config/transcribe.json"
        cfg = json.loads(cp.read_text())
        cfg["detector_input"] = chosen
        opn = cfg["listening_model_operating_points"]["r6"]
        if (opn["onset_thr"], opn["lead_conf_thr"]) != (on, lead):
            opn.update({"onset_thr": on, "lead_conf_thr": lead,
                        "rule": opn["rule"] + f" Round 6 separation front end: re-chosen with detector_input={chosen} by the same rule "
                                              f"(scripts/separation_frontend.py), mean F1 {c['mean_f1']}."})
        cp.write_text(json.dumps(cfg, indent=1) + "\n")
        print("config detector_input =", chosen, "r6 point", cfg["listening_model_operating_points"]["r6"])


def cmd_layla():
    """Layla (test, report only, after the freeze): r6 (at each input's own dev-chosen point) and Basic Pitch on each input.
    Builds go to outputs/cache/separation_frontend/layla/<input>/ (the app's own sample files are rebuilt separately)."""
    import detector_round6 as d6
    import model_app_eval as mae
    res = json.loads(RES.read_text())
    audio = op.find(LAYLA, op.AUDIO_DIRS, tx.AUDIO_EXT)
    out = {}
    for inp in ("mix",) + INPUTS:
        s = res["inputs"][inp]["setting"]
        on, lead = float(s.split("@")[1].split("|")[0]), float(s.split("|lead")[1])
        for det in ("r6", "basic_pitch"):
            if det == "r6":
                cfg = tx.load_config(detector="listening_model", listening_thr={"onset_thr": on, "frame_thr": op.FRAME, "lead_conf_thr": lead})
            else:
                cfg = tx.load_config(detector="basic_pitch")
            cfg["detector_input"] = inp
            t = tx.transcribe(str(audio), cfg)
            lk = mae.layla(t)["lesson_licks_sparse"]
            ph = d6.phrase_precision(t["notes"])["50ms"]
            out[f"{det}|{inp}"] = {"setting": s if det == "r6" else "library defaults, lead .5",
                                   "note_recall_50ms": lk["note_recall_50ms"], "precision_in_lick_phrases_50ms": ph["precision_in_phrases"],
                                   "f1_in_lick_phrases_50ms": ph["f1"], "end_to_end_exact_string_fret": lk["end_to_end_recall"],
                                   "notes_per_s": round(len(t["notes"]) / float(t["duration"]), 3)}
            v = out[f"{det}|{inp}"]
            print(det, inp, "R", v["note_recall_50ms"]["p"], "P", v["precision_in_lick_phrases_50ms"].get("p"), "F1", v["f1_in_lick_phrases_50ms"],
                  "e2e", v["end_to_end_exact_string_fret"]["p"], v["end_to_end_exact_string_fret"]["ci95"], "nps", v["notes_per_s"], flush=True)
    res["layla"] = out
    RES.write_text(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("separate", "sweep", "decide", "layla"))
    ap.add_argument("--shard")
    ap.add_argument("--no-config", action="store_true")
    a = ap.parse_args(argv)
    {"separate": cmd_separate, "sweep": lambda: run_sweep(a.shard), "decide": lambda: cmd_decide(not a.no_config),
     "layla": cmd_layla}[a.cmd]()


if __name__ == "__main__":
    main()
