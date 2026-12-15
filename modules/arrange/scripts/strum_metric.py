"""Label-free strum metric (tutortab.strum_metric) for Kong detector presets on non-test original recordings.

    PYTHONPATH=src python scripts/strum_metric.py [--songs ID ...] [--prepare-only] [--device cpu]

Every recording is routed down the band path (Demucs htdemucs_6s guitar+other stem, tuning-normalised), each preset's
checkpoints are run once per recording (probabilities cached per checkpoint in outputs/cache/kong_probs; ensembles are
the mean of their members' probabilities, as KongDetector computes them), and notes are decoded at the preset's
operating point. Chord-bearing bars come from the chord model + meter + arrangement chord decoding exactly as in the
pipeline (tutortab.arrange.build), run with no detector notes so the bars are identical for every preset.

Only NON-TEST recordings are allowed (data/eval/split.json side dev/train; the script refuses test-side ids).

Besides the fixed frame thresholds 0.2 / 0.5, every preset is also measured at its own operating-point frame threshold
("op": the frame_thr it decodes notes with). Several checkpoints (mix_v1_s1, sep_v1_s0) have saturated frame
probabilities (> 0.5 nearly everywhere, hence operating points of 0.999 / 0.9999), so a shared 0.5 threshold measures
their calibration, not what they hear.
Selection rule (fixed before any test-side recording is looked at, written into results/strum-metric.json). First
version: frame diff at thr 0.5; then frame diff at each preset's operating point; both revised after the first 3
non-test recordings (dev gLlLc6WAijM, svzR5_UEMTs; train 2fLn9Z1G_LE; no test-side data involved) showed that frame
probabilities are not comparable across checkpoints (saturation, and coverage ~ non-chord coverage at any threshold
for the saturating ones). Final rule:
  primary = mean over recordings of note-level (chord-tone coverage - non-chord coverage) of the notes each preset
  decodes at its operating point, all chord-bearing bars (tutortab.strum_metric.note_coverage); highest primary wins;
  presets within 0.01 of the best count as tied and the tie goes to the one with fewer checkpoints (then the higher
  primary).
Output: results/strum-metric.json, results/strum-metric.md.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange  # noqa: E402
from tutortab import strum_metric as sm  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

AUDIO = ROOT.parent / "gta-features/data/audio"
CR = "../gta-cloud/outputs/cloud_results/{}/results/best_weights.pt"
# non-test originals with audio, dev first, then train by duration (shortest first)
SONGS = ["gLlLc6WAijM", "svzR5_UEMTs", "2fLn9Z1G_LE", "vRcUufCKwOo", "Ssz3IhhVvKk", "zVOuRQPPdoo", "pRbEJ32Bnts",
         "-DQdB7dTm1A", "ycLCPLQcuuE", "uSquiIVLhrQ", "4rYcyh2GOrk", "PDLFoKwTtk4"]
# preset -> checkpoints (cloud run names) + operating point; source says where the operating point comes from
PRESETS = {
    "sep_v2_s0": {"runs": ["sep_v2_bandmix_kong_s0"], "onset_thr": 0.15, "frame_thr": 0.7, "max_dur_s": 0.35,
                  "source": "config/transcribe.json kong_runs.sep_v2_s0 (current default)"},
    "mix_v1_kong_s0": {"runs": ["mix_v1_kong_s0"], "onset_thr": 0.2, "frame_thr": 0.97, "max_dur_s": None,
                       "source": "gta-cloud docs/reports/final-dev-summary.md, mix_v1_s0 frame-tuned 0.2/0.97"},
    "mix_v1_kong_s1": {"runs": ["mix_v1_kong_s1"], "onset_thr": 0.15, "frame_thr": 0.9999, "max_dur_s": 0.3,
                       "source": "config/transcribe.json kong_runs.mix_s1 (= final-dev-summary 0.15/0.9999, cap 0.3 s)"},
    "sep_v1_kong_s0": {"runs": ["sep_v1_kong_s0"], "onset_thr": 0.15, "frame_thr": 0.999, "max_dur_s": None,
                       "source": "config/transcribe.json kong_runs.sep_s0"},
    "ens_all3": {"runs": ["mix_v1_kong_s0", "mix_v1_kong_s1", "sep_v1_kong_s0"], "onset_thr": 0.175, "frame_thr": 0.99,
                 "max_dur_s": None, "source": "config/transcribe.json kong_runs.ens_all3"},
    "sep_v2_mun_s0": {"runs": ["sep_v2_bandmix_mun_kong_s0"], "onset_thr": 0.175, "frame_thr": 0.7, "max_dur_s": 0.3,
                      "source": "config/transcribe.json kong_runs.sep_v2_mun_s0 (dev E2E sweep, gta-cloud "
                                "results/kong-mun-dev.json)"},
    "sep_v2_mun_moises_s0": {"runs": ["sep_v2_bandmix_mun_moises_kong_s0"], "onset_thr": 0.175, "frame_thr": 0.7,
                             "max_dur_s": 0.3,
                             "source": "config/transcribe.json kong_runs.sep_v2_mun_moises_s0 (MoisesDB noisy-student "
                                       "retrain, op matching sep_v2_mun_s0)"},
}
CONFIG_NAME = {"sep_v2_s0": "sep_v2_s0", "mix_v1_kong_s0": None, "mix_v1_kong_s1": "mix_s1", "sep_v1_kong_s0": "sep_s0",
               "ens_all3": "ens_all3", "sep_v2_mun_s0": "sep_v2_mun_s0",
               "sep_v2_mun_moises_s0": "sep_v2_mun_moises_s0"}
THRS = (0.2, 0.5)
CONF_FLOOR = 0.3          # "confident" chord bars: chord-model mean posterior of the bar's chord span (over ~170 chord
                          # states; on dev svzR5_UEMTs the bar median is .25, 75th percentile .30; 0.6 was never reached)
RULE = ("primary = mean over recordings of note-level (chord-tone coverage - non-chord coverage) of the notes each preset "
        "decodes at its operating point, all chord-bearing bars; highest wins; within 0.01 of the best = tied -> fewer "
        "checkpoints, then higher primary (revised from frame diff at thr 0.5 / at op after 3 non-test recordings showed "
        "frame probabilities are not comparable across checkpoints; no test data seen)")


def sides():
    return {k: v.get("side") for k, v in json.loads((ROOT / "data/eval/split.json").read_text())["videos"].items()}


def final_test_running() -> bool:
    return subprocess.run(["pgrep", "-f", "run_final_test"], capture_output=True).returncode == 0


def chord_bars(vid, audio, key, cfg):
    """Bars with chord + confidence, as the pipeline decodes them, with no detector notes (identical for every preset)."""
    beats, downs, b_info = tx.beat_this(audio, key, cfg)
    dact = b_info.pop("_dact", None)
    duration = tx.audio_duration(audio)
    cm_stage = tx.ChordModel(cfg)
    post = cm_stage.posteriors(audio, key)
    role, shape, a_params = arrange.load_models(tx.rpath(cfg.get("arrange_dir", "models/arrange")))
    a_params = {k: v for k, v in a_params.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on")}
    dec = cm_stage.decode_params()
    cpar = dict(dec.get("params") or {"p_change_bar": 0.5, "p_change_beat": 0.08, "bass_thr": 0.5, "obs_scale": 1.0})
    if dact is None:
        dact = [0.9 if any(abs(b - d) < 0.05 for d in downs) else 0.05 for b in beats]
    extra = cm_stage.template_frames(audio, key, float(cpar.get("tmpl_beta", 20.0))) if cpar.get("w_fuse", 0) > 0 else None
    arr = arrange.build([], beats, dact, duration, post, role=None, shape=shape, params=a_params, chord_params=cpar,
                        prior=tx.state_prior(dec.get("transitions")), meter_params=cm_stage.meter_params(), extra=extra)
    return arr["bars"], duration


def detector_stats(on, fr, notes, notes_raw, frame_thr, duration, fps=100.0):
    """Whole-recording detector behaviour: notes/s, median note duration (as decoded and uncapped), frame polyphony
    (pitches above thr per frame) at the preset's frame threshold and at .5, and onset-probability peak level (99th /
    99.9th percentile of the per-frame max onset probability; median onset probability at decoded notes)."""
    mx = on.max(1)
    d_raw = [n["dur"] for n in notes_raw if n.get("dur") is not None]
    d_cap = [n["dur"] for n in notes if n.get("dur") is not None]
    at = [float(on[min(len(on) - 1, int(round(n["t"] * fps))), n["pitch"] - tx.KongDetector.MIDI_RANGE[0]])
          for n in notes_raw if 0 <= n["pitch"] - tx.KongDetector.MIDI_RANGE[0] < on.shape[1]]
    return {"notes_per_s": round(len(notes) / max(duration, 1e-3), 3),
            "median_dur_s": round(float(np.median(d_cap)), 4) if d_cap else None,
            "median_dur_uncapped_s": round(float(np.median(d_raw)), 4) if d_raw else None,
            "poly_op": round(float((fr > frame_thr).sum(1).mean()), 4),
            "poly_0.5": round(float((fr > 0.5).sum(1).mean()), 4),
            "onset_p99": round(float(np.percentile(mx, 99)), 4), "onset_p999": round(float(np.percentile(mx, 99.9)), 4),
            "onset_at_notes_median": round(float(np.median(at)), 4) if at else None}


def probs_for(run, det_audio, det_key, cfg, device):
    d = tx.KongDetector({**cfg, "kong_run": None, "kong_checkpoints": [CR.format(run)], "kong_device": device})
    return d.probabilities(det_audio, det_key)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", nargs="*")
    ap.add_argument("--presets", nargs="*")
    ap.add_argument("--prepare-only", action="store_true", help="fill the caches (stems, beats, chords, probabilities) only")
    ap.add_argument("--device", help="torch device for Kong and Demucs (default: cpu while run_final_test is running, else mps)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/strum-metric")
    ap.add_argument("--candidate", help="preset compared pairwise (per recording) against every other preset run")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    sd = sides()
    songs = a.songs or SONGS
    for v in songs:
        if sd.get(v) not in ("dev", "train"):
            raise SystemExit(f"{v}: side {sd.get(v)!r}; only dev/train recordings are allowed here")
    presets = a.presets or list(PRESETS)
    cfg = tx.load_config()
    cfg["tuning_normalize"] = True
    rows = {}
    for vid in songs:
        audio = AUDIO / f"{vid}.m4a"
        if not audio.exists():
            print(f"{vid}: no audio, skipped", flush=True)
            continue
        dev = a.device or ("cpu" if final_test_running() else "mps")
        cfg["separator"] = {**(cfg.get("separator") or {}), "device": dev}
        sha = tx.sha256_file(audio)[:16]
        key = f"{vid}-{sha}"
        print(f"{vid}: stems ({dev})", flush=True)
        det_audio, _ = tx.stem_mix_audio(audio, sha, "guitar_plus_other", cfg)
        route = tx.detector_input_audio(audio, sha, {**cfg, "detector_input": "auto"})[1]
        det_key = f"{key}-guitar_plus_other-tnorm"
        print(f"{vid}: beats + chords", flush=True)
        bars, duration = chord_bars(vid, audio, key, cfg)
        P = {}
        for run in sorted({r for p in presets for r in PRESETS[p]["runs"]}):
            dev = a.device or ("cpu" if final_test_running() else "mps")
            print(f"{vid}: kong {run} ({dev})", flush=True)
            P[run] = probs_for(run, det_audio, det_key, cfg, dev)
        if a.prepare_only:
            continue
        rows[vid] = {"side": sd[vid], "duration": duration, "bars_total": len(bars), "presets": {},
                     "auto_route": route.get("name"), "band_ratio": route.get("band_ratio")}
        for name in presets:
            pr = PRESETS[name]
            ons = [P[r][0] for r in pr["runs"]]
            frs = [P[r][1] for r in pr["runs"]]
            T = min(x.shape[0] for x in ons)
            on = np.mean([x[:T] for x in ons], 0)
            fr = np.mean([x[:T] for x in frs], 0)
            det = tx.KongDetector({**cfg, "kong_run": None, "kong_checkpoints": [CR.format(r) for r in pr["runs"]],
                                   "kong_onset_thr": pr["onset_thr"], "kong_frame_thr": pr["frame_thr"],
                                   "kong_max_dur_s": pr["max_dur_s"]})
            notes = det.decode_probs(on, fr)
            det.max_dur_s = None
            notes_raw = det.decode_probs(on, fr)
            thrs = THRS + ((pr["frame_thr"],) if pr["frame_thr"] not in THRS else ())
            allb = sm.recording_metric(fr, notes, bars, thrs, 0.0)
            conf = sm.recording_metric(fr, notes, bars, thrs, CONF_FLOOR)
            allb["op"], conf["op"] = allb[f"thr{pr['frame_thr']:g}"], conf[f"thr{pr['frame_thr']:g}"]
            rows[vid]["presets"][name] = {"all": allb, "confident": conf,
                                          "notes_per_s_song": round(len(notes) / max(duration, 1e-3), 3),
                                          "detector": detector_stats(on, fr, notes, notes_raw, pr["frame_thr"], duration)}
            print(f"  {name}: @.5 cov {allb['thr0.5']['coverage']:.3f} non {allb['thr0.5']['non_chord']:.3f} "
                  f"poly {allb['thr0.5']['polyphony']:.2f} | @op cov {allb['op']['coverage']:.3f} non {allb['op']['non_chord']:.3f} "
                  f"poly {allb['op']['polyphony']:.2f} | n/s {allb['notes_per_s']:.2f} g3 {allb['share_groups3']:.3f} | "
                  f"note cov {allb['note_cov']:.3f} non {allb['note_non']:.3f} tones {allb['chord_tone_share']:.3f}", flush=True)
    if a.prepare_only or not rows:
        return 0
    summary = {}
    for name in presets:
        s = {}
        for scope in ("all", "confident"):
            used = [r for r in rows.values() if r["presets"][name][scope]["bars"] > 0]   # recordings with such bars
            s[f"{scope}.recordings"] = len(used)
            for tk in [f"thr{t:g}" for t in THRS] + ["op"]:
                for k in ("coverage", "non_chord", "diff", "polyphony"):
                    vals = [r["presets"][name][scope][tk][k] for r in used]
                    m, lo, hi = sm.bootstrap_mean(vals)
                    s[f"{scope}.{tk}.{k}"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                              "min": round(min(vals), 4), "max": round(max(vals), 4)}
            for k in ("notes_per_s", "share_groups3", "note_cov", "note_non", "note_diff", "chord_tone_share"):
                vals = [r["presets"][name][scope][k] for r in used]
                m, lo, hi = sm.bootstrap_mean(vals)
                s[f"{scope}.{k}"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        for k in ("notes_per_s", "median_dur_s", "median_dur_uncapped_s", "poly_op", "poly_0.5", "onset_p99",
                  "onset_p999", "onset_at_notes_median"):
            vals = [r["presets"][name]["detector"][k] for r in rows.values() if r["presets"][name]["detector"][k] is not None]
            m, lo, hi = sm.bootstrap_mean(vals)
            s[f"detector.{k}"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                  "median": round(float(np.median(vals)), 4) if vals else None}
        summary[name] = s
    prim = {n: summary[n]["all.note_diff"]["mean"] for n in presets}
    paired = {}
    if "sep_v2_s0" in presets:
        for n in presets:
            if n != "sep_v2_s0":
                x = [r["presets"][n]["all"]["note_diff"] - r["presets"]["sep_v2_s0"]["all"]["note_diff"] for r in rows.values()]
                m, lo, hi = sm.bootstrap_mean(x)
                paired[n] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "wins": int(sum(v > 0 for v in x)), "n": len(x)}
    paired_cand = {}
    if a.candidate:
        for b in presets:
            if b == a.candidate:
                continue
            pc = {}
            for k in ("note_diff", "notes_per_s", "share_groups3"):
                x = [r["presets"][a.candidate]["all"][k] - r["presets"][b]["all"][k] for r in rows.values()]
                m, lo, hi = sm.bootstrap_mean(x)
                pc[k] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "better": int(sum(v > 0 for v in x)),
                         "worse": int(sum(v < 0 for v in x)), "n": len(x)}
            for k in ("notes_per_s", "median_dur_uncapped_s", "poly_op", "onset_p99"):
                x = [r["presets"][a.candidate]["detector"][k] - r["presets"][b]["detector"][k] for r in rows.values()
                     if r["presets"][a.candidate]["detector"][k] is not None and r["presets"][b]["detector"][k] is not None]
                m, lo, hi = sm.bootstrap_mean(x)
                pc[f"detector.{k}"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                       "higher": int(sum(v > 0 for v in x)), "lower": int(sum(v < 0 for v in x)), "n": len(x)}
            paired_cand[b] = pc
    best = max(prim.values())
    tied = [n for n in presets if prim[n] >= best - 0.01]
    chosen = sorted(tied, key=lambda n: (len(PRESETS[n]["runs"]), -prim[n]))[0]
    out = {"rule": RULE, "conf_floor": CONF_FLOOR, "thresholds": list(THRS), "input": "guitar_plus_other (htdemucs_6s) + tuning_normalize",
           "presets": {n: {**PRESETS[n], "config_name": CONFIG_NAME[n]} for n in presets},
           "songs": rows, "summary": summary, "primary": prim, "paired_vs_sep_v2_s0": paired,
           "candidate": a.candidate, "paired_candidate": paired_cand, "tied": tied, "chosen": chosen,
           "note": "non-test recordings only (split.json dev/train); label-free agreement between chord model and detector"}
    op = ROOT / a.out
    op.parent.mkdir(parents=True, exist_ok=True)
    op.with_suffix(".json").write_text(json.dumps(out, indent=1))
    op.with_suffix(".md").write_text(markdown(out))
    print(f"chosen: {chosen} (primary {prim})", flush=True)
    return 0


def markdown(o) -> str:
    P = list(o["presets"])
    L = ["# Strum metric (label-free), non-test originals", "",
         f"Input: {o['input']}. Bars: chord-bearing bars from the chord model (all non-N; 'confident' = chord confidence "
         f">= {o['conf_floor']}). Coverage = share of the chord's pitch classes with frame prob > thr; non-chord = same "
         "for the other pitch classes; diff = coverage - non-chord (note level: pitch classes among the bar's decoded notes). "
         "Mean over recordings, 95% bootstrap CI over recordings.",
         "", f"Selection rule (fixed before any test-side recording was looked at): {o['rule']}. **Chosen: `{o['chosen']}`** (tied set: {', '.join(o['tied'])}).", "",
         "## Summary (mean [95% CI])", "",
         "### Note level (decoded notes at each preset's operating point; selection metric = note diff)", "",
         "| preset | ckpts | op. point | note cov | note non | **note diff** | chord-tone share | notes/s | groups>=3 | note diff (conf. bars; recordings that have them) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"  # noqa: E731
    for n in P:
        s = o["summary"][n]
        pr = o["presets"][n]
        L.append(f"| {n} | {len(pr['runs'])} | {pr['onset_thr']}/{pr['frame_thr']}{' cap ' + str(pr['max_dur_s']) if pr['max_dur_s'] else ''} | "
                 + " | ".join(f(s[f"all.{k}"]) for k in ("note_cov", "note_non", "note_diff", "chord_tone_share", "notes_per_s", "share_groups3"))
                 + f" | {f(s['confident.note_diff'])} |")
    if o.get("paired_vs_sep_v2_s0"):
        L += ["", "Paired note diff minus the current default `sep_v2_s0` (mean [95% bootstrap CI over recordings], recordings better):", ""]
        L += [f"- {n}: {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}], {d['wins']}/{d['n']}" for n, d in o["paired_vs_sep_v2_s0"].items()]
    if o.get("paired_candidate"):
        c = o["candidate"]
        L += ["", f"Paired `{c}` minus each preset (mean [95% bootstrap CI over recordings], better/worse or higher/lower):", ""]
        for b, pc in o["paired_candidate"].items():
            parts = []
            for k, d in pc.items():
                up, dn = (d["better"], d["worse"]) if "better" in d else (d["higher"], d["lower"])
                parts.append(f"{k} {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({up}/{dn})")
            L.append(f"- vs {b}: " + "; ".join(parts))
    if any("detector.notes_per_s" in o["summary"][n] for n in P):
        L += ["", "### Detector behaviour, whole recording (mean [95% CI] over recordings; median over recordings in parentheses)", "",
              "| preset | notes/s | median dur (decoded) | median dur (uncapped) | frame poly @op | frame poly @.5 | onset p99 | onset p99.9 | onset prob at notes |",
              "|---|---|---|---|---|---|---|---|---|"]
        g = lambda d: f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] ({d['median']:.3f})"  # noqa: E731
        for n in P:
            s = o["summary"][n]
            L.append(f"| {n} | " + " | ".join(g(s[f"detector.{k}"]) for k in (
                "notes_per_s", "median_dur_s", "median_dur_uncapped_s", "poly_op", "poly_0.5", "onset_p99", "onset_p999",
                "onset_at_notes_median")) + " |")
    L += ["", "### Frame level (detector frame probabilities; 'op' = the preset's own frame threshold)", "",
          "| preset | cov@op | non@op | diff@op | poly@op | cov@.5 | non@.5 | diff@.5 | poly@.5 | cov@.2 | non@.2 | diff@.2 | poly@.2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in P:
        s = o["summary"][n]
        L.append(f"| {n} | " + " | ".join(f(s[f"all.{t}.{k}"]) for t in ("op", "thr0.5", "thr0.2")
                                          for k in ("coverage", "non_chord", "diff", "polyphony")) + " |")
    L += ["", "## Per recording: note diff (note cov / note non), notes/s in chord bars", "",
          "| recording | side | bars | " + " | ".join(P) + " |", "|---|---|---|" + "---|" * len(P)]
    for v, r in o["songs"].items():
        cells = []
        for n in P:
            a = r["presets"][n]["all"]
            cells.append(f"{a['note_diff']:.3f} ({a['note_cov']:.2f}/{a['note_non']:.2f}) {a['notes_per_s']:.1f}/s")
        L.append(f"| {v} | {r['side']} | {r['presets'][P[0]]['all']['bars']} | " + " | ".join(cells) + " |")
    if all("detector" in r["presets"][P[0]] for r in o["songs"].values()):
        L += ["", "## Per recording: detector notes/s, median duration uncapped (ms), frame poly @op, onset p99 (auto route)", "",
              "| recording | auto route (band ratio) | " + " | ".join(P) + " |", "|---|---|" + "---|" * len(P)]
        for v, r in o["songs"].items():
            cells = []
            for n in P:
                d = r["presets"][n]["detector"]
                md = "-" if d["median_dur_uncapped_s"] is None else f"{1000 * d['median_dur_uncapped_s']:.0f}"
                cells.append(f"{d['notes_per_s']:.2f}/s, {md} ms, {d['poly_op']:.2f}, {d['onset_p99']:.2f}")
            L.append(f"| {v} | {r.get('auto_route')} ({r.get('band_ratio')}) | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
