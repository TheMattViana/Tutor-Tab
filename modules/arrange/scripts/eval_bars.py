"""Bar lines before (Beat This! peak-picked downbeats) vs after (tutortab.meter, with and without chord-change
evidence) -> results/bars.json.

    PYTHONPATH=src .venv/bin/python scripts/eval_bars.py --run c1 [--tune]

Downbeat F-measure (+-70 ms, model_app_eval.f_measure) on:
  GuitarSet player 05 (dev: 04): JAMS beat_position == 1 as reference, Beat This! beats as input;
  Layla vs the lesson-key chart's bars (test reference only);
  GZ2H test play-through/lesson strums: index-0 strokes of 8-slot strum patterns (one 4/4 bar of eighths) when their
  spacing is 3.5-4.5 beat periods; also at +-150 ms because the strum highlight is a screen time.
--tune grid-searches alpha, gamma, p_meter on GuitarSet player 04 (dev) and writes models/chords/<run>/meter.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402
from tutortab import meter  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402
import model_app_eval as mae  # noqa: E402
import eval_chords as ec  # noqa: E402

BEATS = ROOT / "outputs/cache/beats_eval"


def chord_dists(net, run, key, audio, beats, dur):
    post = ec.post_cache(net, run, key, audio)
    pooled, starts = cm.beat_pool(post, beats, dur)
    S = cm.chord_loglik(pooled)
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(1, keepdims=True)
    # beat_pool adds a segment before the first beat; drop it so rows align with beats
    if starts and starts[0] < beats[0] - 1e-6:
        P = P[1:]
    return P[: len(beats)]


def strum_downbeats(vid, beats):
    rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
    pats = [r for r in rows if r["kind"] == "strum_pattern" and len(r.get("pattern", "")) == 8]
    period = float(np.median(np.diff(beats))) if len(beats) > 2 else None
    out = []
    for p in pats:
        z = [r["t"] for r in rows if r["kind"] == "strum" and r.get("index") == 0 and p["t"] <= r["t"] < p["t_end"]]
        if len(z) < 3 or not period:
            continue
        g = np.median(np.diff(z)) / period
        if 3.5 <= g <= 4.5:
            out.append((p["t"], p["t_end"], z))
    return out


def evaluate(split, run, params, use_chords=True):
    net = cm.load(ROOT / "models/chords" / run / "best.pt")[0] if use_chords else None
    res = {"gs": {"before": [], "after": [], "after_no_chords": []}}
    items = []
    for p in sorted((cd.CACHE / "labels").glob("gs_*.json")):
        lab = json.loads(p.read_text())
        if lab["split"] != split:
            continue
        items.append(("gs", p.stem, cd.gs_audio(lab["file"]), [t for t, pos, nb in lab["beats"] if pos == 1], None))
    if split == "test":
        _, _, ref_downs = ec.layla_ref()
        items.append(("layla", f"rec_{ec.LAYLA_ID}", cd.audio_for(ec.LAYLA_ID), ref_downs, None))
        for vid in cd.used_ids():
            if cd.splits().get(vid) == "test":
                items.append(("gz2h", f"lesson_{vid}", cd.audio_for(vid), None, vid))
    out = {}
    for kind, key, audio, ref, vid in items:
        bt = ec.beats_of(BEATS / f"{key}.npz")
        if bt is None:
            continue
        beats, net_downs = bt
        z = np.load(BEATS / f"{key}.npz")
        dur = len(np.load(cd.feat_path(key))) / cd.FPS if cd.feat_path(key).exists() else beats[-1] + 1
        before = [b["t"] for b in tx.bars_from(beats, net_downs, dur)]
        dact = meter.downbeat_activation(beats, z["downbeat"])
        chg = chord_dists(net, run, key, str(audio), beats, dur) if net is not None else None
        chs = meter.change_scores(chg, len(beats)) if chg is not None else np.zeros(len(beats))
        st, ms = meter.decode(dact, chs, params)
        after = [b["t"] for b in meter.bars_from_starts(beats, st, ms)]
        st0, ms0 = meter.decode(dact, np.zeros(len(beats)), params)
        after0 = [b["t"] for b in meter.bars_from_starts(beats, st0, ms0)]
        if kind == "gz2h":
            for t0, t1, z0 in strum_downbeats(vid, beats):
                for tol in (0.07, 0.15):
                    for name, est in (("before", before), ("after", after), ("after_no_chords", after0)):
                        e = [t for t in est if t0 - 0.5 <= t < t1]
                        out.setdefault(f"gz2h_strum_{int(tol * 1000)}ms", {}).setdefault(name, []).append(mae.f_measure(z0, e, tol))
            continue
        for name, est in (("before", before), ("after", after), ("after_no_chords", after0)):
            out.setdefault(kind, {}).setdefault(name, []).append(mae.f_measure(ref, est))
    summary = {}
    for kind, d in out.items():
        summary[kind] = {}
        for name, fs in d.items():
            ref_n = sum(f["ref"] for f in fs)
            est_n = sum(f["est"] for f in fs)
            hit = sum(f["matched"] for f in fs)
            P = hit / est_n if est_n else 0
            R = hit / ref_n if ref_n else 0
            summary[kind][name] = {"files": len(fs), "ref": ref_n, "est": est_n, "matched": hit, "precision": round(P, 4),
                                   "recall": round(R, 4), "f": round(2 * P * R / (P + R), 4) if P + R else 0.0,
                                   "mean_file_f": round(float(np.mean([f["f"] for f in fs])), 4)}
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c1")
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args(argv)
    mfile = ROOT / "models/chords" / a.run / "meter.json"
    if a.tune:
        best, trials = None, []
        for alpha in (0.5, 1.0, 2.0):
            for gamma in (0.0, 1.0, 2.0, 4.0):
                for pm in (1e-6, 1e-3):
                    prm = {**meter.DEFAULT, "alpha": alpha, "gamma": gamma, "p_meter": pm}
                    s = evaluate("dev", a.run, prm)["gs"]["after"]["f"]
                    trials.append({"alpha": alpha, "gamma": gamma, "p_meter": pm, "dev_gs_f": s})
                    print(trials[-1], flush=True)
                    if best is None or s > best[1]:
                        best = (prm, s)
        mfile.write_text(json.dumps({"params": best[0], "dev_gs_f": best[1], "trials": trials}, indent=1))
    prm = json.loads(mfile.read_text())["params"] if mfile.exists() else meter.DEFAULT
    out = {"what": "Downbeat / bar-start F-measure before (Beat This! peak-picked downbeats) and after (meter model).",
           "params": prm, "dev": evaluate("dev", a.run, prm), "test": evaluate("test", a.run, prm)}
    (ROOT / "results/bars.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
