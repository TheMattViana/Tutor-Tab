"""Why the full-band tab sets score low for every system (diagnosis only, nothing is tuned on it)
-> results/tab-fullband-diagnosis.json.

    PYTHONPATH=src .venv/bin/python scripts/tab_fullband_diag.py [--run c7]

Label statistics are reported for dev and test (no listening). Scores (the chord model with its decode.json fusion
and the template HMM) are computed on the frozen dev list only, split by kind of reference span:
  sustained  the same tab-rule label on >= 2 consecutive labelled beats (a held chord)
  single     a label on one beat alone (often riff notes that happen to fit a chord)
and by quality (mir_eval majmin skips power chords and sus chords, so it scores the minority of these spans).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_chords as ec  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_eval as ce  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402


def sustained_mask(spans, beat_s):
    """True for spans (consecutive equal beat labels are already merged) lasting >= 1.5 beats."""
    return [b - a >= 1.5 * beat_s for a, b, _ in spans]


def label_stats(split):
    rows = defaultdict(lambda: {"files": 0, "spans": 0, "seconds": 0.0, "q": Counter(), "sustained_s": 0.0, "shift": Counter(),
                                "majmin_scorable_s": 0.0, "labelled_beat_share": []})
    for p in sorted((cd.CACHE / "tablabels").glob("tab_*.json")):
        j = json.loads(p.read_text())
        if j.get("split") != split or not j["spans"] or j.get("style") not in ec.FULLBAND_STYLES:
            continue
        for g in ("all", j["channel"]):
            r = rows[g]
            r["files"] += 1
            r["shift"][str(j["shift"]["shift"])] += 1
            r["labelled_beat_share"].append(j["labelled_beats"] / max(1, j["n_beats"]))
            for (a, b, c), s in zip(j["spans"], sustained_mask(j["spans"], j["duration"] / max(1, j["n_beats"]))):
                r["spans"] += 1
                r["seconds"] += b - a
                r["q"][c[1]] += b - a
                r["sustained_s"] += (b - a) * s
                r["majmin_scorable_s"] += (b - a) * (c[1] in ("maj", "min", "7", "maj7", "min7", "6", "min6", "9", "maj9", "min9"))
    out = {}
    for g, r in rows.items():
        S = max(r["seconds"], 1e-9)
        out[g] = {"files": r["files"], "spans": r["spans"], "labelled_min": round(r["seconds"] / 60, 2),
                  "median_labelled_beat_share": round(sorted(r["labelled_beat_share"])[len(r["labelled_beat_share"]) // 2], 3),
                  "sustained_share": round(r["sustained_s"] / S, 3), "majmin_scorable_share": round(r["majmin_scorable_s"] / S, 3),
                  "quality_share": {k: round(v / S, 3) for k, v in r["q"].most_common(8)}, "tuning_shift": dict(r["shift"])}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c7")
    a = ap.parse_args(argv)
    dec = json.loads((ROOT / "models/chords" / a.run / "decode.json").read_text())
    params, tr = dec["params"], dec["transitions"]
    net, _ = cm.load(ROOT / "models/chords" / a.run / "best.pt")
    prior = ec.state_prior(tr)
    per = defaultdict(lambda: defaultdict(dict))
    for it in ec.fullband_items("dev"):
        if it["set"] != "tab_fullband":
            continue
        C = cd.features(it["key"], Path(it["audio"]))
        dur = len(C) / cd.FPS
        ests = {f"{a.run}+fusion{params.get('w_fuse', 0)}": ec.run_chordnet(ec.post_cache(net, a.run, it["key"], it["audio"]), it, dur, params, prior, True, a.run),
                "template_hmm": cm.template_decode(C, p_change=params.get("tmpl_p_change", 0.05), beta=params.get("tmpl_beta", 20.0))}
        ref = it["ref"]
        bt = ec.beats_of(it["beats"])[0]
        sm = sustained_mask(ref, float(np.median(np.diff(bt))))
        subsets = {"all": ref, "sustained": [r for r, s in zip(ref, sm) if s], "single": [r for r, s in zip(ref, sm) if not s]}
        for m, est in ests.items():
            if est is None:
                continue
            for sname, rr in subsets.items():
                if rr:
                    per[m][sname][it["key"]] = ce.score_file(rr, est)
    lab = {p.stem: json.loads(p.read_text()) for p in (cd.CACHE / "tablabels").glob("tab_*.json")}
    first = next(iter(per.values()))["all"] if per else {}
    per_file = {k: {"channel": lab[k]["channel"], "shift": lab[k]["shift"]["shift"], "shift_margin": lab[k]["shift"]["margin"],
                    **{m: round(per[m]["all"][k]["majmin"]["hit"] / max(1e-9, per[m]["all"][k]["majmin"]["s"]), 3) for m in per}}
                for k in first}
    scores = {m: {s: ce.aggregate(f) for s, f in v.items()} for m, v in per.items()}
    out = {"what": __doc__.strip().split("\n\n")[0], "run": a.run, "dev_files": sorted(next(iter(per.values()))["all"]) if per else [],
           "labels": {"dev": label_stats("dev"), "test": label_stats("test")}, "dev_scores": scores, "dev_per_file_majmin": per_file,
           "calibration": "results/tab-chord-labels.json label_check / root_check (chroma agreement of the labels)"}
    (ROOT / "results/tab-fullband-diagnosis.json").write_text(json.dumps(out, indent=1))
    for m, v in scores.items():
        print(m, {s: (x["root"]["acc"], x["majmin"]["acc"], round(x["majmin"]["seconds"])) for s, x in v.items()})
    for sp in ("dev", "test"):
        print(sp, json.dumps(out["labels"][sp]["all"]))


if __name__ == "__main__":
    main()
