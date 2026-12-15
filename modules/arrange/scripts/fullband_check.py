"""Label-free full-band check for chord-model selection: the share of frames each run calls N (no chord) on
original recordings that are NOT in the test split (Clapton/Cream originals from data/manifest.csv whose song has no
test video). A full-band song has a chord nearly everywhere, so a high N share flags the failure seen when lesson
"talk" spans teach the model that a voice or a band means no chord. Second check: the entropy (bits) of the
per-song histogram of decoded roots, with N masked as in use. A model stuck on one root (the drone failure: D5 for
most of Layla) has entropy near 0; a song moving through 3-6 chords has roughly 1.5-2.5 bits. No chord labels are used.

    PYTHONPATH=src .venv/bin/python scripts/fullband_check.py --runs c1 c2 c3   -> results/fullband-check.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402

AUDIO = ROOT.parent / "gta-features/data/audio"


def originals():
    test = json.dumps(json.loads((ROOT / "data/eval/split.json").read_text()).get("test", ""))
    out = []
    for r in csv.DictReader(open(ROOT / "data/manifest.csv")):
        if r["kind"] != "original" or r["video_id"] in test or r["song_id"] in test:
            continue
        f = sorted(AUDIO.glob(r["video_id"] + ".*"))
        if f:
            out.append((r["video_id"], f[0]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["c1", "c2", "c3"])
    a = ap.parse_args(argv)
    files = originals()
    res = {"what": __doc__.strip().split("\n\n")[0], "files": [v for v, _ in files], "runs": {}}
    feats = {v: cd.features(f"rec_{v}", p) for v, p in files}
    for run in a.runs:
        ck = ROOT / "models/chords" / run / "best.pt"
        if not ck.exists():
            continue
        net, _ = cm.load(ck)
        masked = net.no_n
        net.no_n = False          # the N output as trained (a model without N targets has it masked in use)
        per, ent = {}, {}
        for v, C in feats.items():
            lr = cm.posteriors(net, C)["root"]
            r = lr.argmax(1)
            per[v] = round(float((r == 12).mean()), 4)
            ru = lr[:, :12].argmax(1)          # N masked, as the pipeline uses it
            h = np.bincount(ru, minlength=12) / len(ru)
            ent[v] = round(float(-(h[h > 0] * np.log2(h[h > 0])).sum()), 3)
        res["runs"][run] = {"mean_n_share": round(float(np.mean(list(per.values()))), 4), "per_file": per,
                            "mean_root_entropy_bits": round(float(np.mean(list(ent.values()))), 3),
                            "root_entropy_bits": ent, "n_masked_in_use": masked}
        print(run, res["runs"][run]["mean_n_share"], res["runs"][run]["mean_root_entropy_bits"], per, ent, flush=True)
    (ROOT / "results/fullband-check.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
