"""Round-2 chord model comparison -> results/chord-round2.json (numbers only).

    PYTHONPATH=src .venv/bin/python scripts/chord_round2.py --runs c3 c4-notab c4 c4-drone --final c4

Reads outputs/cache/chords/eval-<run>-<split>.json (scripts/eval_chords.py), models/chords/<run>/log.json and
results/fullband-check.json. Dev selection score: mean majmin over the dev sets that every run has (gs_comp,
gz2h_all, tab_fullband), equal weight per set. Test numbers are reported for every run but were not used to choose.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402

SEL_SETS = ("gs_comp", "gz2h_all", "tab_fullband", "orig_weak")   # orig_weak added when it first existed, before c5 was scored


def load(run, split):
    p = cd.CACHE / f"eval-{run}-{split}.json"
    return json.loads(p.read_text()) if p.exists() else None


def slim(res):
    return {m: {s: {k: {"acc": v["acc"], "ci95": v["ci95"], "seconds": v["seconds"], "files": v["files"]}
                    for k, v in r.items()} for s, r in sets.items()} for m, sets in res.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--notes", nargs="*", default=[])
    a = ap.parse_args(argv)
    fb = json.loads((ROOT / "results/fullband-check.json").read_text()) if (ROOT / "results/fullband-check.json").exists() else {}
    out = {"what": __doc__.strip().split("\n\n")[1], "final_run": a.final, "notes": a.notes, "runs": {}}
    for run in a.runs:
        d, t = load(run, "dev"), load(run, "test")
        lg = json.loads((ROOT / "models/chords" / run / "log.json").read_text())
        row = {"args": lg["meta"]["args"], "best_dev_training_score": lg["best"]}
        if d:
            cn = d["results"].get("chordnet", {})
            sel = [cn[s]["majmin"]["acc"] for s in SEL_SETS if s in cn and cn[s]["majmin"]["acc"] is not None]
            row["dev_selection_majmin"] = round(float(np.mean(sel)), 4) if len(sel) == len(SEL_SETS) else None
            row["dev"] = slim(d["results"])
            row["decode_params"] = d["params"]
        if t:
            row["test"] = slim(t["results"])
            for k in ("stems", "stems_fullband", "pairs"):
                if k in t:
                    row["test_" + k] = t[k]
        if d and "stems_fullband" in d:
            row["dev_stems_fullband"] = d["stems_fullband"]
        if run in fb.get("runs", {}):
            row["fullband_check"] = {k: fb["runs"][run][k] for k in ("mean_n_share", "mean_root_entropy_bits") if k in fb["runs"][run]}
        out["runs"][run] = row
    (ROOT / "results/chord-round2.json").write_text(json.dumps(out, indent=1))
    for run, r in out["runs"].items():
        print(run, "dev sel", r.get("dev_selection_majmin"), "fullband", r.get("fullband_check"))


if __name__ == "__main__":
    main()
