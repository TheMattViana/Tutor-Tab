"""Describe (not score) how string/fret assignments on the human's own `matheus_curveball` recording change between the
shipped playing_model_r5 setting and sweep candidates. There is no reference tab: this is an eye-test aid, not a metric,
and nothing here is tuned on it.

Uses the cached detected notes (`raw_notes`) of gta-arrange/app/transcriptions/matheus_curveball.kong.json, the audio
recorded in its `source`, and gta-arrange's tab_predict.PlayingModel code (read-only import) with the Kong probe forced
onto CPU. Output: results/playing-model-r5-lambda-curveball.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
ARR = GH / "gta-arrange"
sys.path.insert(0, str(ARR / "src"))

from tutortab import fingering as fg  # noqa: E402
from tutortab import fingering_nn as fnn  # noqa: E402
from tutortab import tab_predict as tp  # noqa: E402

OUT = ROOT / "results/playing-model-r5-lambda-curveball.json"
NAME = "matheus_curveball"
SETTINGS = [("shipped_lam2_w1_wt1", 2.0, 1.0, 1.0), ("lam1_w1_wt2", 1.0, 1.0, 2.0),
            ("lam1_w1_wt1", 1.0, 1.0, 1.0), ("lam0_w1_wt1", 0.0, 1.0, 1.0)]


def main():
    import torch
    torch.set_num_threads(4)
    js = json.loads((ARR / f"app/transcriptions/{NAME}.kong.json").read_text())
    audio = ARR / "data/audio" / js["source"]["audio_file"]
    assert js["meta"]["capo"] == 0 and js["meta"]["tuning"] == "standard"
    raw = js["raw_notes"]
    pm = tp.PlayingModel(model_dir=ROOT / "models/playing_model_r5")
    ns = sorted(({"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur")} for n in raw), key=lambda n: (n["t"], n["pitch"]))
    opts = [tp.positions_for(n["pitch"], "standard", 0, tp.GUITAR_MAX_FRET) for n in ns]
    probe = tp.KongStringProbe(pm.dir / pm.cfg["kong_probe_model"], pm.kong_probe_ckpt,
                               ARR.parent / "gta-cloud/src/tutortab/cloud_ft", device="cpu")
    probs = probe.string_probs(ns, opts, audio)
    virt = [dict(n, cnn=p) for n, p in zip(ns, probs)]
    models = [fnn.load(pm.dir / c, "cpu")[0] for c in pm.cfg["checkpoints"]]
    costs = fg.HandCosts.from_json(json.loads((pm.dir / pm.cfg["hmm"]).read_text()))
    lps = [fnn.log_probs(m, virt, True, "cpu") for m in models]
    with np.errstate(divide="ignore"):
        lp = np.log(np.mean([np.exp(x) for x in lps], axis=0))

    def run(lam, w, wt):
        c = fg.HandCosts.from_json(costs.to_json()); c.w_extra = 1.0; c.w_trans = wt
        extra = lam * np.where(np.isfinite(lp), -lp, 1e9)
        for i, v in enumerate(virt):
            if v.get("cnn") is not None:
                extra[i, 1:] += w * -np.log(np.asarray(v["cnn"]) + 1e-3)
        picks = fg.decode(virt, c, extra=extra)
        return [tuple(p) if p and tuple(p) in o else (min(o, key=lambda sf: (sf[1], -sf[0])) if o else None)
                for p, o in zip(picks, opts)]

    res = {k: run(l, w, t) for k, l, w, t in SETTINGS}
    stored = {(round(n["t"], 4), n["pitch"]): (n["string"], n["fret"]) for n in raw}
    ship = res[SETTINGS[0][0]]
    agree = sum(stored[(round(n["t"], 4), n["pitch"])] == tuple(p) for n, p in zip(ns, ship) if p)
    out = {"note": "Description only: no reference tab exists for this recording, so no accuracy is possible; "
                   "not used for tuning.",
           "audio": str(audio), "n_notes": len(ns),
           "shipped_rerun_agrees_with_stored_raw_notes": f"{agree}/{sum(p is not None for p in ship)}",
           "n_multi_option": sum(len(o) >= 2 for o in opts),
           "hist": {}, "changes": {}}
    for k, *_ in SETTINGS:
        ps = res[k]
        out["hist"][k] = {"string": dict(sorted(Counter(p[0] for p in ps if p).items())),
                          "fret_bins": dict(sorted(Counter(("0" if p[1] == 0 else "1-4" if p[1] <= 4 else "5-8" if p[1] <= 8
                                                            else "9-12" if p[1] <= 12 else "13+") for p in ps if p).items())),
                          "mean_fret": round(float(np.mean([p[1] for p in ps if p])), 3)}
        if k == SETTINGS[0][0]:
            continue
        ch = [dict(t=n["t"], pitch=n["pitch"], old=list(a), new=list(b),
                   probe=[round(x, 3) for x in n["cnn"]] if n.get("cnn") else None)
              for n, a, b in zip(virt, ship, ps) if a != b]
        out["changes"][k] = {"n_changed": len(ch), "examples": ch[:40],
                             "old_to_new_string": dict(Counter(f"{c['old'][0]}->{c['new'][0]}" for c in ch).most_common()),
                             "mean_fret_old_new": [round(float(np.mean([c["old"][1] for c in ch])), 2) if ch else None,
                                                   round(float(np.mean([c["new"][1] for c in ch])), 2) if ch else None]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "changes"}, indent=1))
    for k, v in out["changes"].items():
        print(k, v["n_changed"], v["old_to_new_string"], v["mean_fret_old_new"])
        for c in v["examples"][:8]:
            print("   ", c)


if __name__ == "__main__":
    main()
