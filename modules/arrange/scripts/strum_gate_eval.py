"""Evaluate the texture gate + band-path role on the 12 non-test originals of scripts/strum_metric.py.

    PYTHONPATH=src python scripts/strum_gate_eval.py [--recapture]

Step 1 (cached in outputs/cache/arrange_inputs/<id>.pkl): run the full pipeline (tutortab.transcribe, current config)
once per recording and keep the inputs of tutortab.arrange.build (detector notes after fingering, beats, chord
posteriors, onset features + the detector's onset probabilities, band routing).
Step 2: re-run only the arrangement under each setting (below) and report per recording: bar roles, notes, the share
of synthetic strum notes, gate-strummed bars, and the label-free strum metric (tutortab.strum_metric.note_coverage:
chord-tone coverage minus non-chord coverage of the OUTPUT notes in chord-bearing bars; mean over recordings, 95%
bootstrap CI). Caveat: synthetic strum notes are chord tones of the bar's chord by construction, so the metric rises
whenever strums are emitted; it shows how much of the output agrees with the chord model, not that strums are right.
Only dev/train recordings (data/eval/split.json) are allowed; the script refuses test-side ids.
Output: results/strum-gate-eval.{json,md}.
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import strum_metric as sm  # noqa: E402

AUDIO = ROOT.parent / "gta-features/data/audio"
CAP = ROOT / "outputs/cache/arrange_inputs"
SONGS = ["gLlLc6WAijM", "svzR5_UEMTs", "2fLn9Z1G_LE", "vRcUufCKwOo", "Ssz3IhhVvKk", "zVOuRQPPdoo", "pRbEJ32Bnts",
         "-DQdB7dTm1A", "ycLCPLQcuuE", "uSquiIVLhrQ", "4rYcyh2GOrk", "PDLFoKwTtk4"]
SETTINGS = {
    "off": {"strum_decode": False, "role_band": False},                       # shipped default before this change
    "ungated": {"strum_decode": True, "strum_gate": False, "role_band": False},
    "gated": {"strum_decode": True, "strum_gate": True, "role_band": False},
    "role_band": {"strum_decode": False, "role_band": True},
    "gated+role_band": {"strum_decode": True, "strum_gate": True, "role_band": True},
}


def sides():
    return {k: v.get("side") for k, v in json.loads((ROOT / "data/eval/split.json").read_text())["videos"].items()}


def capture(vid):
    from tutortab import transcribe as tx
    got = {}
    orig = ar.build

    def spy(raw_notes, beats, dact, duration, post, **kw):
        got.update(dict(raw_notes=raw_notes, beats=beats, dact=dact, duration=duration, post=post, **kw))
        return orig(raw_notes, beats, dact, duration, post, **kw)
    ar.build = spy
    try:
        tx.transcribe(str(AUDIO / f"{vid}.m4a"), tx.load_config())
    finally:
        ar.build = orig
    for k in ("role", "shape", "gate", "role_band"):
        got.pop(k, None)                          # models are reloaded from models/arrange at evaluation time
    CAP.mkdir(parents=True, exist_ok=True)
    tmp = CAP / f"{vid}.tmp.pkl"
    pickle.dump(got, open(tmp, "wb"))
    tmp.rename(CAP / f"{vid}.pkl")


def run(c, setting, models):
    role, shape, aux = models
    kw = {k: c[k] for k in ("chord_params", "prior", "meter_params", "extra", "onset")}
    params = {**c["params"], **SETTINGS[setting]}
    return ar.build(c["raw_notes"], c["beats"], c["dact"], c["duration"], c["post"], role=role, shape=shape,
                    params=params, gate=aux["gate"], role_band=aux["role_band"], band=c.get("band", False), **kw)


def main(argv=None):
    global CAP, SETTINGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--recapture", action="store_true")
    ap.add_argument("--out", default="results/strum-gate-eval")
    ap.add_argument("--cap", default=str(CAP), help="capture dir (arrange inputs of the current config)")
    ap.add_argument("--settings", nargs="*", help="subset of SETTINGS to run")
    a = ap.parse_args(argv)
    CAP = Path(a.cap)
    if a.settings:
        SETTINGS = {k: SETTINGS[k] for k in a.settings}
    sd = sides()
    for v in SONGS:
        if sd.get(v) not in ("dev", "train"):
            raise SystemExit(f"{v}: side {sd.get(v)!r}; only dev/train recordings are allowed")
    for v in SONGS:
        if a.recapture or not (CAP / f"{v}.pkl").exists() or "kong_on" not in (pickle.load(open(CAP / f"{v}.pkl", "rb"))["onset"] or {}):
            print(f"{v}: capturing", flush=True)
            capture(v)
    role, shape, _ = ar.load_models(ROOT / "models/arrange")
    models = (role, shape, ar.load_aux(ROOT / "models/arrange"))
    rows = {}
    for v in SONGS:
        c = pickle.load(open(CAP / f"{v}.pkl", "rb"))
        r = {"side": sd[v], "band": bool(c.get("band")), "settings": {}}
        for s in SETTINGS:
            out = run(c, s, models)
            src = Counter(n.get("source") for n in out["notes"])
            roles = Counter(b["role"] for b in out["bars"])
            spans = sm.chord_bars(out["bars"])
            nc = sm.note_coverage(out["notes"], spans)
            r["settings"][s] = {"bars": len(out["bars"]), "rhythm_bars": roles.get("rhythm", 0), "lead_bars": roles.get("lead", 0),
                                "rhythm_share": round(roles.get("rhythm", 0) / max(1, len(out["bars"])), 3),
                                "notes": len(out["notes"]), "strum_notes": src.get("strum", 0),
                                "synthetic_share": round(src.get("strum", 0) / max(1, len(out["notes"])), 3),
                                "gate_strummed_bars": out["info"].get("gate_strummed_bars"),
                                "note_diff": round(nc["note_diff"], 4), "note_cov": round(nc["note_cov"], 4),
                                "note_non": round(nc["note_non"], 4)}
        rows[v] = r
        print(v, r["side"], "band" if r["band"] else "solo", {s: (x["rhythm_share"], x["synthetic_share"], x["note_diff"])
                                                              for s, x in r["settings"].items()}, flush=True)
    summ = {}
    for s in SETTINGS:
        vals = [rows[v]["settings"][s]["note_diff"] for v in rows]
        m, lo, hi = sm.bootstrap_mean(vals)
        summ[s] = {"note_diff": {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]},
                   "mean_synthetic_share": round(float(np.mean([rows[v]["settings"][s]["synthetic_share"] for v in rows])), 4),
                   "mean_rhythm_share": round(float(np.mean([rows[v]["settings"][s]["rhythm_share"] for v in rows])), 4)}
        if s != "off":
            d = [rows[v]["settings"][s]["note_diff"] - rows[v]["settings"]["off"]["note_diff"] for v in rows]
            m, lo, hi = sm.bootstrap_mean(d)
            summ[s]["paired_vs_off"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                        "better": int(sum(x > 0 for x in d)), "worse": int(sum(x < 0 for x in d)), "n": len(d)}
    res = {"songs": rows, "summary": summ, "settings": SETTINGS,
           "gate": json.loads((ROOT / "models/arrange/gate.json").read_text()) if (ROOT / "models/arrange/gate.json").exists() else None,
           "note": "non-test originals only; strum metric = note-level chord-tone coverage minus non-chord coverage of the "
                   "arranged output notes in chord-bearing bars (synthetic strum notes are chord tones by construction)"}
    op = ROOT / a.out
    op.with_suffix(".json").write_text(json.dumps(res, indent=1))
    op.with_suffix(".md").write_text(markdown(res))
    print(json.dumps(summ, indent=1))


def markdown(o):
    S = list(o["settings"])
    f = lambda d: f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"  # noqa: E731
    L = ["# Strum gate evaluation: 12 non-test originals (2 dev, 10 train)", "",
         "Settings: " + "; ".join(f"`{s}` = {json.dumps(v)}" for s, v in o["settings"].items()), "",
         "Strum metric: note-level chord-tone coverage minus non-chord coverage of the arranged notes in chord-bearing bars "
         "(mean over recordings, 95% bootstrap CI). Synthetic strum notes are chord tones by construction, so the metric "
         "rises whenever strums are emitted.", "",
         "| setting | strum metric | paired vs off (better/worse) | mean synthetic share | mean rhythm share |", "|---|---|---|---|---|"]
    for s in S:
        x = o["summary"][s]
        pv = x.get("paired_vs_off")
        pvs = (f(pv) + " ({}/{})".format(pv["better"], pv["worse"])) if pv else "-"
        L.append(f"| {s} | {x['note_diff']['mean']:.3f} [{x['note_diff']['ci95'][0]:.3f}, {x['note_diff']['ci95'][1]:.3f}] | "
                 f"{pvs} | {x['mean_synthetic_share']:.3f} | {x['mean_rhythm_share']:.3f} |")
    L += ["", "## Per recording: rhythm share / synthetic-note share / strum metric", "",
          "| recording | side | path | " + " | ".join(S) + " |", "|---|---|---|" + "---|" * len(S)]
    for v, r in o["songs"].items():
        L.append(f"| {v} | {r['side']} | {'band' if r['band'] else 'solo'} | " + " | ".join(
            f"{r['settings'][s]['rhythm_share']:.2f} / {r['settings'][s]['synthetic_share']:.2f} / {r['settings'][s]['note_diff']:.3f}"
            for s in S) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
