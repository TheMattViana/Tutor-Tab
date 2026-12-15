"""Layla chord-shape breakdown across rounds, same metric for all (scripts/tune_shapes.py grade at chart segment
start + 0.05 s, as scripts/model_app_eval.py) -> results/layla-shapes-round4.json.

    PYTHONPATH=src .venv/bin/python scripts/layla_shapes.py

Rows: round 2 (c4-notab chords, round-3 shape selection), round 3 (c7 + fusion, same shape selection), round 4 (c7 +
fusion, the dev-tuned shape settings of models/arrange/params.json). Layla is test and contaminated for chords
(looked at in round-2 selection); nothing here is tuned on it. Also per error: whether the chord span itself is
right (root and quality at that time) and whether the bar has the reference chord in any of its spans.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import tune_shapes as ts  # noqa: E402
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402


def main():
    import model_app_eval as mae
    ref = json.loads(ts.LAYLA[1].read_text())
    rb = ref["beat_times"]
    refs = []
    for sg in ref["segments"]:
        fr = (ref.get("shapes") or {}).get(sg["chord"], {}).get("frets")
        ch = cv.parse_name(sg["chord"])
        if fr and ch:
            t = mae.col_time(rb, sg["start_beat"]) + 0.05
            refs.append({"t": t, "t_end": mae.col_time(rb, sg["end_beat"]), "chord": ch, "frets": tuple(fr), "name": sg["chord"]})
    audio = cd.audio_for(ts.LAYLA[0])
    bsrc = ROOT / "outputs/cache/beats_eval" / f"rec_{ts.LAYLA[0]}.npz"
    role, shape, aparams = ar.load_models(ROOT / "models/arrange")
    shape_keys = {k: aparams[k] for k in aparams if k.startswith("shape_")}
    out = {"what": __doc__.strip().split("\n\n")[0], "segments_with_lesson_shape": len(refs), "rows": {}}
    for name, run, shp in (("round2 c4-notab", "models/chords/c4-notab", ts.BASE), ("round3 c7+fusion", "models/chords/c7", ts.BASE),
                           ("round4 c7+fusion, tuned shapes", "models/chords/c7", shape_keys)):
        cfg = tx.load_config(chord_model_run=run)
        cmst = tx.ChordModel(cfg)
        dec = cmst.decode_params()
        res, dact, post, extra = ts.stage_cache(audio, cfg, cmst, bsrc)
        p = {k: v for k, v in aparams.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on", "shapes_tuned_on")}
        p |= (aparams.get("by_detector") or {}).get(cfg["detector"], {})
        p.pop("dev_f1", None)
        arr = ar.build(res["raw_notes"], res["beats"], dact, res["duration"], post, role=role, shape=shape, params={**p, **shp},
                       chord_params=dec["params"], prior=tx.state_prior(dec.get("transitions")), meter_params=cmst.meter_params(),
                       extra=extra)
        cats, span_ok, exact, loose = Counter(), Counter(), 0, 0
        for r in refs:
            c, e, lo = ts.grade(r, arr["bars"], t=r["t"])
            cats[c] += 1
            exact += e
            loose += lo
            sp = next((x for x in arr["chords"] if x["t"] <= r["t"] < x["t_end"]), None)
            w = cv.parse_name(sp["name"]) if sp else None
            if c != "exact":
                span_ok[(c, "span right" if w and w[0] == r["chord"][0] and w[1] == r["chord"][1] else "span wrong")] += 1
        n = len(refs)
        out["rows"][name] = {"exact_share": round(exact / n, 4), "loose_share": round(loose / n, 4), "breakdown": dict(cats),
                             "errors_by_chord_span": {f"{a}|{b}": v for (a, b), v in sorted(span_ok.items())},
                             "by_ref_chord_exact": {k: f"{sum(1 for r in refs if r['name'] == k and ts.grade(r, arr['bars'], t=r['t'])[1])}/"
                                                    f"{sum(1 for r in refs if r['name'] == k)}" for k in sorted({r['name'] for r in refs})}}
        print(name, json.dumps(out["rows"][name]), flush=True)
    (ROOT / "results/layla-shapes-round4.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
