"""Round 6 detector switch: the listening-model export r6 vs the old run r2-s0 vs Basic Pitch, everything else fixed
(playing model, beats, chord model c8-s1 @ fusion .75, arrangement params) -> results/detector-round6-switch.json.

    PYTHONPATH=src .venv/bin/python scripts/detector_round6.py dev      # GZ2H dev lessons, cached per lesson
    PYTHONPATH=src .venv/bin/python scripts/detector_round6.py report   # Layla + samples + dev -> results

Inputs: the sample transcriptions made by scripts/build_samples.py
  r6           app/transcriptions/<id>.listening_model.json       (config default, export r6)
  r2-s0        outputs/cache/detector_compare/r2-s0/<id>.listening_model.json  (--listening-run r2-s0 --out-dir ...)
  basic_pitch  app/transcriptions/<id>.basic_pitch.json

Layla (Q_L-0Ryhmic, test; a report number only, nothing is chosen on it): model_app_eval.layla (note recall +-50 ms and
end-to-end exact string+fret recall on the 265 lesson-lick notes, the .264 / .287 definition) on the pipeline's notes,
plus precision inside lick phrases as gta-listen scripts/listen_layla.py defines it (runs of lick notes with gaps <= 1 s,
padded 0.1 s; a lower bound, the other guitar and the bass also play there), on the pipeline notes and the raw notes.

Dev: the GZ2H dev lessons scripts/tune_arrange.py scores (on-screen tab, capo from the lesson's checked shift, >= 50
notes), restricted to lessons that are dev in both data/eval/split.json and ../gta-data/data/eval/split_v2.json (never a
test video). Same scoring as tune_arrange.e2e (tab_eval, end-to-end = pitch + string + fret + onset +-50 ms; precision
inside labelled spans), pooled over lessons; 95 % intervals by a lesson bootstrap (2000 draws, seed 0), and paired
r6 - r2-s0 / r6 - basic_pitch differences on the same draws. Only aggregate counts are written; no reference notes.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import tab_eval as te  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

VARIANTS = {"r6": ("listening_model", "r6", ROOT / "app/transcriptions"),
            "r2-s0": ("listening_model", "r2-s0", ROOT / "outputs/cache/detector_compare/r2-s0"),
            "basic_pitch": ("basic_pitch", None, ROOT / "app/transcriptions")}
DEV_CACHE = tx.CACHE / "detector_round6" / "dev"
SPLIT_V2 = ROOT.parent / "gta-data/data/eval/split_v2.json"
LAYLA = "Q_L-0Ryhmic"


def cfg_of(var):
    det, run, out = VARIANTS[var]
    return tx.load_config(detector=det, listening_run=run, out_dir=str(out))


def dev_lessons():
    from tutortab import chord_data as cd
    v2 = json.loads(SPLIT_V2.read_text())
    v2_dev, v2_test = set(v2["dev"]), set(v2["test"])
    sides = cd.splits()
    out, dropped = [], []
    for vid in cd.used_ids():
        if sides.get(vid) != "dev":
            continue
        if vid not in v2_dev or vid in v2_test:
            dropped.append(vid)
            continue
        out.append(vid)
    return out, dropped


def counts(ref, notes, base):
    ev = te.evaluate(ref, dict(base, notes=notes))
    r, p = ev["end_to_end"]["recall"], ev["end_to_end"].get("precision") or {}
    nd = ev["note_detection"]["by_tol"]["50ms"]
    ndp = nd.get("precision") or {}
    return {"e2e_rk": r.get("k", 0), "e2e_rn": r.get("n", 0), "e2e_pk": p.get("k", 0), "e2e_pn": p.get("n", 0),
            "nd_rk": nd["recall"]["k"], "nd_rn": nd["recall"]["n"], "nd_pk": ndp.get("k", 0), "nd_pn": ndp.get("n", 0),
            "pred_notes": len(notes)}


def run_dev(argv_vars):
    from tutortab import chord_data as cd
    from tutortab import tab_io
    vids, dropped = dev_lessons()
    print("dev lessons", vids, "dropped (test in split_v2 or not dev there)", dropped, flush=True)
    DEV_CACHE.mkdir(parents=True, exist_ok=True)
    for var in argv_vars:
        cfg = cfg_of(var)
        for vid in vids:
            f = DEV_CACHE / f"{var}.{vid}.json"
            if f.exists():
                continue
            lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
            caps = [max(0, s["shift"]) for s in lab["segments"] if s.get("kept")]
            capo = max(set(caps), key=caps.count) if caps else 0
            ref = tab_io.from_screen_labels(cd.SCREEN_DIR / f"{vid}.jsonl", capo=capo)
            if len(ref["notes"]) < 50:
                f.write_text(json.dumps({"skipped": "fewer than 50 reference notes"}))
                continue
            audio = cd.audio_for(vid)
            key = f"{vid}-{tx.sha256_file(audio)[:16]}"
            bsrc = ROOT / "outputs/cache/beats_eval" / f"lesson_{vid}.npz"
            bdst = tx.CACHE / "beats" / f"{key}.npz"
            if bsrc.exists() and not bdst.exists():
                bdst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(bsrc, bdst)
            res = tx.transcribe(str(audio), cfg)
            row = {"pipeline": counts(ref, res["notes"], res), "raw": counts(ref, res["raw_notes"], res),
                   "duration": res["duration"], "detector": {k: res["pipeline"]["stages"]["detector"].get(k)
                                                             for k in ("name", "run", "weights_sha256", "onset_thr", "frame_thr")}}
            f.write_text(json.dumps(row))
            print(var, vid, row["pipeline"], flush=True)


def prf(c, pre):
    R = c[pre + "_rk"] / c[pre + "_rn"] if c[pre + "_rn"] else 0.0
    P = c[pre + "_pk"] / c[pre + "_pn"] if c[pre + "_pn"] else 0.0
    return R, P, (2 * P * R / (P + R) if P + R else 0.0)


def pooled(rows, idx, which, pre):
    keys = [pre + s for s in ("_rk", "_rn", "_pk", "_pn")]
    c = {k: sum(rows[i][which][k] for i in idx) for k in keys}
    return prf(c, pre), c


def dev_report():
    vids, dropped = dev_lessons()
    data = {}
    for var in VARIANTS:
        rows = []
        for vid in vids:
            f = DEV_CACHE / f"{var}.{vid}.json"
            if not f.exists():
                return {"error": f"missing {f}; run `detector_round6.py dev` first"}
            r = json.loads(f.read_text())
            if "skipped" not in r:
                rows.append((vid, r))
        data[var] = rows
    used = [v for v, _ in data["r6"]]
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(used), len(used)) for _ in range(2000)]
    out = {"lessons": used, "dropped_not_dev_in_split_v2": dropped, "by_detector": {}, "paired": {}}
    boot = {}
    for var, rows in data.items():
        rr = [r for _, r in rows]
        out["by_detector"][var] = {"detector": rr[0]["detector"]}
        for which in ("pipeline", "raw"):
            for pre, name in (("e2e", "end_to_end"), ("nd", "note_detection_50ms")):
                (R, P, F), c = pooled(rr, range(len(rr)), which, pre)
                bs = np.array([pooled(rr, d, which, pre)[0] for d in draws])
                boot[(var, which, pre)] = bs
                ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
                out["by_detector"][var].setdefault(which, {})[name] = {
                    "recall": round(R, 4), "recall_ci95": ci(bs[:, 0]), "precision": round(P, 4), "precision_ci95": ci(bs[:, 1]),
                    "f1": round(F, 4), "f1_ci95": ci(bs[:, 2]), "counts": c}
        dur = sum(r["duration"] for r in rr)
        out["by_detector"][var]["notes_per_s"] = {w: round(sum(r[w]["pred_notes"] for r in rr) / dur, 3) for w in ("pipeline", "raw")}
    for a, b in (("r6", "r2-s0"), ("r6", "basic_pitch"), ("r2-s0", "basic_pitch")):
        for which in ("pipeline", "raw"):
            for pre in ("e2e", "nd"):
                d = boot[(a, which, pre)] - boot[(b, which, pre)]
                pt = [out["by_detector"][a][which][n][m] - out["by_detector"][b][which][n][m]
                      for n in (("end_to_end",) if pre == "e2e" else ("note_detection_50ms",)) for m in ("recall", "precision", "f1")]
                out["paired"].setdefault(f"{a} - {b}", {}).setdefault(which, {})[pre] = {
                    m: {"diff": round(pt[i], 4), "ci95": [round(float(np.percentile(d[:, i], 2.5)), 4), round(float(np.percentile(d[:, i], 97.5)), 4)]}
                    for i, m in enumerate(("recall", "precision", "f1"))}
    return out


def phrase_precision(notes):
    """gta-listen listen_layla.py: precision inside lick phrases (+-50 / 100 ms) and F1 with the sparse recall."""
    import model_app_eval as mae
    ref = json.loads(mae.LAYLA[1].read_text())
    ln = [{"t": n["t"], "pitch": te.OPEN_MIDI[n["s"]] + n["f"], "string": n["s"], "fret": n["f"], "dur": None} for n in ref["tab"]]
    spans = te.runs_to_spans(sorted(n["t"] for n in ln), 1.0, 0.1)
    sparse = te.make_tab(ln, video_id=LAYLA, source="lesson_key_chart", full_spans=None, sparse=True)
    phr = te.make_tab(ln, video_id=LAYLA, source="lesson_key_chart", full_spans=spans, sparse=False)
    pt = te.make_tab([{"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur")} for n in notes], video_id=LAYLA, source="det")
    ev, ev2 = te.evaluate(sparse, pt, offset=0.0), te.evaluate(phr, pt, offset=0.0)
    o = {"notes": len(notes)}
    for tol in ("50ms", "100ms"):
        r = ev["note_detection"]["by_tol"][tol]["recall"]
        p = ev2["note_detection"]["by_tol"][tol]["precision"] or {}
        f = 2 * p["p"] * r["p"] / (p["p"] + r["p"]) if p.get("p") and r["p"] else 0.0
        o[tol] = {"recall": r, "precision_in_phrases": p, "f1": round(f, 4)}
    return o


def tx_file(var, vid):
    det, _, d = VARIANTS[var]
    return d / f"{vid}.{det}.json"


def report():
    import model_app_eval as mae
    samples = [s["id"] for s in json.loads((ROOT / "app/samples.json").read_text())["samples"]]
    out = {"what": __doc__.split("\n\n")[0].strip(), "variants": {}, "layla": {}, "notes_per_second": {}}
    for var in VARIANTS:
        c = cfg_of(var)
        det = tx.get_detector(c["detector"], c)
        out["variants"][var] = {k: v for k, v in det.info().items() if k in ("name", "version", "settings", "run", "weights_sha256", "onset_thr", "frame_thr", "midi_range", "code_commit")}
    for var in VARIANTS:
        t = json.loads(tx_file(var, LAYLA).read_text())
        lk = mae.layla(t)["lesson_licks_sparse"]
        out["layla"][var] = {"note_recall_50ms": lk["note_recall_50ms"], "position_exact_on_matched": lk["position_exact_on_matched"],
                             "end_to_end_exact_string_fret": lk["end_to_end_recall"],
                             "raw_notes_end_to_end": mae.layla(mae.notes_variant(t, "raw"))["lesson_licks_sparse"]["end_to_end_recall"],
                             "phrases_pipeline_notes": phrase_precision(t["notes"]),
                             "phrases_raw_notes": phrase_precision(t["raw_notes"])}
    for vid in samples:
        row = {}
        for var in VARIANTS:
            f = tx_file(var, vid)
            if not f.exists():
                row[var] = None
                continue
            t = json.loads(f.read_text())
            d = float(t["duration"])
            row[var] = {"duration_s": round(d, 1), "notes": len(t["notes"]), "raw_notes": len(t["raw_notes"]),
                        "notes_per_s": round(len(t["notes"]) / d, 3), "raw_notes_per_s": round(len(t["raw_notes"]) / d, 3),
                        "bars": len(t["bars"])}
        if row.get("r6") and row.get("r2-s0"):
            row["r6_over_r2s0_notes"] = round(row["r6"]["notes"] / max(1, row["r2-s0"]["notes"]), 3)
        out["notes_per_second"][vid] = row
    out["dev"] = dev_report()
    p = ROOT / "results/detector-round6-switch.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)
    for var, v in out["layla"].items():
        ph = v["phrases_raw_notes"]["50ms"]
        print(f"layla {var:12s} recall50 {v['note_recall_50ms']['p']} e2e {v['end_to_end_exact_string_fret']['p']} {v['end_to_end_exact_string_fret']['ci95']}"
              f" | raw: R {ph['recall']['p']} P {ph['precision_in_phrases'].get('p')} F1 {ph['f1']}")
    for var, v in (out["dev"].get("by_detector") or {}).items():
        e = v["pipeline"]["end_to_end"]
        print(f"dev {var:12s} e2e R {e['recall']} {e['recall_ci95']} P {e['precision']} F1 {e['f1']} {e['f1_ci95']} nps {v['notes_per_s']}")
    print(json.dumps(out["dev"].get("paired"), indent=1)[:3000])
    for vid, r in out["notes_per_second"].items():
        print(vid, {k: (x["notes_per_s"] if isinstance(x, dict) else x) for k, x in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "report"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args(argv)
    if a.cmd == "dev":
        run_dev(a.variants.split(","))
    else:
        report()


if __name__ == "__main__":
    main()
