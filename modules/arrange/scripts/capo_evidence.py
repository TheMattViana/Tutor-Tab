"""Round 5: capo as a per-recording decision from note evidence -> results/capo-round5.json.

    PYTHONPATH=src .venv/bin/python scripts/capo_evidence.py notes --detector listening_model --split dev
    PYTHONPATH=src .venv/bin/python scripts/capo_evidence.py eval --split dev [--write]

Capo truth (no listening by a person, but checked against the audio by the data engine):
  guitarset  GuitarSet takes: no capo (0)
  gz2h       GZ2H lessons: the on-screen reader's tab_shift on its tuning rows (speech capo where no tab shift),
             duration-weighted mode (gta-video/data/screen_labels/<id>.jsonl)
  printed    printed-tab videos whose reader shift the data engine's audio check agrees with (registry
             shift_check = agree): the reader's pitch_offset; a negative shift is a down-tuning, capo 0
Rules compared: always 0; the name-based rule (arrange.ShapeModel.choose_capo on the chord model's chords); the
evidence rule (tutortab.capo): from the detected notes and the playing model's frets, capo 0 unless a capo c > 0
clearly explains the notes better. Notes are the pipeline's (detector + playing model), cached per detector.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import capo as cp  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

GH = ROOT.parent
NOTES = tx.CACHE / "capo_notes"
DETECTORS = ("listening_model", "basic_pitch")


def gz2h_truth(vid):
    for base in (GH / "gta-video/data/screen_labels", GH / "gta-printed/data/screen_labels"):
        p = base / f"{vid}.jsonl"
        if p.exists():
            w = Counter()
            for line in open(p):
                r = json.loads(line)
                if r.get("kind") == "tuning":
                    s = r.get("tab_shift") if r.get("tab_shift") is not None else r.get("speech_capo")
                    if s is not None:
                        w[max(0, int(s))] += float(r.get("t_end", r["t"])) - float(r["t"])
            return w.most_common(1)[0][0] if w else None
    return None


def items(split):
    out = []
    for j in cd.gs_files():
        if "_comp" in j.name and cd.gs_split(j.name) == split:
            out.append({"key": f"gs_{j.stem}", "group": "guitarset", "audio": cd.gs_audio(j.stem), "truth": 0})
    sides = cd.splits()
    reg = {r["video_id"]: r for r in csv.DictReader(open(GH / "gta-data/data/registry/videos.csv"))}
    seen = set()
    for vid in sorted(set(cd.used_ids()) | {v for v, r in reg.items() if r["channel"] == "GuitarZero2Hero"}):
        side = sides.get(vid) or (reg.get(vid) or {}).get("split")
        if side != split:
            continue
        t = gz2h_truth(vid)
        a = cd.audio_for(vid)
        if t is not None and a is not None:
            out.append({"key": f"lesson_{vid}", "group": "gz2h", "audio": a, "truth": t})
            seen.add(vid)
    for vid, r in sorted(reg.items()):
        if r["split"] != split or r["shift_check"] != "agree" or vid in seen:
            continue
        m = GH / "gta-printed/data/screen_labels" / f"{vid}.meta.json"
        po = json.loads(m.read_text()).get("pitch_offset") if m.exists() else None
        a = cd.audio_for(vid)
        if po is None or a is None:
            continue
        out.append({"key": f"tab_{vid}", "group": "printed", "audio": a, "truth": max(0, int(po)), "shift": int(po)})
    return out


def notes_for(it, det_name, cfg, cache_only=False):
    p = NOTES / det_name / f"{it['key']}.json"
    if p.exists():
        return json.loads(p.read_text())
    if cache_only:
        return None
    cfg = {**cfg, "detector": det_name}
    det = tx.get_detector(det_name, cfg)
    audio = Path(it["audio"])
    key = f"{audio.stem}-{tx.sha256_file(audio)[:16]}"
    raw = det.detect(audio, key)
    pred, _ = tx.fingering_stage(cfg["fingering"], cfg)
    tab = pred.predict(raw, audio, video_id=audio.stem, source_notes=det_name)
    ns = [{"t": round(n["t"], 3), "pitch": int(n["pitch"]), "string": n.get("string"), "fret": n.get("fret")} for n in tab["notes"]]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ns))
    return ns


def name_capo(it, shape):
    """The name-based rule on the chord model's chords over the whole recording (as arrange.build, all chords)."""
    import eval_chords as ec
    from tutortab import chord_model as cm
    run = tx.load_config()["chord_model_run"]
    dec = json.loads((ROOT / run / "decode.json").read_text())
    if not hasattr(name_capo, "net"):
        name_capo.net, _ = cm.load(ROOT / run / "best.pt")
    key = it["key"]
    if not (ec.BEATS / f"{key}.npz").exists():
        return None            # no cached beats for this recording: the rule is not scored on it
    e = {"key": key, "audio": str(it["audio"]), "beats": ec.BEATS / f"{key}.npz"}
    C = cd.features(key, Path(it["audio"]))
    segs = ec.run_chordnet(ec.post_cache(name_capo.net, Path(run).name, key, it["audio"]), e, len(C) / cd.FPS, dec["params"],
                           ec.state_prior(dec["transitions"]), True, Path(run).name)
    chords = []
    for a, b, c in segs or []:
        if c is not None and c[0] is not None:
            chords += [tuple(c)] * max(1, int(round((b - a) / 2.0)))     # weight by length, ~one per 2 s (a bar)
    return shape.choose_capo(chords) if chords else 0


def cmd_notes(a):
    cfg = tx.load_config()
    its = items(a.split)
    for k, it in enumerate(its):
        ns = notes_for(it, a.detector, cfg)
        print(k + 1, len(its), it["key"], it["group"], it["truth"], len(ns), flush=True)


def summarize(rows, pred_key):
    out = {}
    for grp in ("all", "guitarset", "gz2h", "printed"):
        rs = [r for r in rows if grp == "all" or r["group"] == grp]
        rs = [r for r in rs if r.get(pred_key) is not None]
        if rs:
            out[grp] = {"n": len(rs), "acc": round(np.mean([r[pred_key] == r["truth"] for r in rs]), 4),
                        "within1": round(np.mean([abs(r[pred_key] - r["truth"]) <= 1 for r in rs]), 4)}
    return out


def cmd_eval(a):
    from tutortab import arrange as ar
    _, shape, _ = ar.load_models(ROOT / "models/arrange")
    its = items(a.split)
    feats = {}
    rows = []
    for it in its:
        row = {"key": it["key"], "group": it["group"], "truth": it["truth"], "always0": 0}
        for det in DETECTORS:
            ns = notes_for(it, det, None, cache_only=True)
            if ns is not None:
                feats[(it["key"], det)] = cp.capo_features(ns)
        try:
            row["name_rule"] = name_capo(it, shape)
        except Exception as e:  # noqa: BLE001
            row["name_rule"] = None
            row["name_error"] = str(e)[:120]
        rows.append(row)
    grid = [{"w_low": wl, "w_below": wb, "w_open": wo, "margin": m} for wl in (5.0, 20.0) for wb in (1.0, 3.0)
            for wo in (1.0, 3.0) for m in (0.05, 0.1, 0.2, 0.3)]
    trials = []
    for prm in grid:
        for r in rows:
            for det in DETECTORS:
                f = feats.get((r["key"], det))
                r[f"ev_{det}"] = cp.choose(f, prm) if f is not None else None
        res = {det: summarize(rows, f"ev_{det}") for det in DETECTORS}
        trials.append({"params": prm, "acc_listening": res["listening_model"].get("all", {}).get("acc"),
                       "acc_basic_pitch": res["basic_pitch"].get("all", {}).get("acc"), "res": res})
    ok = [t for t in trials if t["acc_listening"] is not None and t["acc_basic_pitch"] is not None]
    best = max(ok, key=lambda t: (min(t["acc_listening"], t["acc_basic_pitch"]), t["acc_listening"])) if ok else None
    if best:
        for r in rows:
            for det in DETECTORS:
                f = feats.get((r["key"], det))
                r[f"ev_{det}"] = cp.choose(f, best["params"]) if f is not None else None
    disagree = [r["key"] for r in rows if r.get("ev_listening_model") is not None and r.get("ev_basic_pitch") is not None
                and r["ev_listening_model"] != r["ev_basic_pitch"]]
    out = {"what": __doc__.strip().split("\n\n")[0], "split": a.split, "items": len(rows),
           "truth": dict(Counter((r["group"], r["truth"]) for r in rows).most_common()) if False else
           {g: dict(Counter(r["truth"] for r in rows if r["group"] == g)) for g in ("guitarset", "gz2h", "printed")},
           "always0": summarize(rows, "always0"), "name_rule": summarize(rows, "name_rule"),
           "evidence": {det: summarize(rows, f"ev_{det}") for det in DETECTORS},
           "evidence_params": best["params"] if best else None,
           "rule": "params: best min over the two detectors of dev accuracy (ties: listening)",
           "detectors_disagree": disagree, "rows": rows, "grid": [{k: t[k] for k in ("params", "acc_listening", "acc_basic_pitch")} for t in trials]}
    p = ROOT / f"results/capo-round5{'' if a.split == 'dev' else '-' + a.split}.json"
    if a.split != "dev":
        prev = json.loads((ROOT / "results/capo-round5.json").read_text())
        out["evidence_params"] = prev["evidence_params"]
        for r in rows:
            for det in DETECTORS:
                f = feats.get((r["key"], det))
                r[f"ev_{det}"] = cp.choose(f, prev["evidence_params"]) if f is not None else None
        out["evidence"] = {det: summarize(rows, f"ev_{det}") for det in DETECTORS}
        out.pop("grid")
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("truth", "always0", "name_rule", "evidence", "evidence_params")}, indent=1))
    print("disagree", disagree)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("notes")
    n.add_argument("--detector", required=True, choices=DETECTORS)
    n.add_argument("--split", default="dev")
    e = sub.add_parser("eval")
    e.add_argument("--split", default="dev")
    a = ap.parse_args(argv)
    {"notes": cmd_notes, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    main()
