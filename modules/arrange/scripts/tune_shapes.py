"""Chord-shape accuracy of the arrangement, end to end, and the shape-selection settings tuned on dev
-> results/shapes-round4.json (+ models/arrange/params.json shape_* keys with --write).

    PYTHONPATH=src .venv/bin/python scripts/tune_shapes.py [--write] [--test]

The full pipeline (config/transcribe.json, cached stages) runs on each recording; the arrangement is then re-run for
each setting of the shape selection (tutortab.arrange shape_* params). The model's shape at a reference moment is the
shape of the chord span covering it (a bar's second chord has its own shape when shape_parts is on).
References (dev for tuning; --test adds GZ2H test lessons and Layla, scored once):
  gz2h       on-screen shape diagrams of GuitarZero2Hero lessons (frets with the lesson's capo -> absolute frets)
  guitarset  GuitarSet comp takes (player 04 = dev): per performed chord segment, the fret each string plays most
             (hexaphonic annotation); segments with >= 3 strings
  layla      the Layla chart's lesson shapes per chart segment (test; two guitars on the record)
Per reference: exact (same absolute frets on all six strings) and loose (same root and quality as the shape the
model fingers, mean fretted position within 2 frets), plus a breakdown: no_shape (lead bar or no chord), root,
quality (e.g. 5 vs maj, 7 vs triad), voicing (right name, other position / strings), exact.
"""
import argparse
import itertools
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import tab_io  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

GRID = {"shape_parts": [False, True], "shape_lead": [False, True],
        "shape_alt": [[], ["5", "maj", "min"]], "shape_alt_pen": [0.5, 1.5],
        "shape_w_un": [0.0, 2.0, 5.0], "shape_w_mis": [0.0, 2.0], "shape_w_pos": [0.0, 3.0]}
BASE = {"shape_parts": False, "shape_lead": False, "shape_alt": [], "shape_alt_pen": 1.0, "shape_w_un": 0.0,
        "shape_w_mis": 0.0, "shape_w_pos": 0.0}
LAYLA = ("Q_L-0Ryhmic", ROOT / "app/charts/layla-unplugged-eric-clapton.json")


def absolute(frets, capo):
    return tuple(None if f is None else f + capo for f in frets)


def pos(frets_abs):
    fr = [f for f in frets_abs if f]
    return float(np.mean(fr)) if fr else 0.0


# ----------------------------------------------------------------------------- references
def gz2h_refs(vid):
    from train_arrange import seg_capo
    lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
    rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
    chords = [r for r in rows if r["kind"] == "chord"]
    out = []
    for r in sorted((r for r in rows if r["kind"] == "shape"), key=lambda r: r["t"]):
        mid = 0.5 * (r["t"] + r["t_end"])
        nm = [c["name"] for c in chords if c["t"] <= mid < c["t_end"]]
        w = cv.parse_name(nm[0]) if nm else None
        capo = seg_capo(lab, mid)
        if not w or w[0] is None or capo is None:
            continue
        rel, bad = [], False
        for st in ar.LOW_FIRST:
            v = r["strings"].get(str(st)) or {}
            if v.get("mark") == "o":
                rel.append(0)
            elif v.get("fret") is None or v.get("mark") == "x":
                rel.append(None)
            else:
                f = int(v["fret"]) - capo
                bad |= f < 0
                rel.append(f)
        if bad or not ar.shape_ok(tuple(rel), w):
            continue
        out.append({"t": float(r["t"]), "t_end": float(r["t_end"]), "chord": cv.transpose(w, capo),
                    "frets": absolute(rel, capo)})
    return out


def gs_refs(jams):
    tab = tab_io.from_guitarset_jams(jams)
    out = []
    for c in tab["chords"]:
        ch = cv.parse_harte(c["name"])
        if not ch or ch[0] is None:
            continue
        ns = [n for n in tab["notes"] if c["t"] <= n["t"] < c["t_end"]]
        fr = []
        for s in ar.LOW_FIRST:
            fs = [n["fret"] for n in ns if n["string"] == s and n["fret"] >= 0]
            fr.append(Counter(fs).most_common(1)[0][0] if fs else None)
        if sum(f is not None for f in fr) >= 3:
            out.append({"t": c["t"], "t_end": c["t_end"], "chord": ch, "frets": tuple(fr)})
    return out


def layla_refs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import model_app_eval as mae
    ref = json.loads(LAYLA[1].read_text())
    rb, shp = ref["beat_times"], ref.get("shapes") or {}
    out = []
    for sg in ref["segments"]:
        fr = (shp.get(sg["chord"]) or {}).get("frets")
        ch = cv.parse_name(sg["chord"])
        if fr and ch:
            out.append({"t": mae.col_time(rb, sg["start_beat"]), "t_end": mae.col_time(rb, sg["end_beat"]), "chord": ch,
                        "frets": tuple(fr)})
    return out


# ----------------------------------------------------------------------------- scoring
def shape_at(bars, t):
    """(sounding shape chord, absolute frets, role) of the chord span covering t, or None."""
    b = next((b for b in bars if b["t"] <= t < b["t_end"]), None)
    if b is None:
        return None, None, None
    c = b.get("chord")
    parts = sorted([x for x in b.get("chords") or [] if x.get("frets")] + ([{**c, "t": b["t"]}] if c and c.get("frets") else []),
                   key=lambda x: x["t"])
    cur = None
    for x in parts:
        if x["t"] <= t + 1e-6:
            cur = x
    cur = cur or (parts[0] if parts else None)
    if not cur:
        return None, None, b.get("role")
    capo = cur.get("capo") or 0
    sc = cv.parse_name(cur.get("shape_name") or cur["name"])
    return (cv.transpose(sc, capo) if sc else None), absolute(cur["frets"], capo), b.get("role")


def grade(ref, bars, t=None):
    t = 0.5 * (ref["t"] + ref["t_end"]) if t is None else t
    sc, fr, role = shape_at(bars, t)
    if fr is None:
        return "no_shape", False, False
    exact = tuple(fr) == tuple(ref["frets"])
    rc = ref["chord"]
    same_root = sc is not None and sc[0] == rc[0]
    same_q = same_root and sc[1] == rc[1]
    loose = same_q and abs(pos(fr) - pos(ref["frets"])) <= 2
    cat = "exact" if exact else ("root" if not same_root else ("quality" if not same_q else "voicing"))
    return cat, exact, loose


def summarize(per):
    n = sum(len(v) for v in per.values())
    cats = Counter(c for v in per.values() for c, _, _ in v)
    return {"refs": n, "files": len(per), "exact": round(sum(e for v in per.values() for _, e, _ in v) / max(1, n), 4),
            "loose": round(sum(lo for v in per.values() for _, _, lo in v) / max(1, n), 4),
            "breakdown": {k: round(cats[k] / max(1, n), 4) for k in ("exact", "voicing", "quality", "root", "no_shape")}}


# ----------------------------------------------------------------------------- pipeline cache
def stage_cache(audio, cfg, cmst, beats_src=None):
    key = f"{Path(audio).stem}-{tx.sha256_file(audio)[:16]}"
    bdst = tx.CACHE / "beats" / f"{key}.npz"
    if beats_src and Path(beats_src).exists() and not bdst.exists():
        bdst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(beats_src, bdst)
    res = tx.transcribe(str(audio), cfg)
    from tutortab import meter
    z = np.load(bdst)
    dact = meter.downbeat_activation(res["beats"], z["downbeat"])
    post = cmst.posteriors(Path(audio), key)
    extra = None
    dec = cmst.decode_params()
    if dec["params"].get("w_fuse", 0) > 0:
        extra = cmst.template_frames(Path(audio), key, float(dec["params"].get("tmpl_beta", 20.0)))
    return res, dact, post, extra


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="store the dev-best shape settings in models/arrange/params.json")
    ap.add_argument("--test", action="store_true", help="also score GZ2H test lessons and Layla once (final settings)")
    ap.add_argument("--reuse", action="store_true", help="take the dev grid from results/shapes-round4.json")
    ap.add_argument("--final", action="store_true",
                    help="round-5 single test pass: GZ2H test + Layla shapes, capo_mode names (round 4) vs the stored "
                         "settings -> results/shapes-round5-test.json")
    ap.add_argument("--capo-modes", action="store_true",
                    help="dev only: shape scores with capo_mode names / zero / evidence (round 5) -> results/shapes-capo-round5.json")
    ap.add_argument("--capo-grid", action="store_true",
                    help="dev only: the stored shape settings plus the note-evidence capo choice (shape_capo_ev) "
                         "-> results/shapes-capo-round4.json; with --write keeps it only if the dev score rises")
    a = ap.parse_args(argv)
    cfg = tx.load_config()
    role, shape, aparams = ar.load_models(ROOT / "models/arrange")
    aparams = {k: v for k, v in aparams.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on")} | \
        (aparams.get("by_detector") or {}).get(cfg["detector"], {})
    aparams.pop("dev_f1", None)
    cmst = tx.ChordModel(cfg)
    dec = cmst.decode_params()
    sides = cd.splits()
    sets = {"gz2h": [], "guitarset": []}
    for vid in cd.used_ids():
        if sides.get(vid) == "dev" and (cd.SCREEN_DIR / f"{vid}.jsonl").exists():
            refs = gz2h_refs(vid)
            if refs:
                sets["gz2h"].append((vid, cd.audio_for(vid), ROOT / "outputs/cache/beats_eval" / f"lesson_{vid}.npz", refs))
    for j in cd.gs_files():
        if "_comp" in j.name and cd.gs_split(j.name) == "dev":
            refs = gs_refs(j)
            if refs:
                sets["guitarset"].append((j.stem, cd.gs_audio(j.stem), ROOT / "outputs/cache/beats_eval" / f"gs_{j.stem}.npz", refs))
    if a.test or a.final:
        if a.final:
            sets = {"gz2h": [], "guitarset": []}
        sets["gz2h_test"] = []
        for vid in cd.used_ids():
            if sides.get(vid) == "test" and (cd.SCREEN_DIR / f"{vid}.jsonl").exists():
                refs = gz2h_refs(vid)
                if refs:
                    sets["gz2h_test"].append((vid, cd.audio_for(vid), ROOT / "outputs/cache/beats_eval" / f"lesson_{vid}.npz", refs))
        sets["layla"] = [(LAYLA[0], cd.audio_for(LAYLA[0]), ROOT / "outputs/cache/beats_eval" / f"rec_{LAYLA[0]}.npz", layla_refs())]
    if a.capo_grid or a.capo_modes:       # capo accuracy: GZ2H dev lessons whose labels give the capo, GuitarSet comp dev (no capo)
        sets["capo"] = []
        for vid in cd.used_ids():
            lf = cd.CACHE / "labels" / f"lesson_{vid}.json"
            if sides.get(vid) != "dev" or not lf.exists():
                continue
            caps = [max(0, int(x["shift"])) for x in json.loads(lf.read_text())["segments"] if x.get("kept")]
            if caps:
                sets["capo"].append((vid, cd.audio_for(vid), ROOT / "outputs/cache/beats_eval" / f"lesson_{vid}.npz",
                                     max(set(caps), key=caps.count)))
    cache = {}
    for sname, items in sets.items():
        for name, audio, bsrc, refs in items:
            cache[(sname, name)] = (stage_cache(audio, cfg, cmst, bsrc), refs)
            print(sname, name, refs if sname == "capo" else len(refs), flush=True)

    def run(params, which):
        per = {}
        for (sname, name), ((res, dact, post, extra), refs) in cache.items():
            if sname not in which:
                continue
            arr = ar.build(res["raw_notes"], res["beats"], dact, res["duration"], post, role=role, shape=shape,
                           params={**aparams, **params}, chord_params=dec["params"], prior=tx.state_prior(dec.get("transitions")),
                           meter_params=cmst.meter_params(), extra=extra)
            if sname == "capo":
                per.setdefault("capo", {})[name] = (arr["info"].get("capo"), refs)
                continue
            if sname == "guitarset" and "capo" in which:
                per.setdefault("capo", {})["gs:" + name] = (arr["info"].get("capo"), 0)
            per.setdefault(sname, {})[name] = [grade(r, arr["bars"]) for r in refs]
        out = {s: summarize(v) for s, v in per.items() if s != "capo"}
        if "capo" in per:
            cp = per["capo"]
            out["capo"] = {"files": len(cp), "acc": round(sum(x == y for x, y in cp.values()) / max(1, len(cp)), 4),
                           "lessons": {k: v for k, v in cp.items() if not k.startswith("gs:")},
                           "gs_nonzero": sorted(k for k, (x, _) in cp.items() if k.startswith("gs:") and x)}
        return out

    if a.final:
        stored = {k: v for k, v in aparams.items() if k.startswith("shape_") or k.startswith("capo_")}
        before = {**stored, "capo_mode": "names"}
        res = {"before (round 4: name-based capo)": run(before, ("gz2h_test", "layla")), "after (stored settings)": run(stored, ("gz2h_test", "layla"))}
        (ROOT / "results/shapes-round5-test.json").write_text(json.dumps(
            {"what": "round-5 single test pass: chord shapes on GZ2H test lessons and Layla", "chord_model": cfg["chord_model_run"],
             "detector": cfg["detector"], "stored": stored, "results": res}, indent=1, default=list))
        print(json.dumps(res))
        return
    if a.capo_modes:
        stored = {k: v for k, v in aparams.items() if k.startswith("shape_")}
        cev = json.loads((ROOT / "results/capo-round5.json").read_text())["evidence_params"]
        rows = {}
        for mode in ("names", "zero", "evidence"):
            r = run({**stored, "shape_capo_ev": 0.0, "capo_mode": mode, "capo_params": cev}, ("gz2h", "guitarset", "capo"))
            rows[mode] = {"score": round(float(np.mean([0.5 * (r[x]["exact"] + r[x]["loose"]) for x in ("gz2h", "guitarset")])), 4),
                          "dev": r}
            print(mode, rows[mode]["score"], {x: (r[x]["exact"], r[x]["loose"]) for x in ("gz2h", "guitarset")}, r["capo"]["acc"], flush=True)
        (ROOT / "results/shapes-capo-round5.json").write_text(json.dumps(
            {"what": "dev shape scores by capo mode (round 5)", "chord_model": cfg["chord_model_run"], "detector": cfg["detector"],
             "evidence_params": cev, "modes": rows}, indent=1, default=list))
        return
    if a.capo_grid:
        stored = {k: v for k, v in aparams.items() if k.startswith("shape_")}
        ctr = []
        for w in (0.0, 0.5, 1.0, 2.0, 4.0):
            for m in ((3.0,) if w == 0 else (3.0, 6.0)):
                prm = {**stored, "shape_capo_ev": w, "shape_capo_margin": m}
                r = run(prm, ("gz2h", "guitarset", "capo"))
                score = float(np.mean([0.5 * (r[x]["exact"] + r[x]["loose"]) for x in ("gz2h", "guitarset")]))
                ctr.append({"params": prm, "score": round(score, 4), "dev": r})
                print(json.dumps({"score": ctr[-1]["score"], "capo_acc": r["capo"]["acc"], "w": w, "margin": m}), flush=True)
        best = max(ctr, key=lambda x: (x["score"], x["dev"]["capo"]["acc"]))
        (ROOT / "results/shapes-capo-round4.json").write_text(json.dumps(
            {"what": "dev: evidence-based capo choice on top of the stored shape settings", "chord_model": cfg["chord_model_run"],
             "rule": "same dev score as the shape grid; ties: capo accuracy", "trials": ctr, "best": best}, indent=1, default=list))
        if a.write and best["score"] > ctr[0]["score"]:
            pf = ROOT / "models/arrange/params.json"
            pj = json.loads(pf.read_text())
            pj.update({k: best["params"][k] for k in ("shape_capo_ev", "shape_capo_margin")})
            pf.write_text(json.dumps(pj, indent=1))
        print("capo best", best["params"], best["score"], best["dev"]["capo"])
        return

    dev = ("gz2h", "guitarset")
    keys = list(GRID)
    trials = []
    prev = ROOT / "results/shapes-round4.json"
    if a.reuse and prev.exists():      # the dev grid of an earlier run (same caches), e.g. to score test once afterwards
        trials = json.loads(prev.read_text())["trials"]
    for vals in ([] if trials else itertools.product(*(GRID[k] for k in keys))):
        prm = dict(zip(keys, vals))
        if not prm["shape_alt"] and prm["shape_alt_pen"] != GRID["shape_alt_pen"][0]:
            continue
        r = run(prm, dev)
        score = float(np.mean([0.5 * (r[s]["exact"] + r[s]["loose"]) for s in dev if s in r]))
        trials.append({"params": prm, "score": round(score, 4), "dev": r})
        print(json.dumps({"score": trials[-1]["score"], **prm}), flush=True)
    base = run(BASE, dev)
    best = max(trials, key=lambda x: x["score"])
    out = {"what": __doc__.strip().split("\n\n")[0], "chord_model": cfg["chord_model_run"], "detector": cfg["detector"],
           "dev_sets": {s: [n for n, *_ in sets[s]] for s in dev}, "rule": "mean over dev sets of (exact + loose) / 2",
           "before": {"params": BASE, "dev": base}, "after": best, "trials": trials}
    if a.test:
        out["test_once"] = {"before": run(BASE, ("gz2h_test", "layla")), "after": run(best["params"], ("gz2h_test", "layla"))}
    (ROOT / "results/shapes-round4.json").write_text(json.dumps(out, indent=1, default=list))
    if a.write:
        pf = ROOT / "models/arrange/params.json"
        pj = json.loads(pf.read_text())
        pj.update(best["params"])
        pj["shapes_tuned_on"] = {s: [n for n, *_ in sets[s]] for s in dev}
        pf.write_text(json.dumps(pj, indent=1))
    print("before", json.dumps(base), "\nafter", json.dumps(best["dev"]), best["params"])
    if a.test:
        print("test", json.dumps(out["test_once"]))


if __name__ == "__main__":
    main()
