"""Shape (voicing) accuracy of the arrangement's shape model on GZ2H test lessons -> results/shapes-eval.json.

    PYTHONPATH=src .venv/bin/python scripts/eval_shapes.py [--split test]

Reference: every on-screen shape diagram of a lesson of the split (capo-relative frets, the same extraction and tone
check as scripts/train_arrange.py), in time order, with the on-screen chord name at that moment. The model gets the
sequence of written chord names only and picks one voicing per diagram (ShapeModel.choose: lesson voicings + movable
patterns + position-change cost). Scored per diagram:
  exact       identical frets on all six strings (muted = muted)
  same_notes  same sounding pitch classes and same lowest note, different frets (another voicing of the same chord)
  other       anything else (a different voicing with other tones or bass, e.g. a triad for a seventh)
Baseline: the most frequent lesson voicing of that chord name, no position cost. Lesson-level bootstrap intervals.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from train_arrange import seg_capo  # noqa: E402


def ref_shapes(vid):
    lab = json.loads((cd.CACHE / "labels" / f"lesson_{vid}.json").read_text())
    rows = cd.read_jsonl(cd.SCREEN_DIR / f"{vid}.jsonl")
    chords = [r for r in rows if r["kind"] == "chord"]
    out = []
    for r in sorted((r for r in rows if r["kind"] == "shape"), key=lambda r: r["t"]):
        mid = 0.5 * (r["t"] + r["t_end"])
        nm = [c["name"] for c in chords if c["t"] <= mid < c["t_end"]]
        if not nm:
            continue
        w = cv.parse_name(nm[0])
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
        rel = tuple(rel)
        if bad or not ar.shape_ok(rel, w):
            continue
        out.append((w, rel))
    return out


def sounding(fr):
    ps = [ar.OPEN_MIDI[s] + f for s, f in zip(ar.LOW_FIRST, fr) if f is not None]
    return (frozenset(p % 12 for p in ps), min(ps) % 12 if ps else None)


def grade(est, ref):
    if est is None:
        return "other"
    if tuple(est) == tuple(ref):
        return "exact"
    return "same_notes" if sounding(est) == sounding(ref) else "other"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    _, shape, _ = ar.load_models(ROOT / "models/arrange")
    sides = cd.splits()
    per = {}
    for f in sorted(cd.SCREEN_DIR.glob("*.jsonl")):
        vid = f.stem
        if sides.get(vid) != a.split or not (cd.CACHE / "labels" / f"lesson_{vid}.json").exists():
            continue
        ref = ref_shapes(vid)
        if not ref:
            continue
        written = [w for w, _ in ref]
        est = shape.choose(written)
        base = []
        for w in written:
            c = shape.voicings.get(cv.display(w))
            base.append(max(c, key=lambda x: x[1])[0] if c else None)
        g = {"model": [grade(e["frets"] if e else None, r) for e, (_, r) in zip(est, ref)],
             "most_frequent": [grade(b, r) for b, (_, r) in zip(base, ref)]}
        per[vid] = {k: {c: v.count(c) for c in ("exact", "same_notes", "other")} for k, v in g.items()}
        per[vid]["n"] = len(ref)
        print(vid, per[vid], flush=True)
    rng = np.random.default_rng(0)
    ids = sorted(per)
    summ = {}
    for k in ("model", "most_frequent"):
        summ[k] = {}
        for c in ("exact", "same_notes", "other"):
            h = np.array([per[v][k][c] for v in ids], float)
            n = np.array([per[v]["n"] for v in ids], float)
            bs = [h[j].sum() / n[j].sum() for j in (rng.integers(0, len(ids), len(ids)) for _ in range(1000))]
            summ[k][c] = {"share": round(float(h.sum() / n.sum()), 4),
                          "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    out = {"what": __doc__.strip().split("\n\n")[1], "split": a.split, "lessons": len(ids),
           "diagrams": int(sum(per[v]["n"] for v in ids)), "train_lessons": shape.d.get("train_lessons"),
           "summary": summ, "per_lesson": per}
    (ROOT / "results/shapes-eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
