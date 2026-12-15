"""ABLATION ONLY: template-HMM teacher labels on train-side originals -> outputs/cache/chords/weak_tmpl/orig_<id>.json.

    PYTHONPATH=src .venv/bin/python scripts/template_teacher.py

Not part of the default recipe. For every train-side original with a verified on-screen weak label
(outputs/cache/chords/weak/), the chroma-template HMM (tutortab.chord_model.template_decode, level-normalised chroma,
p_change / beta from models/chords/c4-notab/decode.json, tuned on dev) labels the whole recording. A template segment
(>= 1 s, not N) is kept when
  - it overlaps an aligned lesson span: only if root and major/minor class agree with that span (agreeing part only);
  - it lies outside every aligned span: only if its root + major/minor class is in the aligned vocabulary
    (the lesson's chords at the aligned transposition).
No madmom output is used anywhere. Writes results/template-teacher.json (counts only).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402

WEAK, OUT = cd.CACHE / "weak", cd.CACHE / "weak_tmpl"
MIN_DUR = 1.0


def mm(c):
    return (c[0], cv.majmin_class(c[1]))


def teacher_spans(tmpl, aligned, min_dur=MIN_DUR):
    """tmpl, aligned: [(t0, t1, chord)]. Returns the kept template spans (see module doc)."""
    vocab = {mm(c) for _, _, c in aligned if c[0] is not None}
    keep = []
    for a, b, c in tmpl:
        if c[0] is None or b - a < min_dur:
            continue
        cur, inside = a, []
        for x, y, d in sorted(aligned):
            lo, hi = max(a, x), min(b, y)
            if hi > lo:
                inside.append((lo, hi, d))
        # outside parts: in the aligned vocabulary
        if mm(c) in vocab:
            for lo, hi, _ in inside:
                if lo - cur >= min_dur:
                    keep.append((cur, lo, c))
                cur = max(cur, hi)
            if b - cur >= min_dur:
                keep.append((cur, b, c))
        # inside parts: agreement with the aligned label
        for lo, hi, d in inside:
            if d[0] is not None and mm(d) == mm(c) and hi - lo >= 0.25:
                keep.append((lo, hi, c))
    return sorted(keep)


def main():
    prm = json.loads((ROOT / "models/chords/c4-notab/decode.json").read_text())["params"]
    OUT.mkdir(parents=True, exist_ok=True)
    summ = {"ablation": True, "teacher": "template_hmm", "tmpl_p_change": prm["tmpl_p_change"],
            "tmpl_beta": prm["tmpl_beta"], "songs": {}}
    for p in sorted(WEAK.glob("orig_*.json")):
        j = json.loads(p.read_text())
        if j.get("split") != "train" or not j.get("use_for_training") or not j.get("spans"):
            continue
        orig = j["original"]
        audio = cd.audio_for(orig)
        if audio is None:
            continue
        C = cd.features(f"rec_{orig}", audio)
        tmpl = cm.template_decode(C, p_change=prm["tmpl_p_change"], beta=prm["tmpl_beta"])
        aligned = [(a, b, tuple(c)) for a, b, c in j["spans"]]
        spans = teacher_spans(tmpl, aligned)
        lab_s = sum(b - a for a, b, _ in spans)
        OUT.joinpath(p.name).write_text(json.dumps({"original": orig, "lesson": j["lesson"], "split": "train",
                                                    "route": "template_teacher", "ablation": True, "verified": True,
                                                    "use_for_training": True,
                                                    "spans": [(a, b, list(c)) for a, b, c in spans]}, default=float))
        summ["songs"][orig] = {"aligned_s": round(sum(b - a for a, b, _ in aligned), 1), "teacher_s": round(lab_s, 1)}
        print(orig, summ["songs"][orig], flush=True)
    v = summ["songs"].values()
    summ["counts"] = {"originals": len(summ["songs"]), "aligned_min": round(sum(x["aligned_s"] for x in v) / 60, 2),
                      "teacher_min": round(sum(x["teacher_s"] for x in v) / 60, 2)}
    (ROOT / "results/template-teacher.json").write_text(json.dumps(summ, indent=1))
    print(summ["counts"])


if __name__ == "__main__":
    main()
