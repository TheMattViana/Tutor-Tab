"""Validate the model-labelled weak-label route against the on-screen route -> results/weak-route-agreement.json.

    PYTHONPATH=src .venv/bin/python scripts/weak_route_check.py

For every original labelled by both routes (outputs/cache/chords/weak/ = lesson on-screen chord names aligned to the
original; outputs/cache/chords/weak_model/ = the chord model's own reading of the lesson audio aligned the same way):
  agreement   share of the seconds both routes label where root and major/minor class agree (20 Hz grid)
  overlap     seconds both label / seconds the on-screen route labels
Also, per route, the listening-free chroma check of the kept spans (weak_align.label_check: is the label the
best template of the span among the song's labels; top-1 / top-2), so routes without an on-screen reference
(Swiftlessons, other channels) get the same check.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402

GRID = 0.05


def grid_labels(spans, T):
    lab = [None] * T
    for a, b, c in spans:
        for i in range(int(a / GRID), min(T, int(b / GRID))):
            lab[i] = (c[0], cv.majmin_class(c[1]))
    return lab


def main():
    A, B = cd.CACHE / "weak", cd.CACHE / "weak_model"
    per = {}
    for pb in sorted(B.glob("orig_*.json")):
        pa = A / pb.name
        if not pa.exists():
            continue
        ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
        if not ja.get("verified") or not ja["spans"] or not jb["spans"]:
            continue
        T = int(max(s[1] for s in ja["spans"] + jb["spans"]) / GRID) + 2
        la, lb = grid_labels(ja["spans"], T), grid_labels(jb["spans"], T)
        both = [(x, y) for x, y in zip(la, lb) if x is not None and y is not None]
        na = sum(x is not None for x in la)
        per[ja["original"]] = {"split": ja["split"], "model_verified": jb.get("verified"),
                               "both_s": round(len(both) * GRID, 1), "screen_s": round(na * GRID, 1),
                               "model_s": round(sum(y is not None for y in lb) * GRID, 1),
                               "agreement": round(sum(x == y for x, y in both) / len(both), 4) if both else None,
                               "overlap": round(len(both) / max(1, na), 4)}
        print(ja["original"], per[ja["original"]], flush=True)
    vals = [(v["agreement"], v["both_s"]) for v in per.values() if v["agreement"] is not None]
    pooled = sum(a * s for a, s in vals) / max(1e-9, sum(s for _, s in vals))
    songs = [a for a, _ in vals]
    chroma = {}
    for route, d, rf in (("screen", A, "results/weak-labels.json"), ("model", B, "results/weak-labels-model.json")):
        res = json.loads((ROOT / rf).read_text())["songs"] if (ROOT / rf).exists() else {}
        acc = {}
        for p in d.glob("orig_*.json"):
            j = json.loads(p.read_text())
            r = res.get(j["original"], {})
            chk = r.get("label_check") or {}
            if not (j.get("verified") and chk.get("n")):
                continue
            for key in ("all", r.get("source") or j.get("source") or "unknown"):
                a = acc.setdefault(key, [0.0, 0.0, 0, 0])
                a[0] += chk["top1"] * chk["n"]
                a[1] += chk["top2"] * chk["n"]
                a[2] += chk["n"]
                a[3] += 1
        chroma[route] = {k: {"originals": v[3], "spans_checked": v[2], "top1": round(v[0] / max(1, v[2]), 4),
                             "top2": round(v[1] / max(1, v[2]), 4)} for k, v in acc.items()}
    out = {"what": __doc__.strip().split("\n\n")[0], "songs_both_routes": len(per),
           "agreement_pooled_by_seconds": round(pooled, 4),
           "agreement_per_song": {"median": round(float(np.median(songs)), 4) if songs else None,
                                  "min": round(float(min(songs)), 4) if songs else None,
                                  "share_ge_0.8": round(float(np.mean([a >= 0.8 for a in songs])), 4) if songs else None},
           "chroma_check_by_route": chroma, "per_song": per}
    (ROOT / "results/weak-route-agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_song"}, indent=1))


if __name__ == "__main__":
    main()
