"""Choose the chroma level normalization (tutortab.chord_data.chroma gamma) on dev only.

    PYTHONPATH=src .venv/bin/python scripts/chroma_level.py

Metric: for every labelled chord span of the dev lessons and GuitarSet dev player (04), is the labelled chord the
best-fitting template (span-mean chroma) among that item's own chord vocabulary? Compared: the old fixed
log1p(1000 C) and log1p(gamma C / p99(C)) for several gamma. Also each with the input scaled by 1e-3 and 1e3 (a
quieter / louder recording), which a level-invariant chroma must not care about. Writes results/chroma-level.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402

GAMMAS = [None, 0.1, 1.0, 10.0, 100.0]


def top1(C, spans, vocab, gamma):
    ch = cd.chroma(C, gamma=gamma)
    V = np.stack([cd.template(c) for c in vocab])
    hit = 0
    for s in spans:
        a, b = int(s["t"] * cd.FPS), max(int(s["t"] * cd.FPS) + 1, int(s["t_end"] * cd.FPS))
        m = ch[a:b].mean(0)
        hit += vocab[int(np.argmax(V @ m))] == tuple(s["chord"])
    return hit, len(spans)


def main():
    sides = cd.splits()
    res = {}
    for gamma in GAMMAS:
        for scale in (1.0, 1e-3, 1e3):
            acc = {"lesson": [0, 0], "gs": [0, 0]}
            for p in sorted((cd.CACHE / "labels").glob("*.json")):
                lab = json.loads(p.read_text())
                sp = lab["split"] if lab["kind"] == "gs" else sides.get(lab["id"])
                if sp != "dev":
                    continue
                spans = [s for s in lab["spans"] if s["chord"][0] is not None and s["t_end"] - s["t"] >= 0.3]
                vocab = sorted({tuple(s["chord"]) for s in spans}, key=str)
                if len(vocab) < 2:
                    continue
                C = np.load(cd.feat_path(p.stem)).astype(np.float32) * scale
                h, n = top1(C, spans, vocab, gamma)
                acc[lab["kind"]][0] += h
                acc[lab["kind"]][1] += n
            res[f"gamma={gamma}|scale={scale:g}"] = {k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items()} | \
                {"n_spans": {k: v[1] for k, v in acc.items()}}
            print(gamma, scale, res[f"gamma={gamma}|scale={scale:g}"], flush=True)
    out = {"metric": __doc__.strip().split("\n\n")[1], "gamma=None": "old fixed log1p(1000 C)", "results": res,
           "chosen": cd.CHROMA_GAMMA}
    (ROOT / "results/chroma-level.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
