"""Build the chord model's data cache (features, labels, synthesized backing). Resumable; everything under
outputs/cache/chords/ (gitignored).

    PYTHONPATH=src .venv/bin/python scripts/chord_build.py [--procs 4] [--variants 2]

Writes outputs/cache/chords/inventory.json: every lesson and GuitarSet item with split, label seconds, shift
decisions (capo/tuning check) and the screen-label ids used.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402

LAB = cd.CACHE / "labels"


def _ser(lab):
    out = dict(lab)
    out["spans"] = [{**s, "chord": list(s["chord"])} for s in lab["spans"]]
    return out


def build_one(args):
    kind, ident, variants = args
    t0 = time.time()
    try:
        if kind == "lesson":
            key = f"lesson_{ident}"
            audio = cd.audio_for(ident)
            if audio is None:
                return {"id": ident, "error": "no audio"}
            C = cd.features(key, audio)
            lp = LAB / f"{key}.json"
            if lp.exists():
                lab = json.loads(lp.read_text())
            else:
                lab = cd.lesson_labels(ident, C)
                lab["shapes_n"] = len(lab.pop("shapes"))
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(json.dumps(_ser(lab)))
        else:
            key = f"gs_{ident}"
            C = cd.features(key, cd.gs_audio(ident))
            lp = LAB / f"{key}.json"
            if lp.exists():
                lab = json.loads(lp.read_text())
            else:
                lab = cd.gs_labels(cd.GS_DIR / "annotation" / f"{ident}.jams")
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(json.dumps(_ser(lab)))
        dur = len(C) / cd.FPS
        spans = [{**s, "chord": tuple(s["chord"])} for s in lab["spans"]]
        for v in range(variants):
            bp = cd.feat_path(key, f"bk{v}")
            if bp.exists():
                continue
            rng = np.random.default_rng(cd.item_seed(key, v))
            y, info = cd.synth_backing(dur, spans, rng)
            B = cd.cqt(y)[: len(C)]
            if len(B) < len(C):
                B = np.pad(B, ((0, len(C) - len(B)), (0, 0)))
            np.save(bp.with_suffix(".tmp.npy"), B.astype(np.float16))
            bp.with_suffix(".tmp.npy").rename(bp)
            (cd.CACHE / "feat" / f"{key}.bk{v}.json").write_text(json.dumps(info))
        return {"id": ident, "key": key, "kind": kind, "frames": len(C), "s": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"id": ident, "error": f"{type(e).__name__}: {e}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--variants", type=int, default=2)
    a = ap.parse_args(argv)
    sides = cd.splits()
    jobs = [("lesson", v, a.variants) for v in cd.screen_ids()]
    jobs += [("gs", p.stem, a.variants if cd.gs_split(p.name) != "test" else 0) for p in cd.gs_files()]
    with Pool(a.procs) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(build_one, jobs)):
            res.append(r)
            if "error" in r or i % 25 == 0:
                print(i, r, flush=True)
    inv = {"lessons": {}, "gs": {}, "screen_label_ids": cd.screen_ids(), "built": time.strftime("%Y-%m-%d %H:%M")}
    for r in res:
        if "error" in r:
            continue
        lab = json.loads((LAB / f"{r['key']}.json").read_text())
        secs = sum(s["t_end"] - s["t"] for s in lab["spans"])
        if r["kind"] == "lesson":
            inv["lessons"][r["id"]] = {"split": sides.get(r["id"], "?"), "chord_spans": len(lab["spans"]), "chord_s": round(secs, 1),
                                       "n_s": round(sum(b - a for a, b in lab["n_spans"]), 1),
                                       "segments": lab["segments"]}
        else:
            inv["gs"][r["id"]] = {"split": lab["split"], "chord_s": round(secs, 1), "mode": lab["mode"]}
    inv["errors"] = [r for r in res if "error" in r]
    (cd.CACHE / "inventory.json").write_text(json.dumps(inv, indent=1))
    tot = {}
    for v in inv["lessons"].values():
        tot.setdefault(v["split"], [0, 0, 0])
        tot[v["split"]][0] += v["chord_spans"]
        tot[v["split"]][1] += v["chord_s"]
        tot[v["split"]][2] += 1
    print("lessons by split [spans, seconds, videos]:", tot, "errors:", inv["errors"])


if __name__ == "__main__":
    main()
