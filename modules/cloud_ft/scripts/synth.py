"""Synthetic guitar data: tab cache, clip bank, quick checks.

    python scripts/synth.py tabs                          # train-side lesson phrases -> outputs/cache/synth/tabs_train.json
    python scripts/synth.py bank --name v1 --shards 40 --per 2000 [--part 0/2]   # resumable, one shard at a time
    python scripts/synth.py demo --n 20                   # a few clips as wav files for a look at the waveforms (never played)
    python scripts/synth.py stats --name v1               # ingredient counts of a bank -> results/synth-bank-<name>.json

Outputs under outputs/cache/synth/ are gitignored (audio). results/synth-*.json hold only ids and counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import synth_data as sd  # noqa: E402
from tutortab import synth_score as ss  # noqa: E402
from tutortab import synth_tone as st  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cmd_tabs(a):
    ids = ss.train_tab_ids()
    man = ss.build_tab_cache(sd.TAB_CACHE, ids, log=log)
    out = {"rule": "split_v2 side == train, not in r4b dev/test ids or the 5dc3dc9 snapshot's dev/test, registry accepted == 1 "
                   "and label_usable != 0", "videos": len(man), "phrases": sum(v["phrases"] for v in man.values()),
           "notes": sum(v["notes"] for v in man.values()), "per_video": man}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/synth-tab-sources.json").write_text(json.dumps(out, indent=0))
    log(f"{out['videos']} videos, {out['phrases']} phrases, {out['notes']} notes")


def cmd_bank(a):
    bank = sd.SYN / f"bank_{a.name}"
    bank.mkdir(parents=True, exist_ok=True)
    rb = sd.real_backing_ids()
    (bank / "config.json").write_text(json.dumps({"mix": sd.DEFAULT_MIX, "real_backing_ids": rb, "seed": a.seed,
                                                  "per": a.per, "shards": a.shards}, indent=1))
    sources = sd.Sources()
    beds = st.Beds(rb).load()
    log(f"sources: {len(sources.tabs)} tab phrases, {len(sources.gs)} GuitarSet takes; beds: {len(beds.speech)} speech, "
        f"{len(beds.stems)} real stems {rb}")
    part, of = map(int, a.part.split("/"))
    for k in range(a.shards):
        if k % of == part:
            sd.build_shard(bank, k, a.per, a.seed, sources, beds, log=log)
    log("bank part done")


def cmd_demo(a):
    import soundfile as sf
    out = sd.SYN / "demo"
    out.mkdir(parents=True, exist_ok=True)
    sources = sd.Sources()
    beds = st.Beds(sd.real_backing_ids()).load()
    rng = np.random.default_rng(a.seed)
    t = time.time()
    for i in range(a.n):
        y, lab, meta = sd.render_clip(rng, sources, beds)
        sf.write(out / f"demo_{i:02d}.wav", y, sd.SR)
        (out / f"demo_{i:02d}.json").write_text(json.dumps({"meta": meta, "notes": lab}))
        log(i, meta)
    log(f"{(time.time() - t) / a.n * 1000:.0f} ms per clip")


def cmd_stats(a):
    bank = sd.Bank(sd.SYN / f"bank_{a.name}")
    c = {k: Counter() for k in ("src", "kind", "tone", "mix", "style", "proc", "transpose")}
    notes, frets, strings, pitch = 0, Counter(), Counter(), Counter()
    for f in sorted(bank.dir.glob("shard_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            for k in c:
                if k in r:
                    c[k][str(r[k])] += 1
            for n in r["notes"]:
                if n["t"] >= 0:
                    notes += 1
                    frets[min(n["fret"], 24)] += 1
                    strings[n["string"]] += 1
                    pitch[n["pitch"]] += 1
    out = {"clips": len(bank), "hours": round(len(bank) * sd.CLIP_S / 3600, 2), "onsets": notes,
           **{k: dict(v) for k, v in c.items()}, "fret_hist": dict(sorted(frets.items())),
           "string_hist": dict(sorted(strings.items())), "pitch_hist": dict(sorted(pitch.items())),
           "share_fret_ge12": round(sum(v for f, v in frets.items() if f >= 12) / max(1, notes), 4)}
    (ROOT / f"results/synth-bank-{a.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("hist")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tabs")
    p = sub.add_parser("bank"); p.add_argument("--name", default="v1"); p.add_argument("--shards", type=int, default=40)
    p.add_argument("--per", type=int, default=2000); p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--part", default="0/1")
    p = sub.add_parser("demo"); p.add_argument("--n", type=int, default=12); p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("stats"); p.add_argument("--name", default="v1")
    a = ap.parse_args()
    {"tabs": cmd_tabs, "bank": cmd_bank, "demo": cmd_demo, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") is None:
        os.environ["OMP_NUM_THREADS"] = "3"
    main()
