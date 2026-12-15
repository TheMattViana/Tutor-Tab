"""Separate original recordings (htdemucs_6s, the separator venv) into a band-mix drop-in backing folder.

    python scripts/bandmix_separate.py [--per-side 35]       # main venv; calls .venv-sep/bin/python -m demucs.separate

Originals: song_pairs.csv rows whose original's only side is train (-> train backing) or dev (-> dev backing), audio on
disk (gta-features/data/audio), at most 10 min, never a test-side original, never Layla (Q_L-0Ryhmic). Order: sha256 of
'bandmix-sep:<id>', first --per-side of each side. Output (gitignored): outputs/cache/bandmix/sep_root/<id>/
{drums,bass,vocals,piano}.wav (16 kHz mono; guitar and other are discarded) and sides.json, written as each song
finishes, so the run resumes. The selected ids go to data/bandmix/sep_sides_v1.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import bandmix as bm  # noqa: E402

GH = ROOT.parent
SEP_PY = ROOT / ".venv-sep/bin/python"
OUT = bm.CACHE / "sep_root"
KEEP = ("drums", "bass", "vocals", "piano")


def pick(per_side):
    pairs = list(csv.DictReader(open(GH / "gta-data/data/registry/song_pairs.csv")))
    sides, dur = {}, {}
    for p in pairs:
        sides.setdefault(p["original_id"], set()).add(p["side"])
        try:
            dur[p["original_id"]] = float(p["original_duration"] or 0)
        except ValueError:
            dur[p["original_id"]] = 0.0
    out = {}
    for side in ("train", "dev"):
        ids = [v for v, s in sides.items() if s == {side} and v not in bm.FORBIDDEN and 0 < dur[v] <= 600
               and next((GH / "gta-features/data/audio").glob(f"{v}.*"), None) is not None]
        ids.sort(key=lambda v: hashlib.sha256(f"bandmix-sep:{v}".encode()).hexdigest())
        for v in ids[:per_side]:
            out[v] = side
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-side", type=int, default=35)
    a = ap.parse_args()
    sel = pick(a.per_side)
    (ROOT / "data/bandmix/sep_sides_v1.json").write_text(json.dumps(
        {"rule": __doc__.split("Originals:")[1].split("Output")[0].strip(), "separator": "htdemucs_6s (demucs 4.1)",
         "stems_kept": KEEP, "sides": sel}, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    sf = OUT / "sides.json"
    done = json.loads(sf.read_text()) if sf.exists() else {}
    for v, side in sel.items():
        if v in done:
            continue
        src = next((GH / "gta-features/data/audio").glob(f"{v}.*"))
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir=bm.CACHE) as td:
            td = Path(td)
            wav = td / f"{v}.wav"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", str(wav)],
                           check=True)
            r = subprocess.run([str(SEP_PY), "-m", "demucs.separate", "-n", "htdemucs_6s", "-d", "mps", "-o", str(td / "sep"),
                                str(wav)], capture_output=True, text=True)
            if r.returncode != 0:
                print(v, "FAILED", r.stderr[-800:], flush=True)
                continue
            sd = td / "sep" / "htdemucs_6s" / v
            dst = OUT / v
            dst.mkdir(exist_ok=True)
            for st in KEEP:
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(sd / f"{st}.wav"), "-ac", "1", "-ar",
                                str(bm.SR), str(dst / f"{st}.wav")], check=True)
            shutil.rmtree(sd)
        done[v] = side
        sf.write_text(json.dumps(done, indent=1))
        print(time.strftime("%H:%M:%S"), v, side, f"{time.time() - t0:.0f}s", flush=True)
    print("SEPDONE", len(done), flush=True)


if __name__ == "__main__":
    main()
