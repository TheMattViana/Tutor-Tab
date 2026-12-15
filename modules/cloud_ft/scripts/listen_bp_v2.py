"""Basic Pitch notes for every registry-accepted video under split v2.1 that has none yet (train, dev, then test).

    python scripts/listen_bp_v2.py [--sides train,dev,test]

Writes outputs/cache/listening/bp_notes/<id>.csv (one of listen_data.BP_DIRS). Basic Pitch is a fixed public
detector: on-screen items use it for the per-video offset and tuning shift, and it is the test baseline.
Resumable (existing CSVs are skipped). The registry is re-read at start.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", default="train,dev,test")
    a = ap.parse_args()
    from transcribe_baseline import run_basic_pitch
    side = ld.sides_v2()
    reg = TL.registry()
    out = ROOT / "outputs/cache/listening/bp_notes"
    for s in a.sides.split(","):
        ids = sorted(v for v, r in reg.items() if r.get("accepted") == "1" and side.get(v) == s)
        for v in ids:
            src = ld.audio_source(v)
            if ld.bp_csv(v) is not None or src is None:
                continue
            if not ((ld.SL_DIR / f"{v}.jsonl").exists() or (ld.GZ_SL_DIR / f"{v}.jsonl").exists()):
                continue
            t0 = time.time()
            try:
                run_basic_pitch(src, out / f"{v}.csv")
                print(time.strftime("%H:%M:%S"), s, v, f"{time.time() - t0:.0f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%H:%M:%S"), s, v, "FAILED", repr(e)[:200], flush=True)


if __name__ == "__main__":
    main()
