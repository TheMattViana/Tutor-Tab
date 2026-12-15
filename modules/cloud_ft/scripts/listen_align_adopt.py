"""Per-video adoption of the cleaner's per-run alignment for r4b_align (train videos only).

    (env4b) python scripts/listen_align_adopt.py

For every training item with cleaned labels (scripts/listen_clean.py clean, outputs/cache/listening/clean_items_r4b/):
s_raw / s_al = share of labels matched by Basic Pitch (same pitch, +-50 ms, after the best global offset within
+-1 s / +-0.3 s) at the raw and at the aligned times. Alignment is adopted when s_al - s_raw >= max(MIN_GAIN,
2 * SE), SE = sqrt(s(1-s)/n) at the pooled share: a gain the video's own label count can resolve. Basic Pitch is a
fixed public detector; no model of ours is used. Writes outputs/cache/listening/align_adopt_r4b.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab.tab_eval import estimate_offset  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

MIN_GAIN = 0.02


def main():
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    rows, adopt = [], []
    for it in sc:
        if roles.get(it["id"]) != "train":
            continue
        f = TL.CLEAN_DIR / f"{it['id']}.json"
        if not f.exists():
            continue
        cl = json.loads(f.read_text())["notes"]
        bp = notes_from_basic_pitch_csv(it["bp_csv"])
        raw = [{"t": c["t_raw"], "pitch": c["pitch"]} for c in cl]
        al = [{"t": c["t"], "pitch": c["pitch"]} for c in cl]
        n = len(cl)
        s_raw = estimate_offset(raw, bp, max_offset=1.0, tol=0.05)["matched_at_offset"] / n
        s_al = estimate_offset(al, bp, max_offset=0.3, tol=0.05)["matched_at_offset"] / n
        p = (s_raw + s_al) / 2
        thr = max(MIN_GAIN, 2 * math.sqrt(max(p * (1 - p), 1e-6) / n))
        ok = s_al - s_raw >= thr
        rows.append({"id": it["id"], "channel": it["channel"], "n": n, "share_raw": round(s_raw, 4),
                     "share_aligned": round(s_al, 4), "gain": round(s_al - s_raw, 4), "margin": round(thr, 4),
                     "adopt": bool(ok)})
        if ok:
            adopt.append(it["id"])
        print(rows[-1], flush=True)
    g = np.array([r["gain"] for r in rows])
    out = {"rule": f"adopt when share_aligned - share_raw >= max({MIN_GAIN}, 2 SE)", "adopt": adopt,
           "n_train": len(rows), "n_adopt": len(adopt),
           "gain_quantiles": {q: round(float(np.quantile(g, q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(g) else {},
           "videos": rows}
    TL.ALIGN_ADOPT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_train", "n_adopt", "gain_quantiles")}))


if __name__ == "__main__":
    main()
