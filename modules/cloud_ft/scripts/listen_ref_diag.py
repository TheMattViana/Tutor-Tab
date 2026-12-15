"""Reference diagnostic for the lesson dev videos (inference only): is low printed-tab dev F1 the references or the model?

    LISTEN_ITEMS=items_r4 LISTEN_SPLIT=v2 LISTEN_SNAPSHOT=outputs/cache/listening/snap_40a91e0 \
    python scripts/listen_ref_diag.py --run r4-s0 --out outputs/cache/listening/ref_diag_dev.json

Per dev video and detector (Basic Pitch on the mix; the run's best.pt decoded at onset ON_THR / frame FR_THR, the
epoch-selection point for on-screen dev):
  * F1 inside the labeled spans at +-50/100/200 ms, with offset 0 and with the best single global offset (+-1 s,
    tab_eval.estimate_offset, the harness default);
  * F1 at +-50 ms against the cleaner's per-run aligned references (all labels, aligned times; nothing dropped) and
    against the cleaned references (dropped labels removed);
  * pitch check: for every reference note, the detected notes within +-50 ms (after the global offset) of any pitch;
    histogram of detected - labeled pitch in [-24, 24], modal shift, share at 0, share at +-12;
  * density: labeled vs detected notes per second inside the spans.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import listen_clean as C  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import label_clean as LC  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402

ON_THR, FR_THR = 0.85, 0.3


def f1_in(ref, pred, spans, tol, off):
    r = [n for n in ref if te.in_spans(n["t"], spans)]
    p = [n for n in pred if te.in_spans(n["t"] - off, spans)]
    k = len(te.match_notes(r, p, tol, off))
    P = k / len(p) if p else 0.0
    R = k / len(r) if r else 0.0
    return round(2 * P * R / (P + R), 4) if P + R else 0.0, round(P, 4), round(R, 4)


def pitch_hist(ref, pred, off, tol=0.05):
    pt = np.array([n["t"] for n in pred]) if pred else np.zeros(0)
    pp = np.array([n["pitch"] for n in pred]) if pred else np.zeros(0)
    h = Counter()
    for n in ref:
        m = np.abs(pt - (n["t"] + off)) <= tol
        for d in (pp[m] - n["pitch"]):
            if -24 <= d <= 24:
                h[int(d)] += 1
    tot = sum(h.values())
    if not tot:
        return {"pairs": 0}
    mode = max(h, key=h.get)
    return {"pairs": tot, "mode": mode, "share_mode": round(h[mode] / tot, 3), "share_0": round(h[0] / tot, 3),
            "share_pm12": round((h[12] + h[-12]) / tot, 3),
            "top": [[d, round(c / tot, 3)] for d, c in h.most_common(5)]}


def main():
    from tutortab.listen_model import decode, load
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r4-s0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = TL.device()
    import report_listen as RL
    _, tk, gz = TL.dev_items(with_gz=True)
    model = load(TL.CK / a.run / "best.pt", dev)[0]
    reg = TL.registry()
    rows = []
    for it in tk + gz:
        ref = TL.ref_tab(it)["notes"]
        spans = it["spans"]
        x = ld.audio_mmap("yt_" + it["id"], Path(it["audio_src"]))
        notes = [{"t": n.get("t_label", n["t"]), "pitch": n["pitch"]} for n in it["notes"]]
        cl, cst = LC.clean_windowed(notes, C.screen_runs_of(it), x, spans)
        ref_al = [{"t": c["t"], "pitch": c["pitch"]} for c in cl]
        ref_cl = [r for r, c in zip(ref_al, cl) if c["keep"]]
        on, fr, ws = TL.predict_item(model, it, dev)
        dets = {"basic_pitch": TL.notes_in_windows(RL.bp_notes(it), TL.merged_windows(spans, 3.0)),
                a.run: TL.notes_in_windows(decode(on.astype(np.float32), fr.astype(np.float32), ON_THR, FR_THR), ws)}
        span_s = sum(b - q for q, b in spans)
        row = {"id": it["id"], "channel": reg.get(it["id"], {}).get("channel", it["channel"]),
               "style": reg.get(it["id"], {}).get("style"), "labels": len(ref), "span_s": round(span_s, 1),
               "label_rate": round(len(ref) / max(span_s, 1e-6), 2), "tuning_shift": it.get("tuning_shift"),
               "cleaner": {k: cst[k] for k in ("drop_share", "moved_abs_median_ms", "share_moved_gt_50ms")}, "det": {}}
        for name, pred in dets.items():
            off = te.estimate_offset(ref, pred, max_offset=1.0, tol=0.05)["offset_s"]
            off_al = te.estimate_offset(ref_al, pred, max_offset=0.3, tol=0.05)["offset_s"]
            d = {"global_offset_s": off,
                 "det_rate": round(sum(te.in_spans(n["t"] - off, spans) for n in pred) / max(span_s, 1e-6), 2)}
            for tol in (0.05, 0.1, 0.2):
                d[f"f1_{int(tol * 1000)}_off0"] = f1_in(ref, pred, spans, tol, 0.0)[0]
                d[f"f1_{int(tol * 1000)}"] = f1_in(ref, pred, spans, tol, off)
            d["f1_50_aligned"] = f1_in(ref_al, pred, spans, 0.05, off_al)
            d["f1_50_cleaned"] = f1_in(ref_cl, pred, spans, 0.05, off_al)
            d["pitch"] = pitch_hist(ref, pred, off)
            row["det"][name] = d
        rows.append(row)
        b, m = row["det"]["basic_pitch"], row["det"][a.run]
        print(it["id"], row["channel"], row["labels"], "rate", row["label_rate"], "| BP f1", b["f1_50"][0],
              b["f1_200"][0], "al", b["f1_50_aligned"][0], "pitch", b["pitch"].get("mode"), b["pitch"].get("share_0"),
              "| r4 f1", m["f1_50"][0], m["f1_200"][0], "al", m["f1_50_aligned"][0], "pitch", m["pitch"].get("mode"),
              m["pitch"].get("share_0"), "rates", b["det_rate"], m["det_rate"], flush=True)
        del x, on, fr
    Path(a.out).write_text(json.dumps({"run": a.run, "on_thr": ON_THR, "fr_thr": FR_THR, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
