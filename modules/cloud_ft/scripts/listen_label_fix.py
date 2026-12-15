"""Label-level tuning/capo fix (rule a) for every registry-accepted video under the frozen snapshot, all three sides.

    LISTEN_SPLIT=v2 LISTEN_SNAPSHOT=outputs/cache/listening/snap_40a91e0 python scripts/listen_label_fix.py

Uses only the tab labels (timed notes in runs, as the items use them; tab pitch = open + fret) and the stored Basic Pitch
notes. No model of ours, no scores. For k in -5..+7: matches_k = same-pitch onset matches at +-50 ms between tab
pitch + k and Basic Pitch, after the best global offset (+-1 s; tab_eval.estimate_offset). k* = argmax (ties: k = 0).
Action: exclude if matches_k* < 5% of labels; transpose (k = k*) if k* != 0, matches_k* >= 1.5 x matches_0 and
matches_k* >= 30; otherwise keep (k = 0). Videos without timed notes in runs, audio or Basic Pitch notes: no_timed_notes /
no_bp. Writes outputs/cache/listening/label_fix_v1.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import fingering as fg  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab.tab_eval import estimate_offset  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

KS = tuple(range(-5, 8))
MARGIN, MIN_N, MIN_SHARE = 1.5, 30, 0.05
OUT = ROOT / "outputs/cache/listening/label_fix_v2.csv"


def tab_notes(vid):
    """(notes, reader, reader_shift). Printed: pitch = written open + fret (the reader's meta pitch_offset is NOT
    applied by the detector loader); GZ2H: pitch already includes the reader's per-section tab_shift."""
    for d, kind in ((ld.GZ_SL_DIR, "gz"), (ld.SL_DIR, "screen")):
        f = d / f"{vid}.jsonl"
        if f.exists():
            rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            if kind == "gz":
                ns = [n for r in fg.runs(ld.gz_notes(rows), ld.RUN_GAP_S, ld.MIN_RUN) for n in r]
                sh = Counter(n["tab_shift"] for n in ns).most_common(1)[0][0] if ns else 0
                return [{"t": n["t"], "pitch": n["pitch"]} for n in ns], "gz2h_reader", int(sh)
            meta = d / f"{vid}.meta.json"
            po = json.loads(meta.read_text()).get("pitch_offset") if meta.exists() else None
            ns = [n for r in ld.screen_runs(rows) for n in r]
            return [{"t": n["t"], "pitch": n["pitch"]} for n in ns], "printed_reader", po
    return None, None, None


def decide(m, n):
    best = max((k for k in KS if k in m), key=lambda k: (m[k], k == 0))
    if m[best] < MIN_SHARE * n:
        return best, "exclude"
    if best != 0 and m[best] >= MARGIN * m[0] and m[best] >= MIN_N:
        return best, "transpose"
    return 0, "keep"


def main():
    reg = TL.registry()
    side = ld.sides_v2()
    rows = []
    for v, r in sorted(reg.items()):
        if r.get("accepted") != "1":
            continue
        rec = {"video_id": v, "side": side.get(v, ""), "channel": r.get("channel", "")}
        notes, reader, rsh = tab_notes(v)
        rec.update(reader=reader, reader_shift=rsh)
        bpf = ld.bp_csv(v)
        if not notes:
            rows.append(dict(rec, action="no_timed_notes"))
            continue
        if bpf is None:
            rows.append(dict(rec, action="no_bp", n_labels=len(notes)))
            continue
        bp = notes_from_basic_pitch_csv(bpf)
        base = rsh if (reader == "gz2h_reader" and rsh is not None) else 0   # k is relative to the loaded pitch
        ks = sorted(set(KS) | ({(rsh or 0) - base} if rsh is not None else set()))
        est = {k: estimate_offset([dict(n, pitch=n["pitch"] + k) for n in notes], bp, max_offset=1.0, tol=0.05)
               for k in ks}
        m = {k: est[k]["matched_at_offset"] for k in ks}
        k, action = decide(m, len(notes))
        best = max((q for q in KS if q in m), key=lambda q: (m[q], q == 0))
        k_abs = k + base
        m_reader = m.get((rsh or 0) - base) if rsh is not None else None
        rows.append(dict(rec, k=k, k_absolute=k_abs, matches_reader=m_reader,
                         reader_share=(round(m_reader / len(notes), 4) if m_reader is not None else ""),
                         k_share=round(m[k] / len(notes), 4),
                         agrees=("" if rsh is None else int(k_abs == rsh)),
                         global_offset_s=est[k]["offset_s"], matches_k=m[k], matches_0=m[0],
                         n_labels=len(notes), best_k=best, best_match_share=round(m[best] / len(notes), 4),
                         action=action))
        print(v, rec["side"], rec["channel"], k, action, m[best], m[0], len(notes), flush=True)
    cols = ["video_id", "side", "channel", "reader", "reader_shift", "k", "k_absolute", "agrees", "k_share",
            "matches_reader", "reader_share", "global_offset_s", "matches_k", "matches_0", "n_labels", "best_k",
            "best_match_share", "action"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    c = Counter((r["side"], r["action"]) for r in rows)
    print(json.dumps({f"{s}/{a}": n for (s, a), n in sorted(c.items())}))


if __name__ == "__main__":
    main()
