"""Label cleaner (src/tutortab/label_clean.py): calibration, validation and cleaning of every on-screen video.

    python scripts/listen_clean.py calibrate          # GuitarSet players 00-03 with synthetic corruption -> KEEP_Q
    python scripts/listen_clean.py validate --q Q     # GuitarSet player 04 (corrupted and clean) at the fixed Q
    python scripts/listen_clean.py clean --q Q        # every usable on-screen item -> outputs/cache/listening/clean/

Synthetic corruption follows the Three Kings measurements (results round_2 three_kings_diagnosis): labels split
into runs (gap > 2 s or 30 notes); per-run offset N(0, 80 ms), and 10% of runs a large one of +-(0.3..1.0) s;
per-note jitter N(0, 60 ms); 21% of labels get a wrong pitch (+-1, 2, 3, 4, 5 or 7 semitones). GuitarSet times are
otherwise exact, so the true onset of every label is known.
Outputs: outputs/cache/listening/clean_calibration.json, clean_validation.json, clean/<id>.json, clean_stats.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import label_clean as LC  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

OUT = ld.CACHE
CLEAN_DIR = TL.CLEAN_DIR
QS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gs_runs(notes, gap=2.0, max_len=30):
    rid, r, last, k = [], 0, None, 0
    for n in notes:
        if last is not None and (n["t"] - last > gap or k >= max_len):
            r += 1
            k = 0
        rid.append(r)
        last, k = n["t"], k + 1
    return rid


def corrupt(notes, rid, rng):
    offs = {}
    for r in set(rid):
        offs[r] = rng.normal(0, 0.08) if rng.random() > 0.1 else rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
    out = []
    for n, r in zip(notes, rid):
        wrong = rng.random() < 0.21
        p = n["pitch"] + (int(rng.choice([-7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7])) if wrong else 0)
        out.append({"t": n["t"] + offs[r] + rng.normal(0, 0.06), "pitch": p, "t_true": n["t"], "wrong": wrong})
    return out


def score(labels, cleaned):
    ok = [i for i, l in enumerate(labels) if not l["wrong"]]
    bad = [i for i, l in enumerate(labels) if l["wrong"]]
    keep = [c["keep"] for c in cleaned]
    in50_raw = np.mean([abs(labels[i]["t"] - labels[i]["t_true"]) <= 0.05 for i in ok]) if ok else None
    in50_cl = np.mean([abs(cleaned[i]["t"] - labels[i]["t_true"]) <= 0.05 for i in ok]) if ok else None
    kept = [i for i in range(len(labels)) if keep[i]]
    good_kept = [i for i in kept if not labels[i]["wrong"] and abs(cleaned[i]["t"] - labels[i]["t_true"]) <= 0.05]
    good_raw = [i for i in ok if abs(labels[i]["t"] - labels[i]["t_true"]) <= 0.05]
    return {"n": len(labels), "wrong": len(bad), "wrong_dropped": int(sum(not keep[i] for i in bad)),
            "true_dropped": int(sum(not keep[i] for i in ok)), "true": len(ok),
            "true_within_50ms_raw": int(round(in50_raw * len(ok))) if ok else 0,
            "true_within_50ms_aligned": int(round(in50_cl * len(ok))) if ok else 0,
            "usable_raw": len(good_raw), "kept": len(kept), "usable_kept": len(good_kept)}


def agg(rows):
    s = {k: int(sum(r[k] for r in rows)) for k in rows[0]}
    s["wrong_dropped_share"] = round(s["wrong_dropped"] / max(1, s["wrong"]), 4)
    s["true_dropped_share"] = round(s["true_dropped"] / max(1, s["true"]), 4)
    s["true_within_50ms_raw_share"] = round(s["true_within_50ms_raw"] / max(1, s["true"]), 4)
    s["true_within_50ms_aligned_share"] = round(s["true_within_50ms_aligned"] / max(1, s["true"]), 4)
    s["usable_share_raw"] = round(s["usable_raw"] / max(1, s["n"]), 4)            # correct pitch and within 50 ms
    s["usable_share_of_kept"] = round(s["usable_kept"] / max(1, s["kept"]), 4)
    return s


def gs_eval(players, qs, seed=0, limit=None, clean_too=False):
    rng = np.random.default_rng(seed)
    items = [d for d in TL.gs_items() if d["player"] in players]
    items = items[:limit] if limit else items
    rows = {q: [] for q in qs}
    rows_clean = {q: [] for q in qs}
    for it in items:
        notes = sorted(({"t": n["t"], "pitch": n["pitch"]} for n in it["notes"]), key=lambda n: (n["t"], n["pitch"]))
        rid = gs_runs(notes)
        F = LC.features(TL.audio_of(it))
        lab = corrupt(notes, rid, rng)
        order = sorted(range(len(lab)), key=lambda i: (lab[i]["t"], lab[i]["pitch"]))
        lab = [lab[i] for i in order]
        rl = [rid[i] for i in order]
        for q in qs:
            cl, _ = LC.clean([{"t": l["t"], "pitch": l["pitch"]} for l in lab], rl, F=F, keep_q=q)
            rows[q].append(score(lab, cl))
            if clean_too:
                tl = [dict(n, t_true=n["t"], wrong=False) for n in notes]
                cl2, _ = LC.clean(notes, rid, F=F, keep_q=q)
                rows_clean[q].append(score(tl, cl2))
    out = {str(q): {"corrupted": agg(rows[q])} for q in qs}
    if clean_too:
        for q in qs:
            out[str(q)]["uncorrupted"] = agg(rows_clean[q])
    return out, [it["id"] for it in items]


def cmd_calibrate(a):
    res, ids = gs_eval(("00", "01", "02", "03"), QS, seed=0, limit=a.limit)
    for q, v in res.items():
        c = v["corrupted"]
        log(f"q {q}: wrong dropped {c['wrong_dropped_share']} true dropped {c['true_dropped_share']} "
            f"in50 {c['true_within_50ms_raw_share']} -> {c['true_within_50ms_aligned_share']} usable kept {c['usable_share_of_kept']}")
    j = {q: v["corrupted"]["wrong_dropped_share"] - v["corrupted"]["true_dropped_share"] for q, v in res.items()}
    best = max(j, key=j.get)
    out = {"rule": "KEEP_Q = argmax over q of (wrong labels dropped share - true labels dropped share) (Youden J) on "
                   "GuitarSet players 00-03 with synthetic corruption", "chosen_q": float(best), "J": j,
           "by_q": res, "files": ids}
    (OUT / "clean_calibration.json").write_text(json.dumps(out, indent=1))
    log("chosen q", best)


def cmd_validate(a):
    res, ids = gs_eval(("04",), (a.q,), seed=1, clean_too=True)
    (OUT / "clean_validation.json").write_text(json.dumps({"q": a.q, "guitarset_player04": res[str(a.q)], "files": ids}, indent=1))
    log(json.dumps(res))


def screen_runs_of(it):
    """Run index per note of an item, from the spans (one span per run)."""
    rid = []
    for n in it["notes"]:
        t = n.get("t_label", n["t"])
        k = next((i for i, (a, b) in enumerate(it["spans"]) if a - 1e-6 <= t <= b + 1e-6), -1)
        rid.append(k)
    return rid


def cmd_clean(a):
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}
    for it in TL.screen_items():
        f = CLEAN_DIR / f"{it['id']}.json"
        if f.exists() and not a.force:
            stats[it["id"]] = json.loads(f.read_text())["stats"]
            continue
        notes = [{"t": n.get("t_label", n["t"]), "pitch": n["pitch"]} for n in it["notes"]]
        rid = screen_runs_of(it)
        x = ld.audio_mmap("yt_" + it["id"], Path(it["audio_src"]))      # memory map: windows are read on demand
        cl, st = LC.clean_windowed(notes, rid, x, it["spans"], keep_q=a.q)
        del x
        st.update(channel=it["channel"], side=it["side"])
        f.write_text(json.dumps({"id": it["id"], "q": a.q, "settings": {k: getattr(LC, k) for k in
                                 ("RUN_MAX_S", "LOCAL_S", "SNAP_S", "WARP_K", "Z_CLEAR", "Z_CLIP")},
                                 "notes": [{k: c[k] for k in ("t_raw", "t", "pitch", "keep", "evidence", "moved_s", "snapped")}
                                           for c in cl], "stats": st}))
        stats[it["id"]] = st
        log(it["id"], it["channel"], it["side"], {k: st[k] for k in ("n", "drop_share", "moved_abs_median_ms", "share_moved_gt_50ms")})
    by = {}
    for v, s in stats.items():
        b = by.setdefault(s["channel"], {"videos": 0, "n": 0, "kept": 0})
        b["videos"] += 1
        b["n"] += s["n"]
        b["kept"] += s["kept"]
    for b in by.values():
        b["drop_share"] = round(1 - b["kept"] / max(1, b["n"]), 4)
    (OUT / ("clean_stats.json" if CLEAN_DIR.name == "clean" else f"{CLEAN_DIR.name}_stats.json")).write_text(json.dumps({"q": a.q, "by_channel": by, "per_video": stats}, indent=1))
    log(json.dumps(by))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("calibrate", "validate", "clean"))
    ap.add_argument("--q", type=float, default=LC.KEEP_Q)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "validate": cmd_validate, "clean": cmd_clean}[a.cmd](a)


if __name__ == "__main__":
    main()
