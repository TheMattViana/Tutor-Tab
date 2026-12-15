"""Round 6 label audit: per-video time offset and evidence grade from pitch-specific CQT evidence (no Basic Pitch, no
model output), for every train / dev / test lesson item of the current item set.

    . outputs/cache/runlogs/env6.sh; $P scripts/listen_evidence.py [--worker 0 --workers 2]   # resumable
    . outputs/cache/runlogs/env6.sh; $P scripts/listen_evidence.py --merge                     # -> time_fix + grades

The statistic is the one of scripts/listen_ceiling.py (fundamental + 2nd harmonic rise, minus the +-2/3 semitone
neighbours, TAU from GuitarSet train), vectorized. Pitches are the item's scored pitches, i.e. after the reader shift
(LISTEN_READER_SHIFT) / label fix. Per video:
  best_s  = the shift of the item's reference times (playhead + the item's Basic-Pitch-estimated offset) in +-1 s
            that maximizes the mean pitch-specific evidence;
  lat_s   = the statistic's own latency on exactly-labelled GuitarSet (ceiling.json calibration, ~0.08 s);
  delta_s = best_s - lat_s, the correction to add to the item's times;
  abs_s   = item offset_s + delta_s, the evidence offset relative to the raw playhead label times (positive = labels
            are early), comparable with the registry's time_offset_s once it exists;
  ev50 / null50 / ceil50 at best_s (as listen_ceiling.py), and ev50_0 / ceil50_0 at the item's current times.
A video's own offset is used when its evidence is clear (ceil50 >= MIN_CEIL_FOR_OFFSET and >= 40 scorable notes);
otherwise the channel median abs_s of the videos that pass (else the global median) replaces the BP-based one.

--merge writes outputs/cache/listening/time_fix_r6.json {id: {delta_s, abs_s, source, ceil50, ...}}, consumed by
train_listen.screen_items() when LISTEN_TIME_FIX points to it, and results/listening-evidence.md (channel table).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import listen_ceiling as LC  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

OUT_DIR = ld.CACHE / "evidence_r6"
FIX = ld.CACHE / "time_fix_r6.json"
MD = ROOT / "results/listening-evidence.md"
MIN_CEIL_FOR_OFFSET = 0.2
MIN_NOTES = 40


def spec_vec(M, q0, P, F):
    """Pitch-specific rise for arrays of pitches P and frames F (already clipped / in range)."""
    i = P - q0
    return M[i, F] - (M[i - 3, F] + M[i - 2, F] + M[i + 2, F] + M[i + 3, F]) / 4.0


def video_stats(maps, refs, tau, top50, max_s=1.0):
    M, q0 = maps["w50"], maps["q0"]
    T = M.shape[1]
    P = np.array([n["pitch"] for n in refs])
    t = np.array([n["t"] for n in refs])
    ok = (P >= LC.PMIN) & (P + 6 <= LC.PMAX)          # the tritone null must be scorable too
    P, t = P[ok], t[ok]
    if len(P) < 5:
        return None
    f0 = np.round(t * ld.FPS).astype(int)
    sub = np.arange(0, len(P), max(1, len(P) // 3000))
    K = int(max_s * ld.FPS)
    means = []
    for k in range(-K, K + 1):
        F = np.clip(f0[sub] + k, 0, T - 1)
        means.append(float(spec_vec(M, q0, P[sub], F).mean()))
    kb = int(np.argmax(means)) - K

    def at(k):
        F = np.clip(f0 + k, 0, T - 1)
        r, r0 = spec_vec(M, q0, P, F), spec_vec(M, q0, P + 6, F)
        ev, nu = float((r >= tau).mean()), float((r0 >= tau).mean())
        return ev, nu, LC.corrected(ev, nu, top50)
    ev, nu, c = at(kb)
    ev0, nu0, c0 = at(0)
    return {"n": int(len(P)), "best_s": round(kb / ld.FPS, 4), "ev50": round(ev, 4), "null50": round(nu, 4),
            "ceil50": round(c, 4), "ev50_0": round(ev0, 4), "null50_0": round(nu0, 4), "ceil50_0": round(c0, 4),
            "peak_margin": round(float(max(means) - np.median(means)), 4)}


def items_to_do():
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    reg = TL.registry()
    out = []
    for d in sc:
        role = roles.get(d["id"], "excluded")
        ch = reg.get(d["id"], {}).get("channel") or d["channel"]
        if role == "excluded" or (role == "train" and ch == "Lex Guitar Tabs"):   # Lex: dropped from training
            continue
        out.append((role, ch, d))
    return out


def run_worker(w, nw):
    cal = json.loads((ld.CACHE / "ceiling.json").read_text())
    tau, top50 = cal["tau"], cal["gs_dev_pass"]["ev50"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = items_to_do()
    for j, (role, ch, it) in enumerate(todo):
        if j % nw != w:
            continue
        f = OUT_DIR / f"{it['id']}.json"
        if f.exists():
            continue
        refs, _ = LC.ref_notes(it)
        if not refs:
            continue
        try:
            x = TL.audio_of(it)
        except Exception as e:  # noqa: BLE001
            print("audio fail", it["id"], e, flush=True)
            continue
        st = video_stats(LC.rise_maps(LC.cqt_log(x)), refs, tau, top50)
        if st is None:
            continue
        st.update(id=it["id"], role=role, channel=ch, kind=it["kind"], item_offset_s=it.get("offset_s", 0.0))
        f.write_text(json.dumps(st))
        print(j, role, ch, it["id"], st["best_s"], st["ceil50"], flush=True)


def gs_latency():
    cal = json.loads((ld.CACHE / "ceiling.json").read_text())
    offs = [r["offset_s"] for r in cal["videos"].values() if r["channel"] == "guitarset"]
    return float(np.median(offs))


def merge():
    lat = gs_latency()
    rows = [json.loads(f.read_text()) for f in sorted(OUT_DIR.glob("*.json"))]
    for r in rows:
        r["delta_s"] = round(r["best_s"] - lat, 4)
        r["abs_own_s"] = round(r["item_offset_s"] + r["delta_s"], 4)
        r["clear"] = bool(r["ceil50"] >= MIN_CEIL_FOR_OFFSET and r["n"] >= MIN_NOTES)
    by = defaultdict(list)
    for r in rows:
        if r["clear"]:
            by[r["channel"]].append(r["abs_own_s"])
    glob_med = float(np.median([r["abs_own_s"] for r in rows if r["clear"]]))
    fix = {}
    for r in rows:
        if r["clear"]:
            a, src = r["abs_own_s"], "own"
        elif len(by[r["channel"]]) >= 3:
            a, src = float(np.median(by[r["channel"]])), "channel_median"
        else:
            a, src = glob_med, "global_median"
        fix[r["id"]] = {"delta_s": round(a - r["item_offset_s"], 4), "abs_s": round(a, 4), "source": src,
                        "item_offset_s": r["item_offset_s"], "best_s": r["best_s"], "ceil50": r["ceil50"],
                        "ceil50_0": r["ceil50_0"], "n": r["n"], "role": r["role"], "channel": r["channel"]}
    FIX.write_text(json.dumps({"lat_s": lat, "min_ceil_for_offset": MIN_CEIL_FOR_OFFSET, "global_median_abs_s": glob_med,
                               "videos": fix}, indent=1))
    # channel table
    agg = defaultdict(list)
    for r in rows:
        agg[(r["role"], r["channel"])].append(r)
    q = lambda v, p: round(float(np.quantile(v, p)), 3) if len(v) else ""  # noqa: E731
    lines = ["# Listening model: per-video evidence offsets and grades (round 6 label audit)", "",
             f"Pitch-specific CQT evidence (scripts/listen_ceiling.py statistic, TAU and GuitarSet dev pass from "
             f"ceiling.json), reader shift applied, every non-excluded lesson item. Statistic latency on exact GuitarSet "
             f"labels: {lat:.3f} s (subtracted). abs = evidence offset vs the raw playhead times (positive: labels early); "
             f"item = the Basic-Pitch-estimated offset the items carried; delta = abs - item. Own offset used when "
             f"ceil50 >= {MIN_CEIL_FOR_OFFSET} and n >= {MIN_NOTES}, else the channel median. "
             f"ceil50 is at the evidence offset (as GuitarSet is calibrated); weighted by notes. (ceil50_0 in the json, at the "
             f"item times without the latency, is not comparable and is not shown.)", "",
             "| role | channel | videos | notes | clear | abs p10 | abs p50 | abs p90 | item p50 | delta p50 | ceil50 | videos >= .35 | videos >= .6 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (role, ch), rs in sorted(agg.items()):
        n = sum(r["n"] for r in rs)
        w = lambda k: round(sum(r[k] * r["n"] for r in rs) / n, 3)  # noqa: E731
        ab = [r["abs_own_s"] for r in rs if r["clear"]]
        lines.append(f"| {role} | {ch} | {len(rs)} | {n} | {sum(r['clear'] for r in rs)} | {q(ab, .1)} | {q(ab, .5)} | "
                     f"{q(ab, .9)} | {q([r['item_offset_s'] for r in rs], .5)} | "
                     f"{q([fix[r['id']]['delta_s'] for r in rs], .5)} | {w('ceil50')} | "
                     f"{sum(r['ceil50'] >= .35 for r in rs)} | {sum(r['ceil50'] >= .6 for r in rs)} |")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
    else:
        run_worker(a.worker, a.workers)


if __name__ == "__main__":
    main()
