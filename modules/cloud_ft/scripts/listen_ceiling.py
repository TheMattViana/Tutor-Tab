"""Round 6, item 1: how much of each reference can any detector reach? (audible-evidence ceiling, per channel)

    . outputs/cache/runlogs/env4b.sh; python scripts/listen_ceiling.py [--train-per-channel 4]

Detector-free (no Basic Pitch, no model of ours). Audio: constant-Q magnitude (librosa.cqt, 16 kHz, hop 256, 36 bins
per octave, MIDI 28..100). For a note at audio pitch p (after the reader shift / label fix, i.e. the pitch the
item scores against) and time t (the scored reference time), the evidence curve E(f) = log(1 + |CQT|) at the
fundamental plus log(1 + |CQT|) at the second harmonic (p + 12), each the max over +-1 bin (+-1/3 semitone).
The rise in a window W around t: R(f) = E(f) - min(E(f-6 .. f-1)) (energy rising over ~100 ms), maxed over
frames within +-50 ms (+-150 ms: the best +-50 ms value over centre shifts of up to +-100 ms). Pitch-specific evidence = rise at p minus the mean rise at the neighbours p-3, p-2, p+2, p+3,
so broadband attacks, loud passages and strums do not count as evidence for every pitch. A note "has audible
evidence" when its pitch-specific rise >= TAU.

TAU is calibrated on GuitarSet players 00-03 (exact hexaphonic labels): the Youden-J threshold between true notes
and tritone nulls (p + 6, same times) at +-50 ms. Reported: tpr_gs, the share of really-played, exactly-labelled
GuitarSet notes that pass; the null rate on every set; and ceil = (ev - null) / (tpr - null), the null-corrected
share of reference notes that are in the audio relative to perfect labels (tpr = the GuitarSet dev pass rate in the
same window; capped to [0, 1]).

Per video and per channel: n notes; share with evidence at +-150 ms and at +-50 ms (raw and null-corrected);
label coverage (labelled-span seconds / audio seconds); and the precision question: share of in-span audio
onsets not in the reference, measured with Basic Pitch onsets only as a probe of "is something played here that
the reference lacks" (Basic Pitch notes inside spans that match no reference note at +-50 ms / +-150 ms, any octave,
and that themselves have evidence >= TAU).

Output: outputs/cache/listening/ceiling.json (per video + per channel) and results/listening-ceiling.md (table).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

BPO = 36
MIDI0 = 28
NB = BPO * 6 + 36          # MIDI 28 .. 100 (+12 for the second harmonic of the top notes)
LOOKBACK = 6
W150 = int(round(0.15 * ld.FPS))
W50 = int(round(0.05 * ld.FPS))
OUT = ld.CACHE / "ceiling.json"
MD = ROOT / "results/listening-ceiling.md"


def cqt_log(x):
    """log-magnitude CQT, with the recording's global tuning (librosa.estimate_tuning, first 4 minutes) corrected."""
    import librosa
    x = np.asarray(x, np.float32)
    tun = float(librosa.estimate_tuning(y=x[: ld.SR * 240], sr=ld.SR, bins_per_octave=12, resolution=0.01))
    C = np.abs(librosa.cqt(x, sr=ld.SR, hop_length=ld.HOP, tuning=tun,
                           fmin=librosa.midi_to_hz(MIDI0), n_bins=NB, bins_per_octave=BPO))
    return np.log1p(C * 100.0).astype(np.float32)          # (bins, frames)


PMIN, PMAX = MIDI0 + 3, 93                        # scored pitch range (neighbours +-3 and 2nd harmonic stay inside)


def rise_maps(L):
    """For every pitch q in PMIN-2..PMAX+2: E_q(f) (fundamental + 2nd harmonic, max over +-1 bin), the rise
    R_q(f) = E_q(f) - min(E_q(f-LOOKBACK .. f-1)), and its max over +-W50 frames."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    qs = np.arange(PMIN - 3, PMAX + 4)
    Lm = maximum_filter1d(L, 3, axis=0)                    # max over +-1 bin
    b = np.round((qs - MIDI0) * BPO / 12).astype(int)
    E = Lm[b] + Lm[np.minimum(b + BPO, L.shape[0] - 1)]
    lo = minimum_filter1d(E, LOOKBACK, axis=1, origin=(LOOKBACK - 1) // 2)    # min over f-LOOKBACK+1 .. f
    prev = np.concatenate([np.full((len(qs), 1), np.inf, np.float32), lo[:, :-1]], axis=1)   # f-LOOKBACK .. f-1
    R = E - prev
    R[:, 0] = 0.0
    return {"q0": int(qs[0]), "w50": maximum_filter1d(R, 2 * W50 + 1, axis=1)}


def specific(maps, w, p, t):
    """Pitch-specific rise: rise at p minus the mean rise at p-3, p-2, p+2, p+3 (a broadband attack or a loud passage
    raises those too; a note at p raises only p and its harmonics; +-1 semitone is skipped for bends and vibrato)."""
    if p < PMIN or p > PMAX:
        return None
    M = maps[w]
    f = min(M.shape[1] - 1, max(0, int(round(t * ld.FPS))))
    i = p - maps["q0"]
    return float(M[i, f] - (M[i - 3, f] + M[i - 2, f] + M[i + 2, f] + M[i + 3, f]) / 4.0)


def best_offset(maps, notes, max_s=1.0):
    """Global time offset (like the harness's auto offset, +-1 s) that maximizes the mean pitch-specific evidence of
    the reference notes (at most 3000 of them, evenly spaced): detector-free."""
    sub = notes[:: max(1, len(notes) // 3000)]
    best, bo = -1e9, 0.0
    for k in range(-int(max_s * ld.FPS), int(max_s * ld.FPS) + 1):
        o = k / ld.FPS
        v = [specific(maps, "w50", n["pitch"], n["t"] + o) for n in sub]
        m = float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else -1e9
        if m > best:
            best, bo = m, o
    return bo


def spec_w(maps, w, p, t):
    """+-50 ms: the pitch-specific rise with every map maxed over +-50 ms. +-150 ms: the best +-50 ms value over
    centre shifts of up to +-100 ms (so it is >= the +-50 ms value; the null gets the same search)."""
    if w == "w50":
        return specific(maps, "w50", p, t)
    k = int(round(0.1 * ld.FPS))
    v = [specific(maps, "w50", p, t + d / ld.FPS) for d in range(-k, k + 1)]
    v = [x for x in v if x is not None]
    return max(v) if v else None


def note_stats(maps, notes, w):
    r, r0 = [], []
    for n in notes:
        a, b = spec_w(maps, w, n["pitch"], n["t"]), spec_w(maps, w, n["pitch"] + 6, n["t"])
        if a is None or b is None:
            continue
        r.append(a)
        r0.append(b)
    return np.array(r, np.float32), np.array(r0, np.float32)


def ref_notes(it):
    tab = TL.ref_tab(it)
    return [{"t": n["t"], "pitch": n["pitch"]} for n in tab["notes"]], tab.get("full_spans")


def in_spans(t, spans):
    return any(a <= t <= b for a, b in spans)


def unlabelled_onsets(it, refs, spans, L, tau):    # L: rise_maps()
    """Basic Pitch notes inside labelled spans with no reference note of the same pitch class within +-50 / 150 ms,
    and with audible evidence themselves: a probe for played notes the reference lacks."""
    from tutortab.tab_io import notes_from_basic_pitch_csv
    if not it.get("bp_csv"):
        return None
    bp = [n for n in notes_from_basic_pitch_csv(Path(it["bp_csv"])) if in_spans(n["t"], spans)]
    if not bp:
        return None
    from tutortab.tab_eval import estimate_offset
    off = estimate_offset(refs, bp, max_offset=1.0, tol=0.05)["offset_s"]
    rt = np.array([n["t"] for n in refs])
    rpc = np.array([n["pitch"] % 12 for n in refs])
    k50 = k150 = 0
    for n in bp:
        t = n["t"] - off
        near = np.abs(rt - t)
        same = rpc == (n["pitch"] % 12)
        if (same & (near <= 0.05)).any():
            continue
        ev = specific(L, "w50", n["pitch"], n["t"])
        if ev is None or ev < tau:
            continue
        k50 += 1
        if not (same & (near <= 0.15)).any():
            k150 += 1
    return {"bp_in_spans": len(bp), "unlabelled_evident_50": k50, "unlabelled_evident_150": k150}


def calibrate(gs_train):
    """TAU = Youden-J threshold between GuitarSet train true notes and their tritone nulls (+-50 ms window);
    also returns the true-note pass rate at TAU (the 'perfect labels' reference level)."""
    rs, r0s = [], []
    for it in gs_train:
        maps = rise_maps(cqt_log(TL.audio_of(it)))
        ns = [{"t": n["t"], "pitch": n["pitch"]} for n in it["notes"]]
        off = best_offset(maps, ns, 0.2)          # the statistic's own latency (labels are exact)
        r, r0 = note_stats(maps, [dict(n, t=n["t"] + off) for n in ns], "w50")
        rs.append(r)
        r0s.append(r0)
    r, r0 = np.concatenate(rs), np.concatenate(r0s)
    grid = np.quantile(np.concatenate([r, r0]), np.linspace(0.01, 0.99, 197))
    j = [(r >= g).mean() - (r0 >= g).mean() for g in grid]
    tau = float(grid[int(np.argmax(j))])
    return tau, int(len(r)), float((r >= tau).mean()), float((r0 >= tau).mean())


def video_row(it, tau):
    x = TL.audio_of(it)
    maps = rise_maps(cqt_log(x))
    refs, spans = ref_notes(it)
    if not refs:
        return None
    off = best_offset(maps, refs, 1.0 if it["kind"] != "guitarset" else 0.2)    # same search as the harness
    refs = [dict(n, t=n["t"] + off) for n in refs]
    spans = [[a + off, b + off] for a, b in spans] if spans else spans
    r150, n150 = note_stats(maps, refs, "w150")
    r50, n50 = note_stats(maps, refs, "w50")
    if not len(r50):
        return None
    dur = len(x) / ld.SR
    span_s = sum(b - a for a, b in spans) if spans else dur
    row = {"id": it["id"], "offset_s": round(off, 4), "n": int(len(r50)), "audio_s": round(dur, 1), "span_s": round(span_s, 1),
           "coverage": round(span_s / dur, 4),
           "ev150": float((r150 >= tau).mean()), "null150": float((n150 >= tau).mean()),
           "ev50": float((r50 >= tau).mean()), "null50": float((n50 >= tau).mean())}
    if it["kind"] != "guitarset":
        u = unlabelled_onsets(it, refs, spans, maps, tau)
        if u:
            row.update(u)
    return row


def corrected(p, p0, top):
    return max(0.0, min(1.0, (p - p0) / max(1e-6, top - p0)))


def pick_train(per_channel):
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    by = defaultdict(list)
    reg = TL.registry()
    for d in sc:
        if roles.get(d["id"]) == "train":
            by[reg.get(d["id"], {}).get("channel") or d["channel"]].append(d)
    key = lambda d: hashlib.sha256(("ceiling:" + d["id"]).encode()).hexdigest()  # noqa: E731
    return [d for ch in sorted(by) for d in sorted(by[ch], key=key)[:per_channel]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-channel", type=int, default=4)
    ap.add_argument("--gs-cal", type=int, default=24, help="GuitarSet train files for calibration")
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {"videos": {}}
    gs = TL.gs_items()
    gs_tr = [d for d in gs if d["player"] in TL.GS_SPLIT["train"]]
    key = lambda d: hashlib.sha256(("ceiling:" + d["id"]).encode()).hexdigest()  # noqa: E731
    if "tau" not in done:
        done["tau"], done["tau_n"], done["tpr_gs"], done["fpr_gs"] = calibrate(sorted(gs_tr, key=key)[:a.gs_cal])
        OUT.write_text(json.dumps(done))
    tau = done["tau"]
    print("tau", tau, flush=True)
    gs_dev = [d for d in gs if d["player"] in TL.GS_SPLIT["dev"]][:12]
    _, tk, gz = TL.dev_items(with_gz=True)
    reg = TL.registry()
    sets = [("dev", d) for d in gs_dev + tk + gz] + [("train", d) for d in pick_train(a.train_per_channel)]
    for side, it in sets:
        k = f"{side}:{it['id']}"
        if k in done["videos"]:
            continue
        row = video_row(it, tau)
        if row is None:
            continue
        row["side"] = side
        row["channel"] = "guitarset" if it["kind"] == "guitarset" else (reg.get(it["id"], {}).get("channel") or it["channel"])
        done["videos"][k] = row
        OUT.write_text(json.dumps(done))
        print(side, row["channel"], it["id"], round(row["ev150"], 3), round(row["ev50"], 3), flush=True)
    summarize(done)


def summarize(done):
    tau = done["tau"]
    gsd = [r for r in done["videos"].values() if r["channel"] == "guitarset"]
    top150 = sum(r["ev150"] * r["n"] for r in gsd) / max(1, sum(r["n"] for r in gsd))     # GuitarSet dev pass rates:
    top50 = sum(r["ev50"] * r["n"] for r in gsd) / max(1, sum(r["n"] for r in gsd))       # the perfect-label level
    done["gs_dev_pass"] = {"ev50": round(top50, 4), "ev150": round(top150, 4)}
    agg = defaultdict(list)
    for r in done["videos"].values():
        agg[(r["side"], r["channel"])].append(r)
        agg[(r["side"], "ALL lessons" if r["channel"] != "guitarset" else "ALL guitarset")].append(r)
    table = {}
    for (side, ch), rs in sorted(agg.items()):
        n = sum(r["n"] for r in rs)
        w = lambda k: sum(r[k] * r["n"] for r in rs) / n  # noqa: E731
        e150, z150, e50, z50 = w("ev150"), w("null150"), w("ev50"), w("null50")
        bp = sum(r.get("bp_in_spans", 0) for r in rs)
        row = {"videos": len(rs), "notes": n, "ev150": round(e150, 3), "null150": round(z150, 3),
               "ceil150": round(corrected(e150, z150, top150), 3), "ev50": round(e50, 3), "null50": round(z50, 3),
               "ceil50": round(corrected(e50, z50, top50), 3),
               "coverage": round(sum(r["span_s"] for r in rs) / sum(r["audio_s"] for r in rs), 3)}
        if bp:
            row["bp_in_span_unlabelled_evident_50"] = round(sum(r.get("unlabelled_evident_50", 0) for r in rs) / bp, 3)
            row["bp_in_span_unlabelled_evident_150"] = round(sum(r.get("unlabelled_evident_150", 0) for r in rs) / bp, 3)
        table[f"{side}|{ch}"] = row
    done["table"] = table
    OUT.write_text(json.dumps(done, indent=1))
    lines = [f"# Listening model: audible-evidence ceiling (round 6, item 1)", "",
             f"TAU = {tau:.3f} (Youden J, GuitarSet train true notes vs tritone nulls at +-50 ms, {done['tau_n']} notes; "
             f"true-note pass rate {done['tpr_gs']:.3f}, null {done['fpr_gs']:.3f}). "
             "ev = share of reference notes whose pitch-specific rise (fundamental + 2nd harmonic, minus the semitone neighbours) is >= TAU within the window; "
             "null = same at the tritone; ceil = (ev - null) / (tpr - null), tpr = GuitarSet dev pass rate in that window, the null-corrected share relative to "
             "exactly-labelled GuitarSet notes. coverage = labelled-span seconds / audio seconds. unlab = Basic Pitch "
             "notes inside labelled spans with evidence of their own and no reference note of that pitch class "
             "within 50 ms (150 ms), as a share of Basic Pitch notes inside spans.", "",
             "| side | channel | videos | notes | ev150 | null150 | ceil150 | ev50 | null50 | ceil50 | coverage | unlab50 | unlab150 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in table.items():
        side, ch = k.split("|")
        lines.append(f"| {side} | {ch} | {r['videos']} | {r['notes']} | {r['ev150']} | {r['null150']} | {r['ceil150']} | "
                     f"{r['ev50']} | {r['null50']} | {r['ceil50']} | {r['coverage']} | "
                     f"{r.get('bp_in_span_unlabelled_evident_50', '')} | {r.get('bp_in_span_unlabelled_evident_150', '')} |")
    MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
