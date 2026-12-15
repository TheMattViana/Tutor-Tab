"""Transcribe-by-ear & ergonomic playability metrics on dev (12 Grade-A lessons + GuitarSet-04).

Separates:
  1. Pitch+timing F1 (+-50 ms / +-100 ms): "does it sound right?"
  2. Exact (string, fret) F1: strict reference-tab match
  3. Alternative-fingering share: matched-pitch notes on a different string/fret
  4. Ergonomic playability (vs. human reference tab):
     - chord_stretch_gt4_pct: simultaneous chords (within 40 ms) whose fretted span > 4 frets
     - mean_fret_jump / p90_fret_jump: consecutive fretted-note jumps within 0.5 s
     - same_string_overlap_rate: fraction of consecutive same-string notes that overlap by > 20 ms
     - ergonomic_alt_pct: share of alternative-fingering notes with jump <= 4 frets and no same-string collision
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import kong_e2e_sweep as K  # noqa: E402
import kong_ensemble_eval as KE  # noqa: E402
import kong_r4_eval as KR4  # noqa: E402

SW = K.SW


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def playability_stats(notes: list[dict]) -> dict:
    """Ergonomic metrics on a sorted list of fingered notes ({t, dur, pitch, string, fret})."""
    ns = [n for n in sorted(notes, key=lambda x: (x["t"], x["pitch"]))
          if n.get("string") is not None and n.get("fret") is not None]
    if not ns:
        return {"n_notes": 0}
    # 1. Consecutive fretted jumps within 0.5 s
    jumps = []
    prev_f = None
    prev_t = None
    for n in ns:
        f = int(n["fret"])
        if f > 0:
            if prev_f is not None and (n["t"] - prev_t) <= 0.5:
                jumps.append(abs(f - prev_f))
            prev_f, prev_t = f, n["t"]
    # 2. Simultaneous chord stretch (> 4 frets among fretted notes within 40 ms)
    chords = []
    i = 0
    while i < len(ns):
        j = i + 1
        while j < len(ns) and ns[j]["t"] - ns[i]["t"] <= 0.04:
            j += 1
        grp = [int(x["fret"]) for x in ns[i:j] if int(x["fret"]) > 0]
        if len(grp) >= 2:
            chords.append(max(grp) - min(grp))
        i = j
    # 3. Same-string overlaps (> 20 ms)
    by_s = {}
    ov = pairs = 0
    for n in ns:
        s = int(n["string"])
        if s in by_s:
            pairs += 1
            prev_end = by_s[s]["t"] + max(float(by_s[s].get("dur") or 0.05), 0.0)
            if prev_end - n["t"] > 0.02:
                ov += 1
        by_s[s] = n
    return {
        "n_notes": len(ns),
        "mean_fret_jump": round(float(np.mean(jumps)), 3) if jumps else 0.0,
        "p90_fret_jump": round(float(np.percentile(jumps, 90)), 2) if jumps else 0.0,
        "jump_gt4_pct": round(100.0 * float(np.mean([x > 4 for x in jumps])), 2) if jumps else 0.0,
        "n_chords": len(chords),
        "chord_stretch_gt4_pct": round(100.0 * float(np.mean([x > 4 for x in chords])), 2) if chords else 0.0,
        "same_string_overlap_pct": round(100.0 * ov / max(1, pairs), 2),
    }


def eval_system(ctx, pool, name: str, notes_fn) -> dict:
    grade_a = [it for it in ctx.items if it["kind"] == "screen"
               and ctx.letters.get(it["id"]) == "A"
               and it["id"] not in SW.S.EXCL and ctx.channel(it) not in SW.S.DROP_CHANNELS]
    gs_items = [it for it in ctx.items if it["kind"] == "guitarset"]

    def run_group(items):
        det_f1s, e2e_f1s, alt_rates, erg_alt_rates = [], [], [], []
        all_pred_notes, all_ref_notes = [], []
        for it in items:
            raw_notes = notes_fn(it)
            if raw_notes is not None and it["kind"] == "screen":
                raw_notes = ctx.TL.notes_in_windows(raw_notes, ctx.TL.merged_windows(it["spans"], 3.0))
            ref = ctx.TL.ref_tab(it, standard_pitch=True)["notes"]
            if it["kind"] == "screen":
                ref = [n for n in ref if SW.S.in_spans(n["t"], it["spans"])]
            # Finger predictions through pool
            if raw_notes is None:
                # Reference tab itself
                pred = [dict(n) for n in ref]
            else:
                pred = pool.tab(it, raw_notes)
                if it["kind"] == "screen":
                    pred = [n for n in pred if SW.S.in_spans(n["t"], it["spans"])]
            all_pred_notes.extend(pred)
            all_ref_notes.extend(ref)
            matches = SW.S.match_notes(ref, pred, 0.05)
            n_m = len(matches)
            p_d = n_m / max(1, len(pred))
            r_d = n_m / max(1, len(ref))
            det_f1s.append(2 * p_d * r_d / max(1e-9, p_d + r_d))
            exact = 0
            alts = 0
            erg_alts = 0
            # Build local jump map on pred for ergonomic-alternative check
            pred_by_idx = {j: n for j, n in enumerate(pred)}
            for i_r, i_p in matches:
                rn, pn = ref[i_r], pred_by_idx[i_p]
                if (rn.get("string"), rn.get("fret")) == (pn.get("string"), pn.get("fret")):
                    exact += 1
                else:
                    alts += 1
                    # Check if this alternative fingering is locally ergonomic (jump <= 4 frets to nearest fretted neighbor)
                    pf = int(pn["fret"]) if pn.get("fret") is not None else 0
                    ok = True
                    if pf > 0:
                        for nb in (pred[i_p - 1] if i_p > 0 else None, pred[i_p + 1] if i_p + 1 < len(pred) else None):
                            if nb and abs(nb["t"] - pn["t"]) <= 0.5 and (nb.get("fret") or 0) > 0:
                                if abs(int(nb["fret"]) - pf) > 4:
                                    ok = False
                    if ok:
                        erg_alts += 1
            p_e = exact / max(1, len(pred))
            r_e = exact / max(1, len(ref))
            e2e_f1s.append(2 * p_e * r_e / max(1e-9, p_e + r_e))
            if n_m:
                alt_rates.append(100.0 * alts / n_m)
            if alts:
                erg_alt_rates.append(100.0 * erg_alts / alts)
        return {
            "n_items": len(items),
            "pitch_timing_f1_50ms": round(float(np.mean(det_f1s)), 4),
            "exact_string_fret_f1": round(float(np.mean(e2e_f1s)), 4),
            "alt_fingering_pct_of_matched": round(float(np.mean(alt_rates)), 2) if alt_rates else 0.0,
            "ergonomic_pct_of_alts": round(float(np.mean(erg_alt_rates)), 2) if erg_alt_rates else 0.0,
            "playability": playability_stats(all_pred_notes),
        }

    t0 = time.time()
    out = {"grade_A_lessons": run_group(grade_a), "guitarset_04": run_group(gs_items)}
    log(f"{name} ({time.time() - t0:.0f}s): A pitch={out['grade_A_lessons']['pitch_timing_f1_50ms']:.4f} "
        f"e2e={out['grade_A_lessons']['exact_string_fret_f1']:.4f} "
        f"erg_alt={out['grade_A_lessons']['ergonomic_pct_of_alts']:.1f}% "
        f"jump={out['grade_A_lessons']['playability']['mean_fret_jump']} "
        f"ov={out['grade_A_lessons']['playability']['same_string_overlap_pct']}% | "
        f"GS pitch={out['guitarset_04']['pitch_timing_f1_50ms']:.4f} e2e={out['guitarset_04']['exact_string_fret_f1']:.4f}")
    return out


def main():
    ctx = K.Ctx(K.GH / "gta-mix")
    pool_r3 = ctx.pool
    pool_r4 = KR4.make_r4_pool(ctx.E, K.GH / "gta-model/models/playing_model_r4")

    systems = [
        ("human_reference_tab", pool_r3, lambda it: None),
        ("r7 + r3", pool_r3, lambda it: K.r7_notes(ctx, it)),
        ("kong_mix_s0 (0.2/0.2) + r3", pool_r3,
         lambda it: KE.decode_capped(KE.load_ensemble_probs(["kong_mix_v1_s0"], it["id"]), 0.2, 0.2, None, ctx.windows(it))),
        ("kong_mix_s0 (0.2/0.97) + r3", pool_r3,
         lambda it: KE.decode_capped(KE.load_ensemble_probs(["kong_mix_v1_s0"], it["id"]), 0.2, 0.97, None, ctx.windows(it))),
        ("kong_sep_s0 (0.15/0.999) + r4", pool_r4,
         lambda it: KE.decode_capped(KE.load_ensemble_probs(["kong_sep_v1_s0"], it["id"]), 0.15, 0.999, None, ctx.windows(it))),
        ("kong_ens_all3 (0.175/0.99) + r4", pool_r4,
         lambda it: KE.decode_capped(KE.load_ensemble_probs(["kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"], it["id"]),
                                     0.175, 0.99, None, ctx.windows(it))),
    ]

    res = {"protocol": "dev-only transcribe-by-ear & ergonomic playability metrics (12 Grade-A dev lessons + GuitarSet-04)",
           "systems": {}}
    for name, pool, fn in systems:
        res["systems"][name] = eval_system(ctx, pool, name, fn)

    dst = HERE / "results" / "kong-playability-dev.json"
    dst.write_text(json.dumps(res, indent=1))
    log("->", dst)


if __name__ == "__main__":
    main()
