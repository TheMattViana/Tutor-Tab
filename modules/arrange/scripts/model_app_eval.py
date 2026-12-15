"""How the app's sample transcriptions compare with the references we have (for the report; never shown in the app).

    .venv/bin/python scripts/model_app_eval.py   -> results/model-app-samples.json

Scores app/transcriptions/<id>.<detector>.json for each note detector side by side and picks the default detector
(config/transcribe.json "detector") by the higher mean end-to-end recall over the samples that have a reference.

References (test use only, never listed or shown as an answer):
- Layla (Unplugged), Q_L-0Ryhmic: app/charts/layla-unplugged-eric-clapton.json, the lesson-key chart (beats,
  bars and chords read from lessons and anchored to the record; its tab = lesson licks placed on the record,
  sparse). Scored: beat and downbeat F-measure (+-70 ms), time-weighted chord accuracy (tutortab.tab_eval),
  and end-to-end recall on the sparse lick notes.
- Erik Eklund / Three Kings samples: ../gta-printed/data/screen_labels/<id>.jsonl (on-screen tab reader), scored
  with tutortab.tab_eval.evaluate (note detection, position, end to end, playability; offset estimated per file).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab import tab_io  # noqa: E402

TX = ROOT / "app/transcriptions"
SCREEN = ROOT.parent / "gta-printed/data/screen_labels"
LAYLA = ("Q_L-0Ryhmic", ROOT / "app/charts/layla-unplugged-eric-clapton.json")
TOL = 0.07


def f_measure(ref: list, est: list, tol: float = TOL) -> dict:
    """Beat-tracking F-measure: greedy one-to-one matching within +-tol (mir_eval convention, without its 5 s skip)."""
    ref, est = sorted(ref), sorted(est)
    used, hit, j = set(), 0, 0
    for r in ref:
        best = None
        for k in range(max(0, j - 3), len(est)):
            if est[k] > r + tol:
                break
            if k not in used and abs(est[k] - r) <= tol and (best is None or abs(est[k] - r) < abs(est[best] - r)):
                best = k
        if best is not None:
            used.add(best)
            hit += 1
            j = best
    p = hit / len(est) if est else 0.0
    r_ = hit / len(ref) if ref else 0.0
    return {"tol_s": tol, "ref": len(ref), "est": len(est), "matched": hit, "precision": round(p, 4), "recall": round(r_, 4),
            "f": round(2 * p * r_ / (p + r_), 4) if p + r_ else 0.0}


def col_time(beats, c):
    c = float(c)
    if c <= 1:
        return c * beats[0]
    i = int(c)
    if i >= len(beats):
        bl = (beats[-1] - beats[0]) / (len(beats) - 1)
        return beats[-1] + (c - len(beats)) * bl
    return beats[i - 1] + (c - i) * (beats[i] - beats[i - 1])


def layla(tx: dict) -> dict:
    ref = json.loads(LAYLA[1].read_text())
    rb = ref["beat_times"]
    ref_downs = [col_time(rb, c) for c in ref["bars"]]
    chords = [{"t": col_time(rb, s["start_beat"]), "t_end": col_time(rb, s["end_beat"]), "name": s["chord"]} for s in ref["segments"]]
    lick_notes = [{"t": n["t"], "pitch": te.OPEN_MIDI[n["s"]] + n["f"], "string": n["s"], "fret": n["f"], "dur": None} for n in ref["tab"]]
    ref_tab = te.make_tab(lick_notes, chords, video_id=LAYLA[0], source="lesson_key_chart(test reference)", full_spans=None, sparse=True)
    ev = te.evaluate(ref_tab, tx, offset=0.0)
    return {
        "reference": "app/charts/layla-unplugged-eric-clapton.json (lesson-key chart; test reference only, not listed in the app)",
        "beats": f_measure(rb, tx["beats"]),
        "downbeats": f_measure(ref_downs, tx["downbeats"]),
        "bar_starts": f_measure(ref_downs, [b["t"] for b in tx["bars"]]),
        "chords_derived_vs_reference": ev["chords"],
        "lesson_licks_sparse": {"computed_over": f"{len(lick_notes)} lick notes the lessons teach, placed on the record (sparse: not every played note)",
                                "note_recall_50ms": ev["note_detection"]["by_tol"]["50ms"]["recall"],
                                "position_exact_on_matched": ev["position"]["exact"],
                                "end_to_end_recall": ev["end_to_end"]["recall"]},
        "playability_prediction": ev["playability"]["prediction"],
        "caveats": ["The reference beats were themselves built partly from the same Beat This! network (kept where an independent "
                    "tracker agreed), so the beat score is not independent of the pipeline's beat stage.",
                    "Reference chords use the lessons' names (Dm, Bb5, C5, ...); the derived rule only names major/minor triads, so "
                    "power chords can match on root but never on quality.",
                    "The lick notes are a sparse subset of what is played; note precision is not defined against them."],
    }


def screen(vid: str, tx: dict) -> dict:
    ref = tab_io.from_screen_labels(SCREEN / f"{vid}.jsonl")
    ev = te.evaluate(ref, tx)
    nd = ev["note_detection"]["by_tol"]
    return {
        "reference": f"gta-printed/data/screen_labels/{vid}.jsonl (on-screen tab reader; test reference only)",
        "offset": ev["offset"],
        "ref_notes": len(ref["notes"]), "pred_notes": len(tx["notes"]),
        "note_recall_50ms": nd["50ms"]["recall"], "note_precision_50ms_in_spans": nd["50ms"]["precision"],
        "note_recall_100ms": nd["100ms"]["recall"],
        "position_exact_on_matched": ev["position"]["exact"], "position_same_string": ev["position"]["same_string"],
        "end_to_end_recall": ev["end_to_end"]["recall"], "end_to_end_precision": ev["end_to_end"].get("precision"),
        "playability_prediction": ev["playability"]["prediction"], "playability_reference": ev["playability"]["reference"],
        "full": ev,
    }


def _chords_of(tx):
    from tutortab import chord_vocab as cv
    out = []
    for c in tx.get("chords") or []:
        ch = cv.parse_name(c.get("name"))
        out.append((c["t"], c["t_end"], ch if ch is not None else (None, None, None)))
    return out


def _norm_section(label: str) -> str:
    return "".join(ch for ch in label.lower() if ch.isalpha() and ch != " ").replace("intro", "intro")


def layla_arrangement(tx: dict) -> dict:
    """Chord accuracy (mir_eval root / majmin / sevenths, duration weighted, chord_eval), bar F, section agreement
    (mir_eval pairwise F of the chart's sections vs the model's section labels) and shape agreement on Layla.
    Test reference only."""
    import mir_eval
    from tutortab import chord_eval as ce
    from tutortab import chord_vocab as cv
    ref = json.loads(LAYLA[1].read_text())
    rb = ref["beat_times"]
    ref_ch = []
    for sg in ref["segments"]:
        ch = cv.parse_name(sg["chord"])
        if ch is not None:
            ref_ch.append((col_time(rb, sg["start_beat"]), col_time(rb, sg["end_beat"]), ch))
    sc = ce.score_file(ref_ch, _chords_of(tx))
    chords = {m: {"acc": round(v["hit"] / v["s"], 4) if v["s"] else None, "seconds": round(v["s"], 1)} for m, v in sc.items()}
    ref_downs = [col_time(rb, c) for c in ref["bars"]]
    out = {"chords": chords, "bar_starts": f_measure(ref_downs, [b["t"] for b in tx["bars"]]), "n_bars": len(tx["bars"])}
    secs = tx.get("sections") or []
    if secs:
        ri = np.array([[s["start"], (ref["sections"][i + 1]["start"] if i + 1 < len(ref["sections"]) else col_time(rb, s["c1"]))]
                       for i, s in enumerate(ref["sections"])])
        rl = [_norm_section(s["label"]) for s in ref["sections"]]
        t0, t1 = ri[0, 0], ri[-1, 1]
        est = [(max(t0, s["t"]), min(t1, s["t_end"]), s["label"]) for s in secs if min(t1, s["t_end"]) > max(t0, s["t"])]
        ei = np.array([[a, b] for a, b, _ in est])
        ei[0, 0], ei[-1, 1] = t0, t1
        for k in range(1, len(ei)):
            ei[k, 0] = ei[k - 1, 1]
        for k in range(1, len(ri)):
            ri[k, 0] = ri[k - 1, 1]
        P, R, F = mir_eval.segment.pairwise(ri - t0, rl, ei - t0, [l for _, _, l in est])
        out["sections"] = {"pairwise_precision": round(P, 4), "pairwise_recall": round(R, 4), "pairwise_f": round(F, 4),
                           "ref_sections": len(rl), "est_sections": len(est), "est_labels": sorted({l for _, _, l in est}),
                           "note": "chart labels normalized (Verse 1/2/3 -> verse); pairwise F as in mir_eval.segment"}
    # shapes: each reference segment's lesson shape (absolute frets) vs the model's shape sounding at that time (the
    # chord span's own shape when a bar has two chords); exact frets, loose (same root and quality, position within
    # 2 frets) and the error breakdown, as in scripts/tune_shapes.py
    import tune_shapes as ts
    shp = ref.get("shapes") or {}
    grades, same_pcs = [], 0
    pc = lambda frets: {(o + f) % 12 for o, f in zip((40, 45, 50, 55, 59, 64), frets) if f is not None}  # noqa: E731
    for sg in ref["segments"]:
        fr = (shp.get(sg["chord"]) or {}).get("frets")
        rc = cv.parse_name(sg["chord"])
        if not fr or not rc:
            continue
        t = col_time(rb, sg["start_beat"]) + 0.05
        r = {"t": t, "t_end": col_time(rb, sg["end_beat"]), "chord": rc, "frets": tuple(fr)}
        grades.append(ts.grade(r, tx["bars"], t=t))
        _, mine, _ = ts.shape_at(tx["bars"], t)
        same_pcs += mine is not None and pc(mine) == pc(fr)
    if grades:
        n = len(grades)
        hit = sum(e for _, e, _ in grades)
        cats = Counter(c for c, _, _ in grades)
        out["shapes_vs_lesson"] = {"segments_with_lesson_shape": n, "exact_frets": hit, "exact_share": round(hit / n, 4),
                                   "loose_share": round(sum(lo for _, _, lo in grades) / n, 4),
                                   "breakdown": {k: cats[k] for k in ("exact", "voicing", "quality", "root", "no_shape")},
                                   "same_pitch_classes": same_pcs, "same_pcs_share": round(same_pcs / n, 4)}
    roles = [b.get("role") for b in tx["bars"] if b.get("role")]
    if roles:
        out["roles"] = {r: roles.count(r) for r in set(roles)}
    return out


def notes_variant(tx: dict, which: str) -> dict:
    """The same transcription with `notes` replaced by its raw (detector + playing model) notes."""
    if which == "raw" and tx.get("raw_notes") is not None:
        return dict(tx, notes=tx["raw_notes"])
    return tx


def split_of(vid: str):
    sp = json.loads((ROOT / "data/eval/split.json").read_text())
    for k in ("test", "dev", "train"):
        if vid in json.dumps(sp.get(k, "")):
            return k
    return None


DETECTORS = ("basic_pitch", "listening_model")


def e2e_of(v: dict):
    """The end-to-end recall a readout carries (Layla: sparse lesson licks; screen samples: on-screen tab notes)."""
    if not v:
        return None
    r = v["lesson_licks_sparse"]["end_to_end_recall"] if "lesson_licks_sparse" in v else v.get("end_to_end_recall")
    return r.get("p") if isinstance(r, dict) else r


def row_for(vid: str, det: str, tx: dict, timing: dict) -> dict:
    st = tx["pipeline"]["stages"]
    row = {"title": tx["title"], "duration_s": tx["duration"], "pipeline": tx["pipeline"]["version"],
           "stages": {k: v.get("name") for k, v in st.items()},
           "detector": st["detector"], "fingering_sha256": st["fingering"].get("sha256"),
           "timing_s": tx["pipeline"]["timing_s"], "wall_s": (timing.get(f"{vid}.{det}") or {}).get("wall_s"),
           "notes": len(tx["notes"]), "placed": sum(n["string"] is not None for n in tx["notes"]),
           "beats": len(tx["beats"]), "bars": len(tx["bars"]), "chord_spans": len(tx["chords"])}
    row["eval_split"] = split_of(vid)
    caveats = []
    if row["eval_split"] == "train":
        caveats.append("This video is in the frozen eval split's train part; the exported playing model (variant "
                       + str(st["fingering"].get("variant")) + ", trained on '" + str(st["fingering"].get("trained_on"))
                       + "') may have seen its on-screen labels, so its position numbers are optimistic.")
    if vid in (st["detector"].get("threshold_dev_ids") or []):
        caveats.append("The listening model's onset/frame thresholds were tuned on this video (thresholds.json dev_ids), "
                       "so its note numbers here are optimistic.")
    if caveats:
        row["contamination"] = caveats
    if vid == LAYLA[0]:
        row["vs_reference"] = layla(tx)
        row["arrangement_vs_reference"] = layla_arrangement(tx)
        if tx.get("raw_notes") is not None:
            row["vs_reference_raw_notes"] = layla(notes_variant(tx, "raw"))["lesson_licks_sparse"]
    elif (SCREEN / f"{vid}.jsonl").exists():
        row["vs_reference"] = screen(vid, tx)
        row["vs_reference"].pop("full", None)
        if tx.get("raw_notes") is not None:
            r = screen(vid, notes_variant(tx, "raw"))
            r.pop("full", None)
            row["vs_reference_raw_notes"] = r
    else:
        row["vs_reference"] = None
    st = tx["pipeline"]["stages"]
    row["stages_detail"] = {k: {kk: vv for kk, vv in (st.get(k) or {}).items() if kk in ("name", "run", "weights_sha256", "rule")}
                            for k in ("chords", "bars", "arrangement")}
    if tx.get("arrangement"):
        row["arrangement"] = {k: tx["arrangement"].get(k) for k in ("capo", "roles", "sections", "pooling_changed_beats")}
    return row


def main() -> int:
    samples = json.loads((ROOT / "app/samples.json").read_text())["samples"]
    runlog = ROOT / "outputs/cache/runlogs/build_samples.json"
    timing = json.loads(runlog.read_text()) if runlog.exists() else {}
    out = {"what": "App sample transcriptions (model output) vs the references we have, one readout per note detector "
                   "(same beats, playing model and chord rule). For the report; the app never shows these references.",
           "detectors": list(DETECTORS), "samples": {}}
    for s in samples:
        vid = s["id"]
        out["samples"][vid] = {}
        for det in DETECTORS:
            f = TX / f"{vid}.{det}.json"
            if not f.exists():
                out["samples"][vid][det] = {"error": f"no transcription (scripts/build_samples.py --detector {det})"}
                continue
            out["samples"][vid][det] = row_for(vid, det, json.loads(f.read_text()), timing)
    # Default detector: the higher end-to-end recall averaged over the samples that have a reference (no taste).
    ref_vids = [v for v, r in out["samples"].items() if all(e2e_of((r.get(d) or {}).get("vs_reference")) is not None for d in DETECTORS)]
    mean = {d: round(sum(e2e_of(out["samples"][v][d]["vs_reference"]) for v in ref_vids) / len(ref_vids), 4) if ref_vids else None
            for d in DETECTORS}
    clean = [v for v in ref_vids if not any("contamination" in out["samples"][v][d] for d in DETECTORS)]
    mean_clean = {d: round(sum(e2e_of(out["samples"][v][d]["vs_reference"]) for v in clean) / len(clean), 4) if clean else None
                  for d in DETECTORS}
    pick = max(DETECTORS, key=lambda d: mean[d] if mean[d] is not None else -1)
    other = [d for d in DETECTORS if d != pick][0]
    out["default_detector"] = {
        "rule": "higher end-to-end recall averaged over the samples that have a reference",
        "samples": ref_vids, "per_sample": {v: {d: e2e_of(out["samples"][v][d]["vs_reference"]) for d in DETECTORS} for v in ref_vids},
        "mean_e2e_recall": mean, "pick": pick, "margin": round(mean[pick] - mean[other], 4) if mean[other] is not None else None,
        "mean_e2e_recall_uncontaminated_only": {"samples": clean, **mean_clean},
        "note": "Layla's reference is a sparse set of lesson licks; the Eklund and Three Kings references are on-screen tab. "
                "Three Kings (VrqfnaAwC7Y) is in the playing model's train data and the listening model's threshold-dev set."}
    # before (schema 1: triad rule, Beat This! downbeat bars, raw notes; listening model round 1) vs after
    before_dir = ROOT / "outputs/cache/before"
    out["before"] = {}
    for s in samples:
        vid = s["id"]
        out["before"][vid] = {}
        for det in DETECTORS:
            f = before_dir / f"{vid}.{det}.json"
            if f.exists():
                txb = json.loads(f.read_text())
                r = row_for(vid, det, txb, {})
                out["before"][vid][det] = r
    p = ROOT / "results/model-app-samples.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")
    for vid, rows in out["samples"].items():
        for det, r in rows.items():
            v = r.get("vs_reference") or {}
            tag = f"{vid} {det:15s}"
            if "beats" in v:
                print(tag, "beats F", v["beats"]["f"], "downbeats F", v["downbeats"]["f"], "chords", v["chords_derived_vs_reference"].get("root"),
                      v["chords_derived_vs_reference"].get("root_quality"), "licks recall50", v["lesson_licks_sparse"]["note_recall_50ms"]["p"],
                      "licks e2e", v["lesson_licks_sparse"]["end_to_end_recall"]["p"])
            elif "end_to_end_recall" in v:
                print(tag, "recall50", v["note_recall_50ms"]["p"], "prec50", (v["note_precision_50ms_in_spans"] or {}).get("p"),
                      "pos exact", v["position_exact_on_matched"]["p"], "e2e", v["end_to_end_recall"]["p"],
                      "e2e prec", (v.get("end_to_end_precision") or {}).get("p") if isinstance(v.get("end_to_end_precision"), dict) else v.get("end_to_end_precision"))
            else:
                print(tag, r.get("error") or f"no reference, {r['notes']} notes")
    print("default:", json.dumps(out["default_detector"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
