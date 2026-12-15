"""Round 2 of the listening model -> results/listening-model.json under "round_2" (round 1 kept under "round_1").

    python scripts/report_listen_r2.py --runs r2-s0[,r2-s1,...] [--no-e2e]

Test sets (scored once per final model): GuitarSet player 05; Erik Eklund (every usable video, plus the round-1
subset for comparison); Three Kings test; GuitarZero2Hero (GZ2H) test. Each run is scored at its operating point
(chosen on dev by end-to-end recall with the exported playing model) and at its detection-F1 point ("<run>@f1").
End to end uses gta-model's exported playing model (nn_d[pool]+cnn+hmm; scripts/listen_e2e.py).
Also collects: dev precision/recall curves, label data per channel (GZ2H labels dropped for lack of an onset),
the Three Kings diagnosis (scripts/listen_tk_diag.py) and the source-separation test (scripts/listen_stems.py).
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
import listen_e2e as E  # noqa: E402
import report_listen as RL  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

OUT = ROOT / "results/listening-model.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_res():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "round_1" not in res:
        res = {"round_1": res}
    return res


def notes_of(name, it):
    if name == "basic_pitch":
        ns = RL.bp_notes(it)
    else:
        ns = RL.run_notes(name, it)
    if it["kind"] == "screen":
        ns = TL.notes_in_windows(ns, TL.merged_windows(it["spans"], 3.0))
    return ns


def subsets(items, r1_ids):
    """channel -> items, plus '<channel>_round1_videos' for the screen channels (the videos scored in round 1)."""
    out = {}
    for it in items:
        ch = it.get("channel", "guitarset")
        out.setdefault(ch, []).append(it)
        if it["kind"] == "screen" and it["id"] in r1_ids:
            out.setdefault(ch + "_round1_videos", []).append(it)
    return out


def det_block(per, groups):
    out = {}
    for g, its in groups.items():
        ids = {it["id"] for it in its}
        ps = [p for p in per if p["file"] in ids]
        out[g] = {"files": len(ps), "recall_50": RL.bootstrap(ps, "recall_50ms"), "precision_50": RL.bootstrap(ps, "precision_50ms"),
                  "f1_50": RL.f1_boot(ps, "50ms"), "recall_100": RL.bootstrap(ps, "recall_100ms"),
                  "precision_100": RL.bootstrap(ps, "precision_100ms"), "f1_100": RL.f1_boot(ps, "100ms")}
    return out


def e2e_block(per, groups):
    out = {}
    for g, its in groups.items():
        ids = {it["id"] for it in its}
        ps = [p for p in per if p["file"] in ids]
        out[g] = {"files": len(ps), "e2e_recall": RL.bootstrap(ps, "e2e_recall"), "e2e_precision": RL.bootstrap(ps, "e2e_precision"),
                  "position_exact_matched": RL.bootstrap(ps, "position_exact_matched")}
    return out


def data_report(allsc, roles):
    ch = {}
    for it in allsc:
        c = ch.setdefault(it["channel"], {"videos": {}, "labels": 0})
        c["labels"] += len(it["notes"])
        c["videos"][it["id"]] = {"role": roles.get(it["id"]), "labels": len(it["notes"]),
                                 "dropped_no_onset": it.get("dropped_no_onset"), "offset_s": it["offset_s"],
                                 "tuning_shift": it.get("tuning_shift"), "refinement": it.get("refine"),
                                 "onset_check": it.get("onset_check")}
    for c, v in ch.items():
        dr = [x["dropped_no_onset"] for x in v["videos"].values() if x["dropped_no_onset"] is not None]
        if dr:
            tr = [x for x in v["videos"].values() if x["role"] == "train" and x["dropped_no_onset"] is not None]
            v["dropped_no_onset"] = {"all_videos": {"dropped": int(sum(dr)), "of": v["labels"]},
                                     "train_videos": {"dropped": int(sum(x["dropped_no_onset"] for x in tr)),
                                                      "of": int(sum(x["labels"] for x in tr))},
                                     "rule": "no clear onset of the label's pitch within +-100 ms (median + 3 MAD of the "
                                             "pitch's STFT novelty): ignored in the loss (no positive, no negative); "
                                             "GZ2H labels keep their own time (+-2 frames tolerance); test references keep "
                                             "every label"}
    return ch


def tk_diag_summary():
    out = {}
    for tag, f in (("mix", "tk_diag.json"), ("guitar_stem", "tk_diag_guitar.json"), ("other_stem", "tk_diag_other.json")):
        p = ld.CACHE / f
        if p.exists():
            out[tag] = json.loads(p.read_text())
    p = ld.CACHE / "tk_causes.json"          # scripts/listen_tk_causes.py: per-cause attribution, per video
    if p.exists():
        c = json.loads(p.read_text())
        out["causes"] = {"about": c["about"], **c.get("summary", {})}
    return out


def select_on_dev(runs):
    """Product detector chosen on dev only: mean end-to-end recall over the two lesson dev channels (Three Kings dev,
    GZ2H dev) for every (run, audio) pair scored by listen_stems.py on dev (mix and guitar stem; each run at its own
    dev-chosen onset threshold). The GZ2H dev here includes -PWu3Ristmc (string-CNN contaminated), as for every row."""
    rows = {}
    for r in runs:
        tag = r.rsplit("-s", 1)[0]
        f = ld.CACHE / f"stems_scores_{tag}_dev.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())["dev"]
        for stem in ("mix", "guitar"):
            for det in ("basic_pitch", r):
                try:
                    tk = d["three_kings"][stem][det]["e2e_recall"]
                    gz = d["gz2h"][stem][det]["e2e_recall"]
                except KeyError:
                    continue
                rows[f"{det}|{stem}"] = {"three_kings_dev": tk, "gz2h_dev": gz, "mean": round((tk["p"] + gz["p"]) / 2, 4)}
    best = max((k for k in rows if not k.startswith("basic_pitch")), key=lambda k: rows[k]["mean"], default=None)
    return {"rule": select_on_dev.__doc__.strip(), "rows": rows, "chosen": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="r2-s0")
    ap.add_argument("--r1-runs", default="gs_aug_screen-s0",
                    help="round-1 checkpoints re-scored on the round-2 test sets (notes from scripts/listen_r1_notes.py)")
    ap.add_argument("--no-e2e", action="store_true")
    a = ap.parse_args()
    res = load_res()
    r1 = res["round_1"]
    r1_ids = set(r1.get("ids", {}).get("screen", {}).get("test", []))
    gs, sc = TL.test_items()
    allsc = TL.screen_items()
    roles = TL.screen_roles(allsc)
    items = gs + sc
    groups = subsets(items, r1_ids)
    R2 = res.setdefault("round_2", {})
    R2["about"] = __doc__.strip()
    unusable = []
    for f in sorted(TL.ITEMS.glob("*_*.json")):
        d = json.loads(f.read_text())
        if isinstance(d, dict) and d.get("usable") is False:
            unusable.append({"id": d["id"], "channel": d["channel"], "side": d["side"], "runs": d["n_runs"],
                             "labels": d["n_notes"], "audio": d["audio_src"] is not None, "basic_pitch": d["bp_csv"] is not None})
    R2["ids"] = {"guitarset": {"train_players": TL.GS_SPLIT["train"], "dev_players": TL.GS_SPLIT["dev"],
                               "test_files": [d["id"] for d in gs]},
                 "lessons": {r: {c: sorted(d["id"] for d in allsc if roles.get(d["id"]) == r and d["channel"] == c)
                                 for c in sorted({d["channel"] for d in allsc})} for r in ("train", "dev", "test")},
                 "unusable": unusable,
                 "leakage_check": {"erik_eklund_in_train_or_dev": sorted(d["id"] for d in allsc if d["channel"] == "erik_eklund"
                                                                         and roles.get(d["id"]) != "test"),
                                   "test_split_in_train_or_dev": sorted(d["id"] for d in allsc if d["side"] == "test"
                                                                        and roles.get(d["id"]) != "test")}}
    R2["data"] = data_report(allsc, roles)
    runs = [r for r in a.runs.split(",") if r]
    r1_runs = [r for r in a.r1_runs.split(",") if r]
    dets = ["basic_pitch"] + r1_runs + [x for r in runs for x in (r, r + "@f1")]
    meta = {}
    for r in runs:
        th = json.loads((TL.CK / r / "thresholds.json").read_text())
        dn = json.loads((TL.CK / r / "done.json").read_text())
        meta[r] = {"onset_thr": th["onset_thr"], "onset_thr_f1": th["onset_thr_f1"], "frame_thr": th["frame_thr"],
                   "rule": th["rule"], "dev_detection_curve": th["detection_curve_dev"], "dev_e2e_curve": th["e2e_curve_dev"],
                   "mean_lesson_e2e_recall_dev": th["mean_lesson_e2e_recall"], "mean_detection_f1_dev": th["mean_detection_f1"],
                   "dev_ids": th["dev_ids"], "e2e_dev_ids": th["e2e_dev_ids"],
                   "training": {k: dn.get(k) for k in ("best_epoch", "epochs", "elapsed_min", "stopped")},
                   "dev_history": [{"epoch": h["epoch"], "score": h["dev"]["score"]} for h in dn["history"]]}
    R2["runs"] = meta
    det = R2.setdefault("detection_test", {})
    for name in dets:
        notes = {it["id"]: notes_of(name, it) for it in items}
        per = TL.detect_scores(items, notes)
        det[name] = {"per_channel": det_block(per, groups),
                     "per_file": {p["file"]: {"recall_50": p["recall_50ms"]["p"],
                                              "precision_50": (p["precision_50ms"] or {}).get("p")} for p in per}}
        log(name, {g: (v["recall_50"]["p"], v["precision_50"]["p"], v["f1_50"]["f1"]) for g, v in det[name]["per_channel"].items()})
        OUT.write_text(json.dumps(res, indent=1))
    vz = "VneZ91MRCy0"
    R2["VneZ91MRCy0"] = {"about": "GZ2H test lesson tuned down 2 (round 1: 233 of 565 reference notes below MIDI 40)",
                         "round_1": {k: r1["detection"][k]["per_file"].get(vz) for k in r1.get("detection", {})},
                         "round_2": {k: det[k]["per_file"].get(vz) for k in det}}
    vit = next((it for it in items if it["id"] == vz), None)
    if vit is not None:
        from tutortab import tab_eval as te
        ref = TL.ref_tab(vit)["notes"]
        bands = {}
        for name in dets:
            dn = notes_of(name, vit)
            off = te.estimate_offset(ref, dn, max_offset=1.0, tol=0.05)["offset_s"]
            m = {i for i, _ in te.match_notes(ref, dn, 0.05, off)}
            lo = [i for i, n in enumerate(ref) if n["pitch"] < 40]
            hi = [i for i, n in enumerate(ref) if n["pitch"] >= 40]
            bands[name] = {"recall_50_below_midi40": te.prop(sum(i in m for i in lo), len(lo)),
                           "recall_50_midi40_up": te.prop(sum(i in m for i in hi), len(hi)),
                           "detected_below_midi40": sum(n["pitch"] < 40 for n in dn)}
        R2["VneZ91MRCy0"]["by_pitch_band"] = bands
    if not a.no_e2e:
        pool = E.Pool()
        e2e = R2.setdefault("end_to_end_test", {"playing_model": pool.name, "dir": str(E.PM_DIR), "string_cnn": str(E.CNN_PATH)})
        for name in dets:
            per = [E.e2e_file(pool, it, notes_of(name, it), TL.ref_tab) for it in items]
            e2e[name] = {"per_channel": e2e_block(per, groups), "per_file": {p["file"]: p["e2e_recall"]["p"] for p in per}}
            log("e2e", name, {g: v["e2e_recall"]["p"] for g, v in e2e[name]["per_channel"].items()})
            OUT.write_text(json.dumps(res, indent=1))
    st = ld.CACHE / "stems_scores.json"
    if st.exists():
        R2["separation"] = {"model": "htdemucs_6s (Demucs, official pretrained weights)", "scores": json.loads(st.read_text())}
        for tag in ("r2_dev", "r2_test", "r2_more_dev", "r2_more_test"):   # listen_stems.py score --out stems_scores_<tag>.json
            f = ld.CACHE / f"stems_scores_{tag}.json"
            if f.exists():
                R2["separation"]["scores_" + tag] = json.loads(f.read_text())
        tf = ld.CACHE / "stems" / "htdemucs_6s" / "timing.jsonl"
        if tf.exists():
            rows = [json.loads(l) for l in tf.read_text().splitlines() if l.strip()]
            R2["separation"]["timing"] = {"rows": rows, "s_per_audio_min_mps_overall":
                                          round(sum(r["compute_s"] for r in rows) / max(1e-9, sum(r["audio_min"] for r in rows)), 2)}
    R2["selection_dev"] = select_on_dev(runs)
    R2["three_kings_diagnosis"] = tk_diag_summary()
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
