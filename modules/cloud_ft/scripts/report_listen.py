"""Listening model vs Basic Pitch on identical test files, end to end through the playing model, label timing
-> results/listening-model.json.

    python scripts/report_listen.py [--runs gs-s0,gs_aug-s0,gs_aug_screen-s0,...] [--e2e-models nn_d_bp+hmm/ensemble,hmm_learned+cnn]

Note detection uses tab_eval's definitions (one-to-one same-pitch matching at +-50/100 ms after a per-file
constant offset estimated for each detector within +-1 s; precision only inside fully labeled spans). End to end:
detected notes -> string CNN probabilities (gta-features/models/string_cnn.pt) -> playing model (checkpoints, HMM
costs and lambdas read from ../gta-model, read only) -> tab -> tab_eval.end_to_end (pitch + string + fret + onset
+-50 ms). On-screen references use standard-neck pitches; detected pitches are moved by the video's tuning shift.
Intervals: 2.5/97.5 percentiles of 2000 bootstrap resamples of files (pooled ratio per resample), seed 0.
"""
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
from tutortab import fingering as fg  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

GH = ROOT.parent
PM_STATE = GH / "gta-model/outputs/cache/playing_model"
PM_CK = GH / "gta-model/models/playing_nn/main"
PM_RESULTS = GH / "gta-model/results/playing-model.json"
CNN_PATH = GH / "gta-features/models/string_cnn.pt"
OUT = ROOT / "results/listening-model.json"
E2E_CACHE = TL.CACHE / "e2e"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bootstrap(per, key, B=2000, seed=0) -> dict:
    ks = np.array([(p.get(key) or {}).get("k", 0) for p in per], dtype=float)
    ns = np.array([(p.get(key) or {}).get("n", 0) for p in per], dtype=float)
    if not len(per) or ns.sum() == 0:
        return {"k": 0, "n": 0, "p": None, "ci95_files": None, "files": len(per)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(B, len(per)))
    r = ks[idx].sum(1) / np.maximum(ns[idx].sum(1), 1)
    return {"k": int(ks.sum()), "n": int(ns.sum()), "p": round(float(ks.sum() / ns.sum()), 4),
            "ci95_files": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)],
            "files": len(per)}


def f1_boot(per, tol, B=2000, seed=0):
    kp = np.array([(p[f"precision_{tol}"] or {}).get("k", 0) for p in per], float)
    np_ = np.array([(p[f"precision_{tol}"] or {}).get("n", 0) for p in per], float)
    kr = np.array([p[f"recall_{tol}"]["k"] for p in per], float)
    nr = np.array([p[f"recall_{tol}"]["n"] for p in per], float)

    def f(i):
        P = kp[i].sum(-1) / np.maximum(np_[i].sum(-1), 1)
        R = kr[i].sum(-1) / np.maximum(nr[i].sum(-1), 1)
        return np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(B, len(per)))
    full = float(f(np.arange(len(per))[None])[0])
    v = f(idx)
    return {"f1": round(full, 4), "ci95_files": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]}


def by_channel(per, fn):
    out = {}
    for ch in sorted({p["mode"] for p in per}):
        out[ch] = fn([p for p in per if p["mode"] == ch])
    return out


def detection_block(per):
    def blk(ps):
        return {"files": len(ps), "recall_50": bootstrap(ps, "recall_50ms"), "precision_50": bootstrap(ps, "precision_50ms"),
                "f1_50": f1_boot(ps, "50ms"), "recall_100": bootstrap(ps, "recall_100ms"),
                "precision_100": bootstrap(ps, "precision_100ms"), "f1_100": f1_boot(ps, "100ms")}
    return by_channel(per, blk)


# --------------------------------------------------------------------------- notes of each detector
def bp_notes(it):
    if it["kind"] == "guitarset":
        return notes_from_basic_pitch_csv(ld.GS_BP_DIR / f"{it['id']}_mic.csv")
    return notes_from_basic_pitch_csv(it["bp_csv"])


def run_notes(run, it):
    return notes_from_basic_pitch_csv(TL.notes_path(run, it["id"]))


# --------------------------------------------------------------------------- playing model
class Playing:
    def __init__(self):
        from tutortab import fingering_nn as fnn
        self.fnn = fnn
        self.Lc = fg.HandCosts.from_json(json.loads((PM_STATE / "hmm_learned_cnn.json").read_text()))
        meta = json.loads(PM_RESULTS.read_text())["neural_meta"]
        self.lam_dbp = float(meta["d_bp/ensemble"]["lambda"])
        self.models = [fnn.load(PM_CK / f"d_bp-s{s}" / "best.pt")[0] for s in (0, 1, 2)
                       if (PM_CK / f"d_bp-s{s}" / "best.pt").exists()]
        self._cnn = None

    def cnn(self):
        if self._cnn is None:
            from tutortab.tab_predict import StringCNN
            self._cnn = StringCNN(CNN_PATH)
            self._cnn._load()
        return self._cnn

    def decoders(self):
        def neg_cnn(ns):
            ex = np.zeros((len(ns), 7))
            for i, n in enumerate(ns):
                if n.get("cnn") is not None:
                    ex[i, 1:] = -np.log(np.asarray(n["cnn"]) + 1e-3)
            return ex

        def nn_dbp(ns):
            lps = [self.fnn.log_probs(m, ns, True) for m in self.models]
            with np.errstate(divide="ignore"):
                lp = np.log(np.mean([np.exp(x) for x in lps], axis=0))
            c = fg.HandCosts.from_json(self.Lc.to_json())
            c.w_extra = self.lam_dbp
            return fg.decode(ns, c, extra=np.where(np.isfinite(lp), -lp, 1e9))
        return {"nn_d_bp+hmm/ensemble": nn_dbp, "hmm_learned+cnn": lambda ns: fg.decode(ns, self.Lc, extra=neg_cnn(ns))}


def with_cnn(play, it, det_name, notes, shift):
    """Standard-neck notes with string CNN probabilities (cached per detector and file)."""
    f = E2E_CACHE / det_name / f"{it['id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    ns = [{"t": n["t"], "pitch": n["pitch"] - shift, "dur": n.get("dur")} for n in notes]
    ns.sort(key=lambda n: (n["t"], n["pitch"]))
    cnn = play.cnn()
    audio_path = Path(it["audio_src"])
    a = cnn._tsm.load_audio(audio_path)
    opts = [te.positions_for(n["pitch"], "standard", 0, 22) for n in ns]
    act = [dict(n, pitch=n["pitch"] + shift) for n in ns]
    probs = cnn.string_probs(act, opts, audio_path, audio=a) if ns else []
    for n, p in zip(ns, probs):
        n["cnn"] = [round(x, 5) for x in p] if p is not None else None
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(ns))
    return ns


def e2e_scores(play, items, det_name, notes_fn, dec_names) -> dict:
    decs = play.decoders()
    per = {d: [] for d in dec_names}
    for it in items:
        shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
        notes = notes_fn(it)
        if it["kind"] == "screen":
            ws = TL.merged_windows(it["spans"], 3.0)
            notes = TL.notes_in_windows(notes, ws)
        ns = with_cnn(play, it, det_name, notes, shift)
        ref = TL.ref_tab(it, standard_pitch=True)
        for d in dec_names:
            inp = [{k: n.get(k) for k in ("t", "pitch", "dur", "cnn")} for n in ns]
            picks = decs[d](inp) if inp else []
            pred = [dict(n, string=(p[0] if p else None), fret=(p[1] if p else None)) for n, p in zip(inp, picks)]
            pt = te.make_tab([{k: n.get(k) for k in ("t", "pitch", "dur", "string", "fret")} for n in pred],
                             video_id=it["id"], source=det_name, full_spans=None, sparse=False)
            r = te.evaluate(ref, pt, offset="auto")
            per[d].append({"file": it["id"], "mode": it.get("channel", "guitarset"),
                           "e2e_recall": r["end_to_end"]["recall"], "e2e_precision": r["end_to_end"]["precision"],
                           "position_exact_matched": r["position"]["exact"]})
    return {d: {"per_channel": by_channel(per[d], lambda ps: {"e2e_recall": bootstrap(ps, "e2e_recall"),
                                                              "e2e_precision": bootstrap(ps, "e2e_precision"),
                                                              "position_exact_matched": bootstrap(ps, "position_exact_matched")}),
                "per_file": {p["file"]: p["e2e_recall"]["p"] for p in per[d]}} for d in dec_names}


# --------------------------------------------------------------------------- main
def timing_report(sc_items, roles):
    vids, chans = {}, {}
    for it in sc_items:
        vids[it["id"]] = {"channel": it["channel"], "role": roles.get(it["id"]), "labels": it["n_notes"],
                          "tuning_shift": it["tuning_shift"], "offset_s": it["offset_s"],
                          "refinement": it.get("refine"), "dropped_no_onset": it.get("dropped_no_onset"),
                          "vs_basic_pitch_before": it.get("timing_vs_bp_before"),
                          "vs_basic_pitch_after_refinement": it.get("timing_vs_bp_after")}
    for ch in sorted({it["channel"] for it in sc_items}):
        sh, bpb, bpa, n = [], [], [], 0
        for it in sc_items:
            if it["channel"] != ch:
                continue
            n += len(it["notes"])
            sh += [x["t"] - x["t_label"] for x in it["notes"] if x.get("refined")]
        chans[ch] = {"refinement": ld.timing_stats(sh, n)}
        dr = [it.get("dropped_no_onset") for it in sc_items if it["channel"] == ch and it.get("dropped_no_onset") is not None]
        if dr:
            chans[ch]["dropped_no_onset"] = {"dropped": int(sum(dr)), "of": n,
                                             "rule": "training labels with no clear onset within +-100 ms (not refined) "
                                                     "are ignored in the loss; test references keep them"}
    # pooled detector residuals per channel
    for ch in chans:
        rb, ra, n = [], [], 0
        for it in sc_items:
            if it["channel"] != ch:
                continue
            bp = notes_from_basic_pitch_csv(it["bp_csv"])
            n += len(it["notes"])
            rb += ld.detector_residual_values(it["notes"], bp, 0.2, key="t_label")
            ra += ld.detector_residual_values(it["notes"], bp, 0.2, key="t")
        chans[ch]["vs_basic_pitch_before"] = {k.replace("refined", "with_detector_onset"): v for k, v in ld.timing_stats(rb, n).items()}
        chans[ch]["vs_basic_pitch_after_refinement"] = {k.replace("refined", "with_detector_onset"): v for k, v in ld.timing_stats(ra, n).items()}
    return {"rule": ("label t + per-video constant offset (vs Basic Pitch) -> moved to the strongest pitch-specific "
                     "onset novelty (STFT Hann 1024 at hop 256, log magnitude, half-wave rectified frame difference "
                     "summed over the +-1 bins of harmonics 1-4) within "
                     f"+-{int(ld.REFINE_WINDOW_S * 1000)} ms when it exceeds median + 3 x 1.4826 x MAD of that pitch's "
                     "novelty inside the runs; otherwise kept, with a +-48 ms onset tolerance window in the loss "
                     "(refined labels: +-16 ms). Test references are never refined."),
            "check": ("vs_basic_pitch = nearest same-pitch Basic Pitch onset within +-200 ms (an independent detector; "
                      "only labels with such an onset counted)"),
            "per_channel": chans, "per_video": vids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--e2e-runs", default="")
    ap.add_argument("--e2e", action="store_true", help="also run end to end (Basic Pitch + --e2e-runs)")
    ap.add_argument("--e2e-models", default="nn_d_bp+hmm/ensemble,hmm_learned+cnn")
    a = ap.parse_args()
    gs, sc = TL.test_items()
    allsc = TL.screen_items()
    roles = TL.screen_roles(allsc)
    items = gs + sc
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["about"] = __doc__.strip()
    res["ids"] = {"guitarset_test": [d["id"] for d in gs],
                  "screen": {r: sorted(v for v, x in roles.items() if x == r) for r in ("train", "dev", "test")},
                  "screen_unusable": sorted(json.loads(f.read_text())["id"] for f in TL.ITEMS.glob("screen_*.json")
                                            if not json.loads(f.read_text()).get("usable"))}
    res["label_timing"] = timing_report(allsc, roles)
    det = res.setdefault("detection", {})
    runs = [r for r in a.runs.split(",") if r]
    for name, fn in [("basic_pitch", bp_notes)] + [(r, (lambda it, r=r: run_notes(r, it))) for r in runs]:
        notes = {}
        for it in items:
            ns = fn(it)
            if it["kind"] == "screen":
                ns = TL.notes_in_windows(ns, TL.merged_windows(it["spans"], 3.0))
            notes[it["id"]] = ns
        per = TL.detect_scores(items, notes)
        blk = detection_block(per)
        run_meta = {}
        if name != "basic_pitch":
            run_dir = TL.CK / name
            if (run_dir / "thresholds.json").exists():
                th = json.loads((run_dir / "thresholds.json").read_text())
                run_meta = {"thresholds": {k: th[k] for k in ("onset_thr", "frame_thr")}, "dev_at_thresholds": th["dev"]}
            if (run_dir / "done.json").exists():
                dn = json.loads((run_dir / "done.json").read_text())
                run_meta["training"] = {k: dn[k] for k in ("best_epoch", "epochs", "elapsed_min")}
        det[name] = {"per_channel": blk, **run_meta,
                     "per_file": {p["file"]: {"recall_50": p["recall_50ms"]["p"],
                                              "precision_50": (p["precision_50ms"] or {}).get("p")} for p in per}}
        log(name, {ch: (v["recall_50"]["p"], v["precision_50"]["p"], v["f1_50"]["f1"]) for ch, v in blk.items()})
        OUT.write_text(json.dumps(res, indent=1))
    # label-quality check: share of reference notes any detector note explains at looser tolerances
    chk = {}
    for name, fn in [("basic_pitch", bp_notes)] + [(r, (lambda it, r=r: run_notes(r, it))) for r in runs]:
        for ch in sorted({it.get("channel", "guitarset") for it in items}):
            its = [it for it in items if it.get("channel", "guitarset") == ch]
            n, cnt = 0, {}
            for it in its:
                ref = TL.ref_tab(it)["notes"]
                ns = fn(it)
                off = te.estimate_offset(ref, ns)["offset_s"]
                n += len(ref)
                for lab, key, tol in (("pitch@50", None, 0.05), ("pitch@200", None, 0.2), ("pitch_class@200", 12, 0.2)):
                    kf = (lambda x: x["pitch"]) if key is None else (lambda x: x["pitch"] % 12)
                    cnt[lab] = cnt.get(lab, 0) + len(te.match_notes(ref, ns, tol, off, key=kf))
            chk.setdefault(name, {})[ch] = {k: te.prop(v, n) for k, v in cnt.items()}
    res["reference_explained_by_detector"] = {
        "about": "share of reference notes matched one-to-one by a detected note at looser tolerances (pitch +-200 ms; "
                 "pitch class +-200 ms). Low values even at 200 ms mean the labels, not the detector, set the ceiling. ci95 here is Wilson over notes (not the file bootstrap).",
        "results": chk}
    e2e_runs = [r for r in a.e2e_runs.split(",") if r]
    if a.e2e or e2e_runs:
        play = Playing()
        e = res.setdefault("end_to_end", {})
        dn = a.e2e_models.split(",")
        for name in ["basic_pitch"] + e2e_runs:
            fn = bp_notes if name == "basic_pitch" else (lambda it, r=name: run_notes(r, it))
            e[name] = e2e_scores(play, items, name, fn, dn)
            log("e2e", name, {d: {ch: v["e2e_recall"]["p"] for ch, v in e[name][d]["per_channel"].items()} for d in dn})
            OUT.write_text(json.dumps(res, indent=1))
        res["end_to_end_about"] = {"playing_models": dn, "checkpoints": str(PM_CK), "hmm": str(PM_STATE / "hmm_learned_cnn.json"),
                                   "lambda_d_bp_ensemble": play.lam_dbp, "string_cnn": str(CNN_PATH)}
    res["summary"] = summarize(res)
    OUT.write_text(json.dumps(res, indent=1))


def summarize(res) -> dict:
    """Compact tables: per condition and channel, detection (k/n, p, CI) and seed means for repeated conditions."""
    det = res.get("detection", {})
    tab = {}
    for name, d in det.items():
        tab[name] = {ch: {"recall_50": f"{v['recall_50']['k']}/{v['recall_50']['n']} = {v['recall_50']['p']} {v['recall_50']['ci95_files']}",
                          "precision_50": (f"{v['precision_50']['k']}/{v['precision_50']['n']} = {v['precision_50']['p']} "
                                           f"{v['precision_50']['ci95_files']}"),
                          "f1_50": v["f1_50"], "recall_100": v["recall_100"]["p"], "precision_100": v["precision_100"]["p"],
                          "f1_100": v["f1_100"]["f1"]}
                     for ch, v in d["per_channel"].items()}
    seeds = {}
    for name in det:
        if "-s" in name:
            cond = name.rsplit("-s", 1)[0]
            seeds.setdefault(cond, []).append(name)
    seed_tab = {}
    for cond, names in seeds.items():
        if len(names) < 2:
            continue
        out = {}
        for ch in det[names[0]]["per_channel"]:
            for key in ("recall_50", "precision_50", "recall_100", "precision_100"):
                xs = [det[n]["per_channel"][ch][key]["p"] for n in names if ch in det[n]["per_channel"]]
                out.setdefault(ch, {})[key] = {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs, ddof=1)), 4),
                                               "seeds": len(xs), "values": xs}
            xs = [det[n]["per_channel"][ch]["f1_50"]["f1"] for n in names]
            out[ch]["f1_50"] = {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs, ddof=1)), 4), "values": xs}
        seed_tab[cond] = {"runs": names, "per_channel": out}
    e2e = {}
    for name, d in res.get("end_to_end", {}).items():
        e2e[name] = {pm: {ch: f"{v['e2e_recall']['k']}/{v['e2e_recall']['n']} = {v['e2e_recall']['p']} {v['e2e_recall']['ci95_files']}"
                          for ch, v in blk["per_channel"].items()} for pm, blk in d.items()}
    return {"detection": tab, "seeds": seed_tab, "end_to_end_recall": e2e}


if __name__ == "__main__":
    main()
