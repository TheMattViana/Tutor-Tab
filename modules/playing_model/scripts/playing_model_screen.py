"""Playing model on real on-screen tabs (gta-printed/data/screen_labels): out-of-domain test of the GuitarSet models,
training with Three Kings train videos, and the full chain on Basic Pitch notes -> results/playing-model-screen.json.

    python scripts/playing_model_screen.py data            # per-video cache (labels, Basic Pitch, CNN probs)
    python scripts/playing_model_screen.py ood             # 1. every GuitarSet-trained predictor, given the true notes
    python scripts/playing_model_screen.py train           # 2. learned HMM + BiGRU on screen-only and GuitarSet+screen
    python scripts/playing_model_screen.py mix             # 2. GuitarSet test and on-screen test side by side
    python scripts/playing_model_screen.py e2e             # 3. Basic Pitch -> position model, scored per video

Reference notes: `tab_note` rows timed by the on-screen playhead (`timing_source` = playhead), tied notes dropped
(not attacks), muted `tab_dead` notes dropped, repeats within 30 ms dropped, then unbroken runs (gaps <= 2 s) of at
least 8 notes. Times are moved to audio time with a per-video constant offset estimated against Basic Pitch
(tab_eval.estimate_offset, +-1 s). Tuning: the tab gives frets; the audio's tuning (standard, or a uniform shift of
-1 / -2 semitones) is detected from which shift lines the tab pitches up with Basic Pitch best, and predictors are
told it (pitches below are on a standard-tuned neck, Basic Pitch pitches shifted accordingly).
Split: data/eval/split.json (frozen). Erik Eklund: test only. Three Kings: train / test by that file. Training
never sees a test video. Inputs here are labels and media from other worktrees, read only; caches are gitignored.
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_playing_model as T  # noqa: E402
from tutortab import fingering as fg  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab import tab_io  # noqa: E402

GH = ROOT.parent
SL = GH / "gta-printed/data/screen_labels"
BPN = GH / "gta-printed/data/notes"
AUDIO = GH / "gta-features/data/audio"
CACHE = ROOT / "outputs/cache/playing_model/screen"
OUT = ROOT / "results/playing-model-screen.json"
MIN_RUN, RUN_GAP = 8, 2.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def channels() -> dict:
    ch = {}
    for line in (ROOT / "data/eval/sources/erik_eklund.tsv").read_text().splitlines():
        v = line.replace("\\t", "\t").split("\t")[0].strip()
        if v:
            ch[v] = "erik_eklund"
    for line in (ROOT / "data/eval/sources/three_kings.txt").read_text().splitlines():
        v = line.split("|")[0].strip()
        if v:
            ch[v] = "three_kings"
    ch.setdefault("ehmaUxA6GTY", "swiftlessons")   # manifest channel (the one non-TK/EE screen video)
    return ch


def sides() -> dict:
    sp = json.loads((ROOT / "data/eval/split.json").read_text())
    return {v: k for k in ("test", "dev", "train") for v in sp[k]}


# --------------------------------------------------------------------------- data cache
def build(vid: str, cnn) -> dict | None:
    rows = [json.loads(l) for l in (SL / f"{vid}.jsonl").read_text().splitlines() if l.strip()]
    notes = fg.screen_notes(rows)
    rr = fg.runs(notes, RUN_GAP, MIN_RUN)
    ch = channels().get(vid, "other")
    rec = {"file": vid, "channel": ch, "side": sides().get(vid, "train"), "player": "screen", "mode": ch, "style": ch,
           "n_tab_notes": sum(r.get("kind") == "tab_note" for r in rows), "n_playhead_attacks": len(notes),
           "n_in_runs": sum(len(r) for r in rr), "runs": len(rr)}
    if not rr:
        rec["true"], rec["bp"], rec["spans"] = [], [], []
        return rec
    true = [n for r in rr for n in r]
    audio = next((p for p in (AUDIO / f"{vid}.m4a", AUDIO / f"{vid}.webm") if p.exists()), None)
    bpf = BPN / f"{vid}.csv"
    bp = tab_io.notes_from_basic_pitch_csv(bpf) if bpf.exists() else []
    shift, off, tune = 0, 0.0, {}
    if bp:
        for k in (0, -1, -2):   # audio tuning = standard shifted by k semitones
            est = te.estimate_offset([dict(n, pitch=n["pitch"] + k) for n in true], bp, max_offset=1.0, tol=0.05)
            tune[k] = est
        shift = max(tune, key=lambda k: (tune[k]["matched_at_offset"], k == 0))
        off = tune[shift]["offset_s"]
    for n in true:
        n["t"] = round(n["t"] + off, 4)
    spans = [[round(r[0]["t"] + off - 0.1, 4), round(r[-1]["t"] + off + 0.1, 4)] for r in rr]
    bp_v = [dict(n, pitch=n["pitch"] - shift) for n in bp]   # standard-neck pitches
    if audio is not None and cnn is not None:
        a = cnn._tsm.load_audio(audio)
        for ns in (true, bp_v):
            if not ns:
                continue
            opts = [te.positions_for(n["pitch"], "standard", 0, 22) for n in ns]
            act = [dict(n, pitch=n["pitch"] + shift) for n in ns]
            probs = cnn.string_probs(act, opts, audio, audio=a)
            for n, p in zip(ns, probs):
                n["cnn"] = [round(x, 5) for x in p] if p is not None else None
    rec.update(true=true, bp=bp_v, spans=spans, audio=bool(audio), has_bp=bool(bp), tuning_shift=shift,
               offset_s=off, tuning_check={str(k): v["matched_at_offset"] for k, v in tune.items()},
               duration_s=spans[-1][1])
    return rec


def cmd_data(a):
    from tutortab.tab_predict import StringCNN
    cnn = StringCNN(GH / "gta-features/models/string_cnn.pt")
    cnn._load()
    CACHE.mkdir(parents=True, exist_ok=True)
    for f in sorted(SL.glob("*.jsonl")):
        vid = f.stem
        out = CACHE / f"{vid}.json"
        if out.exists() and not a.force:
            continue
        t0 = time.time()
        rec = build(vid, cnn)
        out.write_text(json.dumps(rec))
        log(f"{vid} {rec['channel']} {rec['side']}: {rec['n_in_runs']} notes in {rec['runs']} runs, audio "
            f"{rec.get('audio')}, tuning {rec.get('tuning_shift')}, offset {rec.get('offset_s')} ({time.time() - t0:.0f}s)")


def load_screen() -> list[dict]:
    out = []
    for f in sorted(CACHE.glob("*.json")):
        d = json.loads(f.read_text())
        if d["true"]:
            out.append(d)
    return out


def ref_tab(d):
    return te.make_tab(d["true"], video_id=d["file"], source="screen_labels(playhead)", full_spans=d["spans"], sparse=False)


T.ref_tab_orig = T.ref_tab


def _ref(d):
    return ref_tab(d) if "spans" in d else T.ref_tab_orig(d)


T.ref_tab = _ref   # score() builds references through this


# --------------------------------------------------------------------------- predictors
def decoders(with_neural=True, tag="main", variants=("c", "d", "c_noise", "d_bp", "d_ft"), hmm_dir=None):
    """Every predictor trained on GuitarSet (main split), with its main-split settings."""
    hs, L, Lc = T.load_costs("hand_set"), T.load_costs("learned"), T.load_costs("learned_cnn")
    bl = T.baseline_decoders()
    decs = {"lowest_fret": bl["lowest_fret"], "nearest_previous": bl["nearest_previous"], "string_cnn": bl["string_cnn"],
            "hmm_hand_set": lambda ns: fg.decode(ns, hs), "hmm_learned": lambda ns: fg.decode(ns, L),
            "hmm_learned+cnn": lambda ns: fg.decode(ns, Lc, extra=T.neg_cnn(ns))}
    if not with_neural:
        return decs
    meta = json.loads(T.RESULTS.read_text()).get("neural_meta", {})
    for v in variants:
        cfg = T.VARIANTS[v]
        seeds = [s for s in T.SEEDS if (T.CK / tag / f"{v}-s{s}" / "best.pt").exists()]
        if f"{v}/ensemble" not in meta or not seeds:
            continue
        if cfg.get("key") == "cnn_ft":
            continue   # fine-tuned CNN probabilities exist for GuitarSet only
        hmm = Lc if cfg["cnn"] else L
        ms = [T.nn_model(tag, v, s) for s in seeds]
        for s, m in zip(seeds, ms):
            decs[f"nn_{v}+hmm/s{s}"] = T.nn_decoder([m], cfg["cnn"], hmm, meta[f"{v}/s{s}"]["lambda"])
        decs[f"nn_{v}+hmm/ensemble"] = T.nn_decoder(ms, cfg["cnn"], hmm, meta[f"{v}/ensemble"]["lambda"])
    return decs


NEEDS_AUDIO = ("string_cnn", "hmm_learned+cnn", "nn_d")


def per_channel(sc_per, key) -> dict:
    out = {"all": T.bootstrap(sc_per, key)}
    for ch in sorted({p["mode"] for p in sc_per}):
        out[ch] = T.bootstrap([p for p in sc_per if p["mode"] == ch], key)
    return out


def score_set(dec, vids, kind):
    sc = T.score(dec, vids, kind)
    T._pos_key(sc["per_file"])
    return sc


def cmd_ood(a):
    """1. GuitarSet-trained predictors on every on-screen video, given the true notes. No training on these."""
    vids = load_screen()
    decs = decoders(with_neural=not a.no_neural)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = res.get("ood_given_true_notes", {}).get("predictors", {})
    for name, dec in decs.items():
        audio_only = name.startswith(NEEDS_AUDIO)
        vs = [d for d in vids if d.get("audio")] if audio_only else vids
        sc = score_set(dec, vs, "true")
        from run_tab_baseline import pool_compact
        out[name] = {"videos": len(vs), "audio_videos_only": audio_only,
                     "position_exact": per_channel(sc["per_file"], "pos_exact"),
                     "playability": pool_compact(sc["per_file"]).get("playability_pred"),
                     "per_video": {p["file"]: p["pos_exact"]["p"] for p in sc["per_file"]},
                     "breakdown": T.breakdown(sc["notes"])}
        if not audio_only:   # same predictor on the audio subset, for a like-for-like comparison with the CNN ones
            sub = [p for p in sc["per_file"] if next(d for d in vids if d["file"] == p["file"]).get("audio")]
            out[name]["position_exact_audio_videos"] = per_channel(sub, "pos_exact")
        log(f"ood {name}: {out[name]['position_exact']['all']}")
    from run_tab_baseline import compact, pool_compact
    per = [dict(compact(te.evaluate(ref_tab(d), ref_tab(d), offset=0.0)), mode=d["channel"]) for d in vids]
    res["ood_given_true_notes"] = {
        "predictors": out,
        "human_playability": pool_compact(per).get("playability_ref"),
        "human_playability_by_channel": {ch: pool_compact([p for p in per if p["mode"] == ch]).get("playability_ref")
                                         for ch in sorted({p["mode"] for p in per})},
        "videos": {d["file"]: {k: d.get(k) for k in ("channel", "side", "n_in_runs", "runs", "audio", "tuning_shift",
                                                       "offset_s", "tuning_check", "n_tab_notes", "n_playhead_attacks")}
                   for d in vids}}
    res.update(ABOUT)
    OUT.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- 2. training with on-screen data
def screen_split(vids):
    tr = [d for d in vids if d["side"] == "train" and d["channel"] == "three_kings"]
    te_ = [d for d in vids if d["side"] == "test"]
    # 1 train video held out as on-screen dev (early stopping / lambda), the first by hash of the id. (With 2, the
    # hash picked the two largest videos, 1,875 of 5,494 notes; 1 keeps 4,686 notes for training.)
    tr.sort(key=lambda d: hashlib.sha256(("pm-screen-dev:" + d["file"]).encode()).hexdigest())
    return tr[1:], tr[:1], te_


def cmd_train(a):
    """Learned HMM costs and BiGRU (variant c and d) for: screen only, GuitarSet + screen. GuitarSet only = main."""
    import torch
    torch.set_num_threads(a.threads)
    vids = load_screen()
    tr, dv, _ = screen_split(vids)
    log(f"screen train {len(tr)} videos ({sum(len(d['true']) for d in tr)} notes), dev {[d['file'] for d in dv]}")
    gs_tr, gs_dev = T.files_of(T.SPLIT["train"]), T.files_of(T.SPLIT["dev"])
    for d in tr + dv:
        d["_lab"] = True
    regimes = {"screen": (tr, dv), "both": (gs_tr + tr, gs_dev + dv)}
    if "all" in a.regimes.split(","):
        gz = load_gz2h(with_seq=True)
        gz_tr = [d for d in gz if d["side"] == "train" and d["true"]]
        gz_seq = seq_records([d for d in gz if d["side"] == "train"])
        gz_dv = [d for d in gz if d["side"] == "dev" and d["true"]]
        for d in gz_tr + gz_seq + gz_dv:
            d["_lab"] = True
        regimes["all"] = (gs_tr + tr + gz_tr + gz_seq, gs_dev + dv + gz_dv)
        log(f"all: GZ2H train {len(gz_tr)} timed videos ({sum(len(d['true']) for d in gz_tr)} notes) + "
            f"{len(gz_seq)} tab_seq videos ({sum(len(d['true']) for d in gz_seq)} notes); GZ2H dev {len(gz_dv)} videos")
    regimes = {k: v for k, v in regimes.items() if k in a.regimes.split(",")}
    L0 = T.load_costs("learned")
    Lc0 = T.load_costs("learned_cnn")
    for reg, (trf, dvf) in regimes.items():
        # learned decoder: one passage per video (runs joined; > 2 s gaps fall in the last transition bucket) or
        # per GuitarSet file; w_trans / w_extra from the main dev tuning
        pas = [d["true"] for d in trf]
        if a.variants != "":
            pas = []
        L = fg.fit_hand_costs(pas) if pas else L0
        L.w_trans = L0.w_trans
        L.name = f"learned[{reg}]"
        Lc = fg.HandCosts.from_json(L.to_json()); Lc.w_extra = Lc0.w_extra; Lc.name = f"learned+cnn[{reg}]"
        if a.variants == "":   # decoder fitting only (the parallel neural jobs pass variants and skip this)
            T.hmm_path(f"learned_{reg}").write_text(json.dumps(L.to_json()))
            T.hmm_path(f"learned_cnn_{reg}").write_text(json.dumps(Lc.to_json()))
            log(f"{reg}: learned decoder fitted on {len(pas)} passages")
        for v in (a.variants.split(",") if a.variants else []):
            for s in [int(x) for x in a.seeds.split(",")]:
                r = train_on(v, s, trf, dvf, f"screen_{reg}", a.device, a.oversample if reg == "both" else 1)
                log(f"{reg} {v} s{s}: best {r['best']} epochs {r['epochs_run']}")


def train_on(variant, seed, trf, dvf, tag, device, oversample):
    """train_nn on explicit file lists. With oversample > 1, screen videos (marked `_lab`) are sampled that many
    times more often per note, so ~5k screen notes are not swamped by 43k GuitarSet notes."""
    for d in trf:
        d["_weight"] = oversample if d.get("_lab") else 1
    return T.train_nn(variant, seed, None, None, tag, device=device, quiet=True, train_files=trf, dev_files=dvf)


def cmd_mix(a):
    """GuitarSet test player 05 and the on-screen test videos, side by side, for each training regime."""
    vids = load_screen()
    _, dv, test = screen_split(vids)
    gz = load_gz2h()
    gz_test = [d for d in gz if d["side"] == "test"]
    gz_dv = [d for d in gz if d["side"] == "dev"]
    test = test + gz_test
    gs_test = T.files_of(T.SPLIT["test"])
    gs_dev = T.files_of(T.SPLIT["dev"])
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = {}
    for reg in [r for r in ("guitarset", "screen", "both", "all") if r == "guitarset" or T.hmm_path(f"learned_{r}").exists()]:
        tag = "main" if reg == "guitarset" else f"screen_{reg}"
        L = T.load_costs("learned" if reg == "guitarset" else f"learned_{reg}")
        Lc = T.load_costs("learned_cnn" if reg == "guitarset" else f"learned_cnn_{reg}")
        decs = {"hmm_learned": lambda ns, L=L: fg.decode(ns, L),
                "hmm_learned+cnn": lambda ns, Lc=Lc: fg.decode(ns, Lc, extra=T.neg_cnn(ns))}
        for v in ("c_noise", "d"):
            cfg = T.VARIANTS[v]
            seeds = [s for s in T.SEEDS if (T.CK / tag / f"{v}-s{s}" / "best.pt").exists()]
            if not seeds:
                continue
            ms = [T.nn_model(tag, v, s) for s in seeds]
            hmm = Lc if cfg["cnn"] else L
            dev_set = {"guitarset": gs_dev, "screen": dv, "both": gs_dev + dv, "all": gs_dev + dv + gz_dv}[reg]
            if cfg["cnn"]:
                dev_set = [d for d in dev_set if d.get("audio", True)]
            lam, lsc = T.tune_lambda(ms, cfg["cnn"], hmm, dev_set)
            for s, m in zip(seeds, ms):
                decs[f"nn_{v}+hmm/s{s}"] = T.nn_decoder([m], cfg["cnn"], hmm, lam)
            decs[f"nn_{v}+hmm/ensemble"] = T.nn_decoder(ms, cfg["cnn"], hmm, lam)
            out.setdefault(reg, {})[f"lambda_{v}"] = {"lambda": lam, "dev": lsc}
        for name, dec in decs.items():
            audio_only = "cnn" in name or name.startswith("nn_d")
            st = [d for d in test if d.get("audio")] if audio_only else test
            s1 = score_set(dec, gs_test, "true")
            s2 = score_set(dec, st, "true")
            out.setdefault(reg, {})[name] = {"guitarset_test": T.bootstrap(s1["per_file"], "pos_exact"),
                                             "screen_test": per_channel(s2["per_file"], "pos_exact"),
                                             "screen_test_videos": len(st)}
            log(f"mix {reg} {name}: GS {out[reg][name]['guitarset_test']['p']} screen {out[reg][name]['screen_test']['all']['p']}")
    res["training_regimes"] = {"screen_train_videos": [d["file"] for d in screen_split(vids)[0]],
                               "gz2h_train_videos": [d["file"] for d in load_gz2h(with_seq=True) if d["side"] == "train"],
                               "gz2h_dev_videos": [d["file"] for d in gz_dv], "gz2h_test_videos": [d["file"] for d in gz_test],
                               "note": "lambda (NN weight in the joint decoder) tuned per regime on that regime's dev set; "
                                       "screen_test keys: erik_eklund, three_kings, gz2h (timed runs), all",
                               "screen_dev_videos": [d["file"] for d in dv],
                               "screen_test_videos": [d["file"] for d in test], "results": out}
    OUT.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- 3. end to end
def cmd_e2e(a):
    vids = [d for d in load_screen() if d["side"] == "test" and d.get("has_bp")]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    pick = a.models.split(",")
    allp = decoders()
    regs = res.get("training_regimes", {}).get("results", {})
    for reg in ("screen", "both", "all"):
        if T.hmm_path(f"learned_{reg}").exists():
            L = T.load_costs(f"learned_{reg}"); Lc = T.load_costs(f"learned_cnn_{reg}")
            allp[f"hmm_learned[{reg}]"] = lambda ns, L=L: fg.decode(ns, L)
            allp[f"hmm_learned+cnn[{reg}]"] = lambda ns, Lc=Lc: fg.decode(ns, Lc, extra=T.neg_cnn(ns))
            for v in ("c_noise", "d"):
                tag = f"screen_{reg}"
                seeds = [x for x in T.SEEDS if (T.CK / tag / f"{v}-s{x}" / "best.pt").exists()]
                if seeds and f"lambda_{v}" in regs.get(reg, {}):
                    cnn = T.VARIANTS[v]["cnn"]
                    allp[f"nn_{v}+hmm/ensemble[{reg}]"] = T.nn_decoder(
                        [T.nn_model(tag, v, x) for x in seeds], cnn, Lc if cnn else L, regs[reg][f"lambda_{v}"]["lambda"])
    if CURVE_OUT.exists() and "selection" in json.loads(CURVE_OUT.read_text()):
        allp.update(selection_decoders())
    out = {}
    for name in pick:
        dec = allp[name]
        vs = [d for d in vids if d.get("audio")] if ("cnn" in name or name.startswith(("nn_d", "playing_model"))) else vids
        sc = score_set(dec, vs, "bp")
        per = {}
        for p in sc["per_file"]:
            d = next(x for x in vs if x["file"] == p["file"])
            per[p["file"]] = {"channel": d["channel"], "ref_notes": p["n_ref"], "bp_notes_in_video": p["n_pred"],
                              "tuning_shift": d["tuning_shift"],
                              "recall_50": p["recall_50"]["p"], "precision_50_in_runs": (p["precision_50"] or {}).get("p"),
                              "recall_100": p["recall_100"]["p"], "precision_100_in_runs": (p["precision_100"] or {}).get("p"),
                              "position_exact_matched": p["position"]["exact"]["p"],
                              "e2e_recall": p["e2e_recall"]["p"], "e2e_precision": (p["e2e_precision"] or {}).get("p")}
        out[name] = {"videos": len(vs), "recall_50": per_channel(sc["per_file"], "recall_50"),
                     "precision_50_in_runs": per_channel(sc["per_file"], "precision_50"),
                     "recall_100": per_channel(sc["per_file"], "recall_100"),
                     "position_exact_matched": per_channel(sc["per_file"], "pos_exact"),
                     "e2e_recall": per_channel(sc["per_file"], "e2e_recall"),
                     "e2e_precision": per_channel(sc["per_file"], "e2e_precision"), "per_video": per}
        log(f"e2e {name}: recall50 {out[name]['recall_50']['all']['p']} e2e {out[name]['e2e_recall']['all']['p']}")
    res["end_to_end_basic_pitch"] = out
    OUT.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- GuitarZero2Hero (gta-video reader)
GZ_SL = GH / "gta-video/data/screen_labels"
CACHE_GZ = ROOT / "outputs/cache/playing_model/screen_gz2h"
SEQ_SPACING = 0.25


def tab_shift_at(rows, t):
    for r in rows:
        if r.get("kind") == "tuning" and r["t"] <= t <= (r.get("t_end") or 1e9):
            return int(r.get("tab_shift") or 0)
    return 0


def cmd_data_gz2h(a):
    """Every GZ2H lesson present in gta-video/data/screen_labels (whatever ids are there now)."""
    from tutortab.tab_predict import StringCNN
    cnn = StringCNN(GH / "gta-features/models/string_cnn.pt")
    cnn._load()
    CACHE_GZ.mkdir(parents=True, exist_ok=True)
    sd = sides()
    used = []
    for f in sorted(GZ_SL.glob("*.jsonl")):
        vid = f.stem
        out = CACHE_GZ / f"{vid}.json"
        used.append(vid)
        if out.exists() and not a.force:
            continue
        t0 = time.time()
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rr, st = fg.gz2h_timed_runs(rows)
        seqs, sst = fg.gz2h_seq_passages(rows, spacing=SEQ_SPACING)
        true = [n for r in rr for n in r]
        spans = [[round(r[0]["t"] - 0.1, 4), round(r[-1]["t"] + 0.1, 4)] for r in rr]
        audio = next((p for p in (AUDIO / f"{vid}.m4a", AUDIO / f"{vid}.webm") if p.exists()), None)
        if true and audio is not None:
            au = cnn._tsm.load_audio(audio)
            opts = [te.positions_for(n["pitch"], "standard", 0, 22) for n in true]
            act = [dict(n, pitch=n["pitch"] + tab_shift_at(rows, n["t"])) for n in true]
            for n, pr in zip(true, cnn.string_probs(act, opts, audio, audio=au)):
                n["cnn"] = [round(x, 5) for x in pr] if pr is not None else None
        rec = {"file": vid, "channel": "gz2h", "side": sd.get(vid, "train"), "player": "screen", "mode": "gz2h",
               "style": "gz2h", "true": true, "bp": [], "spans": spans, "audio": bool(audio), "has_bp": False,
               "duration_s": spans[-1][1] if spans else 0.0, "stats": st, "seq_stats": sst, "seq": seqs,
               "n_in_runs": len(true), "runs": len(rr)}
        out.write_text(json.dumps(rec))
        log(f"{vid} {rec['side']}: {st} seq {sst} ({time.time() - t0:.0f}s)")
    (CACHE_GZ / "_ids_used.json").write_text(json.dumps({"ids": used, "source": str(GZ_SL),
                                                          "created": time.strftime("%Y-%m-%d %H:%M")}))


def load_gz2h(with_seq=False) -> list[dict]:
    out = []
    for f in sorted(CACHE_GZ.glob("*.json")):
        if f.name == "_ids_used.json":   # (video ids may start with "_" too)
            continue
        d = json.loads(f.read_text())
        if with_seq:
            out.append(d)
        elif d["true"]:
            out.append(d)
    return out


def seq_records(vids) -> list[dict]:
    """tab_seq passages as records: passages laid end to end 5 s apart (no timing; nominal spacing)."""
    out = []
    for d in vids:
        ns, spans, t0 = [], [], 0.0
        for p in d.get("seq") or []:
            q = [dict(n, t=round(n["t"] + t0, 4)) for n in p]
            spans.append([q[0]["t"] - 0.1, q[-1]["t"] + 0.1])
            ns.extend(q)
            t0 = q[-1]["t"] + 5.0
        if ns:
            out.append({"file": d["file"], "channel": "gz2h_seq", "side": d["side"], "player": "screen", "mode": "gz2h_seq",
                        "style": "gz2h_seq", "true": ns, "bp": [], "spans": spans, "audio": False, "duration_s": t0})
    return out


def cmd_ood_gz2h(a):
    """GuitarSet-only models on GZ2H test + dev lessons, untouched (timed runs; tab_seq panels separately)."""
    vids = [d for d in load_gz2h(with_seq=True) if d["side"] in ("test", "dev")]
    timed = [d for d in vids if d["true"]]
    seqs = seq_records(vids)
    decs = decoders()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    from run_tab_baseline import compact, pool_compact
    out = {}
    for name, dec in decs.items():
        audio_only = name.startswith(NEEDS_AUDIO)
        blk = {}
        sc = score_set(dec, timed, "true")
        blk["timed"] = {"videos": len(timed), "position_exact": T.bootstrap(sc["per_file"], "pos_exact"),
                        "by_side": {s: T.bootstrap([p for p, d in zip(sc["per_file"], timed) if d["side"] == s], "pos_exact")
                                    for s in ("test", "dev")},
                        "playability": pool_compact(sc["per_file"]).get("playability_pred")}
        if not audio_only:
            sq = score_set(dec, seqs, "true")
            blk["tab_seq"] = {"videos": len(seqs), "position_exact": T.bootstrap(sq["per_file"], "pos_exact")}
        out[name] = blk
        log(f"gz2h ood {name}: timed {blk['timed']['position_exact']} seq {blk.get('tab_seq', {}).get('position_exact')}")
    per = [compact(te.evaluate(ref_tab(d), ref_tab(d), offset=0.0)) for d in timed]
    res["gz2h_ood_given_true_notes"] = {
        "predictors": out, "human_playability_timed": pool_compact(per).get("playability_ref"),
        "videos": {d["file"]: {"side": d["side"], "notes_in_runs": len(d["true"]), "runs": d["runs"], "stats": d["stats"],
                               "seq_stats": d["seq_stats"]} for d in vids},
        "note": "timed = tab_note rows, conf >= 0.6, timing cursor/red_highlight, one pass per panel, duplicate panels "
                "dropped, runs (gaps <= 2 s) of >= 8 notes; tab_seq = panels in reading order at a nominal 0.25 s per "
                "column, duplicates dropped; CNN-based predictors only on timed notes"}
    OUT.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- follow-up: lesson-data pool, curve, export
# The string CNN (gta-features/models/string_cnn.pt) was trained on the silver labels of 108 lessons
# (gta-features/data/silver/fewshot.jsonl); split.json lists the test/dev ones under "contamination".
SPLIT_JSON = json.loads((ROOT / "data/eval/split.json").read_text())
CNN_SEEN = set(sum(SPLIT_JSON["contamination"]["gta-features/models/string_cnn.pt"].values(), []))
POINTS = {"p0": 0.0, "p25": 0.25, "p50": 0.5, "p100": 1.0}
CURVE_OUT = ROOT / "results/playing-model-curve.json"


def pool_order():
    """On-screen train videos (Three Kings train minus the dev video, and GZ2H train lessons, timed runs and tab_seq
    panels of a lesson kept together), in a fixed order: sha256 of 'pm-curve:<id>'. Subsets are prefixes, so they nest."""
    vids = load_screen()
    tr, _, _ = screen_split(vids)
    gz = [d for d in load_gz2h(with_seq=True) if d["side"] == "train"]
    units = [("three_kings", d) for d in tr] + [("gz2h", d) for d in gz if d["true"] or d.get("seq")]
    units.sort(key=lambda u: hashlib.sha256(("pm-curve:" + u[1]["file"]).encode()).hexdigest())
    return units


def pool_train_files(point):
    units = pool_order()
    k = round(POINTS[point] * len(units))
    pick = units[:k]
    tk = [d for c, d in pick if c == "three_kings"]
    gz = [d for c, d in pick if c == "gz2h"]
    extra = tk + [d for d in gz if d["true"]] + seq_records(gz)
    for d in extra:
        d["_lab"] = True
    info = {"videos": [d["file"] for _, d in pick], "three_kings_videos": len(tk), "gz2h_lessons": len(gz),
            "notes_timed": sum(len(d["true"]) for d in tk) + sum(len(d["true"]) for d in gz),
            "notes_tab_seq": sum(len(d["true"]) for d in seq_records(gz)), "pool_size": len(units)}
    return T.files_of(T.SPLIT["train"]) + extra, info


def combined_dev(clean=True) -> dict:
    """Three sources, weighted equally (macro mean of per-source accuracy): GuitarSet player 04, the Three Kings dev
    video, the GZ2H dev lessons with timed notes. clean: drop dev videos the string CNN saw (-PWu3Ristmc)."""
    _, dv, _ = screen_split(load_screen())
    gz = [d for d in load_gz2h() if d["side"] == "dev"]
    if clean:
        gz = [d for d in gz if d["file"] not in CNN_SEEN]
        dv = [d for d in dv if d["file"] not in CNN_SEEN]
    return {"guitarset": T.files_of(T.SPLIT["dev"]), "three_kings": dv, "gz2h": gz}


def macro_dev(dec, devs) -> dict:
    per = {}
    for src, fs in devs.items():
        k, n = T.pos_acc(fs, dec)
        per[src] = {"k": k, "n": n, "p": round(k / max(1, n), 4)}
    return {"macro": round(statistics.mean(v["p"] for v in per.values()), 4), "per_source": per}


def cmd_pool_hmm(a):
    L0, Lc0 = T.load_costs("learned"), T.load_costs("learned_cnn")
    info = {}
    for pt in POINTS:
        trf, inf = pool_train_files(pt)
        L = fg.fit_hand_costs([d["true"] for d in trf])
        L.w_trans = L0.w_trans; L.name = f"learned[pool_{pt}]"
        Lc = fg.HandCosts.from_json(L.to_json()); Lc.w_extra = Lc0.w_extra; Lc.name = f"learned+cnn[pool_{pt}]"
        T.hmm_path(f"learned_pool_{pt}").write_text(json.dumps(L.to_json()))
        T.hmm_path(f"learned_cnn_pool_{pt}").write_text(json.dumps(Lc.to_json()))
        info[pt] = inf
        log(f"pool {pt}: {inf['three_kings_videos']} TK + {inf['gz2h_lessons']} GZ2H, {inf['notes_timed']} timed + "
            f"{inf['notes_tab_seq']} tab_seq notes")
    res = json.loads(CURVE_OUT.read_text()) if CURVE_OUT.exists() else {}
    res["points"] = info
    res["gz2h_ids_present"] = json.loads((CACHE_GZ / "_ids_used.json").read_text())
    CURVE_OUT.write_text(json.dumps(res, indent=1))


def cmd_pool_train(a):
    import torch
    torch.set_num_threads(a.threads)
    trf, _ = pool_train_files(a.point)
    dvf = [d for fs in combined_dev().values() for d in fs]   # early stopping: the three dev sources pooled
    r = train_on(a.variant, a.seed, trf, dvf, f"pool_{a.point}", a.device, 1)
    log(f"pool {a.point} {a.variant} s{a.seed}: best {r['best']} epochs {r['epochs_run']}")


def combo_decoder(models, hmm, lam):
    """BiGRU (with CNN input) and the CNN's own probabilities both as extra costs: lam * -log p_nn + w_cnn * -log p_cnn."""
    def dec(ns):
        lp = T.nn_logp(models, ns, True)
        c = fg.HandCosts.from_json(hmm.to_json())
        c.w_extra = 1.0
        return fg.decode(ns, c, extra=lam * np.where(np.isfinite(lp), -lp, 1e9) + hmm.w_extra * T.neg_cnn(ns))
    return dec


LAM_GRID = (0.1, 0.15, 0.25, 0.35, 0.5, 1.0, 2.0, 4.0)


def pool_models(pt, v):
    tag = f"pool_{pt}"
    seeds = [s for s in T.SEEDS if (T.CK / tag / f"{v}-s{s}" / "best.pt").exists()]
    return [T.nn_model(tag, v, s) for s in seeds], seeds


def tune_macro(make, devs):
    sc = {lam: macro_dev(make(lam), devs) for lam in LAM_GRID}
    best = max(LAM_GRID, key=lambda l: sc[l]["macro"])
    return best, {str(l): v["macro"] for l, v in sc.items()}, sc[best]


def candidates(devs, log_=True) -> dict:
    """Audio-input candidates for the product model; lambdas tuned on the combined dev (macro)."""
    Lc_gs = T.load_costs("learned_cnn")
    Lc = T.load_costs("learned_cnn_pool_p100")
    out = {"hmm_learned+cnn": {"dec": lambda ns: fg.decode(ns, Lc_gs, extra=T.neg_cnn(ns)), "lambda": None,
                               "cfg": {"checkpoints": [], "hmm": "learned_cnn", "lambda": 0.0, "cnn_weight": Lc_gs.w_extra}},
           "hmm_learned+cnn[pool]": {"dec": lambda ns: fg.decode(ns, Lc, extra=T.neg_cnn(ns)), "lambda": None,
                                     "cfg": {"checkpoints": [], "hmm": "learned_cnn_pool_p100", "lambda": 0.0,
                                             "cnn_weight": Lc.w_extra}}}
    for v in ("d", "d_bp"):
        ms, seeds = pool_models("p100", v)
        if len(ms) < 3:
            log(f"candidates: {v}[pool] has {len(ms)} seeds")
        if not ms:
            continue
        lam, grid, _ = tune_macro(lambda l, ms=ms: T.nn_decoder(ms, True, Lc, l), devs)
        out[f"nn_{v}[pool]+hmm"] = {"dec": T.nn_decoder(ms, True, Lc, lam), "lambda": lam, "lambda_grid": grid,
                                    "cfg": {"variant": v, "seeds": seeds, "hmm": "learned_cnn_pool_p100", "lambda": lam,
                                            "cnn_weight": 0.0}}
        if v == "d":
            lam, grid, _ = tune_macro(lambda l, ms=ms: combo_decoder(ms, Lc, l), devs)
            out["nn_d[pool]+cnn+hmm"] = {"dec": combo_decoder(ms, Lc, lam), "lambda": lam, "lambda_grid": grid,
                                         "cfg": {"variant": v, "seeds": seeds, "hmm": "learned_cnn_pool_p100",
                                                 "lambda": lam, "cnn_weight": Lc.w_extra}}
    return out


def test_sets(clean=False) -> dict:
    vids = load_screen()
    _, _, test = screen_split(vids)
    gz_test = [d for d in load_gz2h() if d["side"] == "test"]
    ts = {"guitarset": T.files_of(T.SPLIT["test"]),
          "erik_eklund": [d for d in test if d["channel"] == "erik_eklund" and d.get("audio")],
          "three_kings": [d for d in test if d["channel"] == "three_kings" and d.get("audio")],
          "gz2h": [d for d in gz_test if d.get("audio")]}
    if clean:
        ts = {k: [d for d in v if d["file"] not in CNN_SEEN] for k, v in ts.items()}
    return ts


def score_all(dec, ts) -> dict:
    from run_tab_baseline import pool_compact
    out = {}
    for k, fs in ts.items():
        sc = score_set(dec, fs, "true")
        out[k] = T.bootstrap(sc["per_file"], "pos_exact")
        out[k]["videos"] = len(fs)
        out[k]["playability"] = pool_compact(sc["per_file"]).get("playability_pred")
        if k == "guitarset":
            for m in ("comp", "solo"):
                out[k][m] = T.bootstrap([p for p in sc["per_file"] if p["mode"] == m], "pos_exact")["p"]
    return out


def cmd_select(a):
    """Choose the product model on the combined dev (clean), then score every candidate on every test set once."""
    devs = combined_dev(clean=True)
    devs_all = combined_dev(clean=False)
    cands = candidates(devs)
    res = json.loads(CURVE_OUT.read_text()) if CURVE_OUT.exists() else {}
    sel = {"dev_sources": {k: {"videos": [d["file"] for d in v] if k != "guitarset" else "player 04 (60 files)",
                               "notes": sum(len(d["true"]) for d in v)} for k, v in devs.items()},
           "weighting": "macro: mean of the three per-source exact-position accuracies (each source weight 1/3, "
                        "whatever its size); lambdas tuned on the same macro score",
           "candidates": {}}
    for name, c in cands.items():
        dv = macro_dev(c["dec"], devs)
        sel["candidates"][name] = {"dev": dv, "dev_incl_cnn_seen": macro_dev(c["dec"], devs_all)["macro"],
                                   "lambda": c["lambda"], "lambda_grid": c.get("lambda_grid"), "cfg": c["cfg"]}
        log(f"select {name}: dev macro {dv['macro']} {[(k, v['p']) for k, v in dv['per_source'].items()]} lambda {c['lambda']}")
    win = max(sel["candidates"], key=lambda n: sel["candidates"][n]["dev"]["macro"])
    sel["winner"] = win
    log(f"winner {win}")
    ts, tsc = test_sets(), test_sets(clean=True)
    for name, c in cands.items():
        sel["candidates"][name]["test"] = score_all(c["dec"], ts)
        sel["candidates"][name]["test_gz2h_clean"] = score_all(c["dec"], {"gz2h": tsc["gz2h"]})["gz2h"]
        log(f"test {name}: " + " ".join(f"{k} {v['p']}" for k, v in sel["candidates"][name]["test"].items()))
    res["selection"] = sel
    CURVE_OUT.write_text(json.dumps(res, indent=1))


def cmd_curve(a):
    """Learning curve: d trained on GuitarSet train + 0/25/50/100% of the on-screen train videos; each point's lambda
    tuned on the combined dev; test sets scored once per point."""
    res = json.loads(CURVE_OUT.read_text()) if CURVE_OUT.exists() else {}
    devs = combined_dev(clean=True)
    ts, tsc = test_sets(), test_sets(clean=True)
    out = {}
    for pt in POINTS:
        Lc = T.load_costs(f"learned_cnn_pool_{pt}")
        ms, seeds = pool_models(pt, "d")
        if not ms:
            continue
        lam, grid, dvb = tune_macro(lambda l, ms=ms: T.nn_decoder(ms, True, Lc, l), devs)
        r = {"fraction": POINTS[pt], "seeds": seeds, "lambda": lam, "dev": dvb,
             "test": score_all(T.nn_decoder(ms, True, Lc, lam), ts),
             "gz2h_clean": score_all(T.nn_decoder(ms, True, Lc, lam), {"gz2h": tsc["gz2h"]})["gz2h"]["p"],
             "per_seed": {}}
        for s, m in zip(seeds, ms):
            d1 = T.nn_decoder([m], True, Lc, lam)
            r["per_seed"][s] = {k: v["p"] for k, v in score_all(d1, ts).items()}
        out[pt] = r
        log(f"curve {pt}: " + " ".join(f"{k} {v['p']}" for k, v in r["test"].items()) + f" | seeds {r['per_seed']}")
    res["curve_d"] = out
    # like-for-like reference rows on the same (audio) test videos: the previous export and GuitarSet-only d
    ref = {}
    decs = decoders(variants=("c_noise", "d"))
    for name in ("nn_c_noise+hmm/ensemble", "nn_d+hmm/ensemble"):
        if name in decs:
            ref[f"guitarset_only/{name}"] = {k: {x: v[x] for x in ("p", "ci95_files", "n", "videos")}
                                             for k, v in score_all(decs[name], ts).items()}
            log(f"reference {name}: " + " ".join(f"{k} {v['p']}" for k, v in ref[f"guitarset_only/{name}"].items()))
    res["reference_rows_same_videos"] = ref
    CURVE_OUT.write_text(json.dumps(res, indent=1))


def cmd_clean(a):
    """Rows that use the string CNN, with the videos it saw (CNN_SEEN) removed: GZ2H test, pooled screen test,
    GZ2H OOD (test+dev). EE / Three Kings test contain none of them."""
    res = json.loads(OUT.read_text())
    vids = load_screen()
    _, _, test = screen_split(vids)
    gz = load_gz2h()
    gz_test = [d for d in gz if d["side"] == "test" and d.get("audio")]
    st = [d for d in test + gz_test if d.get("audio")]
    sets = {"gz2h_test": gz_test, "screen_test_pooled": st,
            "gz2h_ood_test_dev": [d for d in gz if d["side"] in ("test", "dev") and d.get("audio")]}
    decs = {f"guitarset/{k}": v for k, v in decoders().items()
            if "cnn" in k or k.startswith("nn_d") and k.endswith("ensemble")}
    for reg in ("screen", "both", "all"):
        tag = f"screen_{reg}"
        Lc = T.load_costs(f"learned_cnn_{reg}")
        decs[f"{reg}/hmm_learned+cnn"] = lambda ns, Lc=Lc: fg.decode(ns, Lc, extra=T.neg_cnn(ns))
        seeds = [s for s in T.SEEDS if (T.CK / tag / f"d-s{s}" / "best.pt").exists()]
        lam = res["training_regimes"]["results"][reg]["lambda_d"]["lambda"]
        decs[f"{reg}/nn_d+hmm/ensemble"] = T.nn_decoder([T.nn_model(tag, "d", s) for s in seeds], True, Lc, lam)
    out = {"cnn_seen_ids": sorted(CNN_SEEN), "seen_in_these_sets": {k: sorted(d["file"] for d in v if d["file"] in CNN_SEEN)
                                                                 for k, v in sets.items()}, "rows": {}}
    for name, dec in decs.items():
        row = {}
        for k, fs in sets.items():
            sc = score_set(dec, fs, "true")
            per = sc["per_file"]
            row[k] = {"all": T.bootstrap(per, "pos_exact"),
                      "clean": T.bootstrap([p for p in per if p["file"] not in CNN_SEEN], "pos_exact"),
                      "seen_only": T.bootstrap([p for p in per if p["file"] in CNN_SEEN], "pos_exact")}
        out["rows"][name] = row
        log(f"clean {name}: " + " ".join(f"{k} {v['all']['p']}->{v['clean']['p']}" for k, v in row.items()))
    res["cnn_contamination"] = out
    OUT.write_text(json.dumps(res, indent=1))


def selection_decoders() -> dict:
    """The product-model candidates with the lambdas `select` chose (no re-tuning)."""
    sel = json.loads(CURVE_OUT.read_text())["selection"]
    out = {}
    for name, c in sel["candidates"].items():
        cfg = c["cfg"]
        hmm = T.load_costs(cfg["hmm"])
        if not cfg.get("seeds"):
            out[name] = lambda ns, hmm=hmm: fg.decode(ns, hmm, extra=T.neg_cnn(ns))
            continue
        ms = [T.nn_model("pool_p100", cfg["variant"], x) for x in cfg["seeds"]]
        out[name] = combo_decoder(ms, hmm, cfg["lambda"]) if cfg["cnn_weight"] > 0 else \
            T.nn_decoder(ms, True, hmm, cfg["lambda"])
    out["playing_model(exported)"] = out[sel["winner"]]
    return out


def cmd_export_pool(a):
    """Export the winner of `select` to models/playing_model/ (same `playing_model` predictor)."""
    import shutil
    sel = json.loads(CURVE_OUT.read_text())["selection"]
    win = a.name or sel["winner"]
    c = sel["candidates"][win]["cfg"]
    dst = ROOT / "models/playing_model"
    for f in dst.glob("*.pt"):
        f.unlink()
    cks = []
    for s in c.get("seeds", []):
        n = f"{c['variant']}-pool-s{s}.pt"
        shutil.copy(T.CK / "pool_p100" / f"{c['variant']}-s{s}" / "best.pt", dst / n)
        cks.append(n)
    shutil.copy(T.hmm_path(c["hmm"]), dst / "hmm.json")
    cfg = {"name": win, "variant": c.get("variant"), "use_cnn": True, "lambda": c["lambda"],
           "cnn_weight": c["cnn_weight"], "checkpoints": cks, "hmm": "hmm.json",
           "cnn_model": "../gta-features/models/string_cnn.pt (sibling worktree); falls back to models/string_cnn.pt",
           "trained_on": "GuitarSet players 00-03 + on-screen train videos (Three Kings train, GZ2H train; "
                         "results/playing-model-curve.json points.p100)" if cks or "pool" in c["hmm"] else
                         "GuitarSet players 00-03 (costs); string CNN as in gta-features",
           "chosen_on": "combined dev (GuitarSet player 04 + Three Kings dev video + GZ2H dev lesson), macro mean",
           "created": time.strftime("%Y-%m-%d")}
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"exported {win} -> {dst}: {cfg}")


ABOUT = {
    "about": "Playing model on on-screen tabs (gta-printed screen reader, 78/80 notes right when checked by eye). "
             "scripts/playing_model_screen.py; GuitarSet side in results/playing-model.json.",
    "reference": __doc__.split("Reference notes: ")[1].split("Split:")[0].replace("\n", " ").strip(),
    "split": "data/eval/split.json (frozen): Erik Eklund test only; Three Kings train/test; 1 Three Kings train video "
             "held out as on-screen dev (the first by sha256 of 'pm-screen-dev:<id>').",
    "bootstrap": "ci95_files = 2.5/97.5 percentiles of 2000 resamples of videos (pooled ratio per resample)",
}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("ood"); p.add_argument("--no-neural", action="store_true")
    p = sub.add_parser("train"); p.add_argument("--variants", default="c_noise,d"); p.add_argument("--device", default="cpu")
    p.add_argument("--regimes", default="screen,both"); p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--oversample", type=int, default=4)
    sub.add_parser("mix")
    p = sub.add_parser("data-gz2h"); p.add_argument("--force", action="store_true")
    sub.add_parser("ood-gz2h")
    p = sub.add_parser("e2e"); p.add_argument("--models", default="nearest_previous,string_cnn,hmm_learned,hmm_learned+cnn")
    sub.add_parser("pool-hmm")
    p = sub.add_parser("pool-train"); p.add_argument("--point", required=True); p.add_argument("--variant", default="d")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    sub.add_parser("select"); sub.add_parser("curve"); sub.add_parser("clean")
    p = sub.add_parser("export-pool"); p.add_argument("--name", default=None)
    a = ap.parse_args()
    {"data": cmd_data, "ood": cmd_ood, "train": cmd_train, "mix": cmd_mix, "e2e": cmd_e2e, "data-gz2h": cmd_data_gz2h,
     "ood-gz2h": cmd_ood_gz2h, "pool-hmm": cmd_pool_hmm, "pool-train": cmd_pool_train, "select": cmd_select,
     "curve": cmd_curve, "clean": cmd_clean, "export-pool": cmd_export_pool}[a.cmd](a)


if __name__ == "__main__":
    main()
