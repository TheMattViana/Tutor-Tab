"""Band-mix proxy: dev set bandmix_dev_v1 (exact-label guitar + real backing stems), detector degradation, plausibility.

    . outputs/cache/runlogs/env8.sh
    $P scripts/bandmix.py prep                      # backing stems -> outputs/cache/bandmix/backing/
    $P scripts/bandmix.py solo                      # solo-guitar check of grade-A dev lessons (htdemucs stems on disk)
    $P scripts/bandmix.py build                     # data/bandmix/bandmix_dev_v1.json + mix audio in the cache
    $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90
    $P scripts/bandmix.py table                     # results/bandmix-dev-v1.json + markdown on stdout
    $P scripts/bandmix.py stats                     # plausibility: mixes vs train-side recordings
    $P scripts/bandmix.py sepfront                  # separation front end: GuitarSet mixes -> htdemucs_6s guitar (g)
                                                    #   and guitar + other (go) -> set <SET>sep (manifest + audio)
    $P scripts/bandmix.py septable --runs r2-s0,r6,name=dir,...   # raw vs separated, per level, best threshold each

Guitar sources: GuitarSet player 04 (all 60 takes, mono mic), and grade-A (registry v2, snapshot 516262d) dev lessons
that pass the solo-guitar check, in compact form (the scored windows = labelled spans +-3 s, as in the round-6
scorer, cut out and joined with 1 s of silence; references = v2 registry offsets, LISTEN_TIME_FIX). Backing: dev-side
sources of data/bandmix/backing_sources_v1.json only. Conditions per take:
  unmixed     the take as is (no bus)
  solo_bus    the take through the mix bus, no backing
  rand@L      backing excerpt at a random loud start, no stretch, guitar L dB re backing active RMS
  beat@L      (GuitarSet) backing time-stretched to the take's annotated tempo, a backing beat on the take's first beat
Levels L = +6, 0, -6, -12 dB. One backing song per take (round robin over a seeded order), the same excerpt and
bus for every level of a variant, so levels are paired. Scores: note onset + pitch at +-50 ms, offset 0, precision
inside labelled spans (train_listen.detect_scores), pooled per group with 95% bootstrap intervals over takes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import bandmix as bm  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

# BANDMIX_SET=v1 (default; 4 dev songs of backing_sources_v1.json) | v2 (MUSDB18-HQ "test" songs, research-only
#   licence, via the drop-in folder MUSDB_ROOT built by `musdb-root`)
#   | v3 (separated dev-side originals) | <set>sep (that set's GuitarSet mixes after a htdemucs_6s front end; `sepfront`)
def use_set(s):
    global SET, NAME, MANIFEST, MIXDIR, SCORES, RESULT
    SET = s
    NAME = f"bandmix_dev_{SET}"
    MANIFEST = ROOT / f"data/bandmix/{NAME}.json"
    MIXDIR = bm.CACHE / NAME
    SCORES = bm.CACHE / f"{NAME}.scores.jsonl"
    RESULT = ROOT / f"results/bandmix-dev-{SET}.json"


use_set(os.environ.get("BANDMIX_SET", "v1"))
# MUSDB18-HQ unpacked (test songs' drums / bass / vocals only) inside this worktree's cache; BANDMIX_MUSDB overrides
MUSDB = Path(os.environ.get("BANDMIX_MUSDB") or bm.CACHE / "musdb18hq")
MUSDB_ROOT = bm.CACHE / "musdb_root"
SOLO = ROOT / "data/bandmix/solo_check_dev.json"
SEED = 20261128
LEVELS = (6, 0, -6, -12)
GAP_S, PAD_S = 1.0, 3.0
SOLO_MAX_DB = -10.0          # lesson is "solo guitar" if non-guitar energy in its spans is <= -10 dB re the mix
LISTEN = ROOT.parent / "gta-listen/models/listening"
RUNS = {"r2-s0": LISTEN / "r2-s0", "r5-s0": LISTEN / "r5-s0", "r6": LISTEN / "export/r6"}
STEMDIR = ROOT.parent / "gta-listen/outputs/cache/listening/stems/htdemucs_6s"


def rng_of(*key) -> np.random.Generator:
    h = hashlib.sha256(("|".join(map(str, (SEED,) + key))).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- guitar items
def gs_dev():
    return sorted((d for d in TL.gs_items() if d["player"] == "04"), key=lambda d: d["id"])


def grade_a_dev():
    sc = TL.screen_items()
    roles, reg = TL.screen_roles(sc), TL.registry()
    return sorted((d for d in sc if roles.get(d["id"]) == "dev" and reg.get(d["id"], {}).get("label_grade") == "A"
                   and reg.get(d["id"], {}).get("channel") not in TL.DROP_CHANNELS), key=lambda d: d["id"])


def cmd_solo(a):
    """Non-guitar share inside the labelled spans: mix vs the htdemucs_6s guitar stem (least-squares scaled)."""
    out = {"rule": f"solo if 10 log10(E(mix - k*guitar_stem) / E(mix)) <= {SOLO_MAX_DB} dB inside the labelled "
                   "spans (k = least-squares scale); no stem on disk -> unchecked (left out)", "lessons": {}}
    reg = TL.registry()
    for it in grade_a_dev():
        g = STEMDIR / "guitar" / f"{Path(it['audio_src']).stem}.wav"
        rec = {"channel": reg.get(it["id"], {}).get("channel"), "style": reg.get(it["id"], {}).get("style")}
        if not g.exists():
            rec.update(solo=None, why="no guitar stem on disk")
        else:
            x = TL.audio_of(it)
            gs = bm.decode(g)
            n = min(len(x), len(gs))
            m = np.zeros(n, bool)
            for s0, s1 in it["spans"]:
                m[max(0, int(s0 * ld.SR)): max(0, int(s1 * ld.SR))] = True
            xm, gm = x[:n][m].astype(np.float64), gs[:n][m].astype(np.float64)
            k = float(np.dot(xm, gm) / (np.dot(gm, gm) + 1e-12))
            db = 10 * np.log10(np.mean((xm - k * gm) ** 2) / (np.mean(xm ** 2) + 1e-20) + 1e-12)
            rec.update(non_guitar_db=round(float(db), 2), scale=round(k, 3), solo=bool(db <= SOLO_MAX_DB))
        out["lessons"][it["id"]] = rec
        log(it["id"], rec)
    SOLO.write_text(json.dumps(out, indent=1))


def compact(it) -> dict:
    """Lesson item -> scored windows cut out and joined: audio, notes (t, pitch) and spans in compact time."""
    x = TL.audio_of(it)
    dur = len(x) / ld.SR
    ws = TL.merged_windows(it["spans"], PAD_S, dur)
    parts, notes, spans, segs, t = [], [], [], [], 0.0
    for w0, w1 in ws:
        seg = x[int(w0 * ld.SR): int(w1 * ld.SR)]
        parts += [seg, np.zeros(int(GAP_S * ld.SR), np.float32)]
        for n in it["notes"]:
            tl = n.get("t_label", n["t"])
            if w0 <= tl < w1:
                notes.append({"t": round(tl - w0 + t, 4), "t_label": round(tl - w0 + t, 4), "pitch": n["pitch"]})
        for s0, s1 in it["spans"]:
            a, b = max(s0, w0), min(s1, w1)
            if b > a:
                spans.append([round(a - w0 + t, 4), round(b - w0 + t, 4)])
        segs.append([round(t, 4), round(t + len(seg) / ld.SR, 4), round(w0, 4)])
        t += len(seg) / ld.SR + GAP_S
    return {"audio": np.concatenate(parts).astype(np.float32), "notes": sorted(notes, key=lambda n: (n["t"], n["pitch"])),
            "spans": spans, "segments": segs}


def gs_beats(gid):
    d = json.loads((ld.GS_DIR / "annotation" / f"{gid}.jams").read_text())
    beats = tempo = None
    for an in d["annotations"]:
        if an["namespace"] == "beat_position" and beats is None:
            beats = [float(o["time"]) for o in an["data"]]
        if an["namespace"] == "tempo" and tempo is None:
            tempo = float(an["data"][0]["value"])
    return tempo, beats


# --------------------------------------------------------------------------- build
def load_mix(mid) -> np.ndarray:
    return np.load(MIXDIR / f"{mid}.npy").astype(np.float32)


def take_record(kind, it, audio, notes, spans, extra):
    return {"take": it["id"], "kind": kind, "duration_s": round(len(audio) / ld.SR, 3), "notes": len(notes), **extra}


SEP_ROOT = bm.CACHE / "sep_root"


def set_sources():
    """v1: the 4 dev songs of backing_sources_v1.json; v2: MUSDB18-HQ test songs; v3: separated dev-side originals."""
    return {"v1": bm.load_sources, "v2": lambda: bm.stem_root_sources(MUSDB_ROOT),
            "v3": lambda: bm.stem_root_sources(SEP_ROOT)}[SET]()


def cmd_musdb_root(a):
    """Drop-in folder for MUSDB18-HQ: <MUSDB_ROOT>/<id> -> the song folder (drums/bass/vocals used; 'other' never),
    sides.json: MUSDB 'train' -> train, 'test' -> dev. Songs whose title words match a test-side song key are left out."""
    import re
    sides_v2 = json.loads(ld.SPLIT_V2.read_text())["videos"]
    test_keys = {d.get("song_key", "") for d in sides_v2.values() if d["side"] == "test"}
    MUSDB_ROOT.mkdir(parents=True, exist_ok=True)
    sides, dropped = {}, {}
    for part, side in (("train", "train"), ("test", "dev")):
        if not (MUSDB / part).is_dir():
            continue
        for d in sorted((MUSDB / part).iterdir()):
            if not d.is_dir():
                continue
            title = d.name.split(" - ", 1)[-1].lower()
            ws = {w for w in re.findall(r"[a-z']+", title) if len(w) > 3}
            hit = [k for k in test_keys if ws and ws <= set(k.split())]
            sid = re.sub(r"[^A-Za-z0-9]+", "_", d.name).strip("_")
            if hit:
                dropped[sid] = hit[:3]
                continue
            link = MUSDB_ROOT / sid
            if not link.exists():
                link.symlink_to(d)
            sides[sid] = side
    (MUSDB_ROOT / "sides.json").write_text(json.dumps(sides, indent=1))
    (ROOT / "data/bandmix/musdb_sides_v2.json").write_text(json.dumps(
        {"licence": "MUSDB18-HQ (Zenodo 3338373): research use only", "rule": cmd_musdb_root.__doc__,
         "sides": sides, "dropped_test_title_match": dropped}, indent=1))
    log(len(sides), "songs", sum(v == "train" for v in sides.values()), "train", len(dropped), "dropped")


def cmd_build(a):
    srcs = set_sources()
    bm.check_sources(srcs, {v for v, s in TL.ld.sides_v2().items() if s == "test"})
    bank = bm.Backing(srcs, "dev")
    MIXDIR.mkdir(parents=True, exist_ok=True)
    solo = json.loads(SOLO.read_text())["lessons"]
    takes = [("guitarset", it) for it in gs_dev()]
    takes += [("lesson", it) for it in grade_a_dev() if solo.get(it["id"], {}).get("solo")]
    order = rng_of("order").permutation(len(bank))
    man = {"name": NAME, "seed": SEED, "created": time.strftime("%Y-%m-%d"), "levels_db": list(LEVELS),
           "backing_sources": ("data/bandmix/backing_sources_v1.json (side dev)" if SET == "v1" else
                               "MUSDB18-HQ test songs (research-only licence), data/bandmix/musdb_sides_v2.json" if SET == "v2" else
                               "dev-side originals separated with htdemucs_6s, data/bandmix/sep_sides_v1.json"), "backing_ids": bank.ids,
           "level_definition": "guitar active RMS - backing active RMS (50 ms frames within 35 dB of the loudest)",
           "lesson_form": f"labelled spans +-{PAD_S} s cut out and joined with {GAP_S} s silence; refs = v2 offsets",
           "solo_check": str(SOLO.relative_to(ROOT)), "takes": [], "mixes": []}
    for i, (kind, it) in enumerate(takes):
        k = int(order[i % len(bank)])
        meta = bank.items[k]["meta"]
        if kind == "guitarset":
            g = TL.audio_of(it).astype(np.float32)
            notes, spans, segs = it["notes"], it["spans"], [[0.0, round(len(g) / ld.SR, 4), 0.0]]
            tempo, beats = gs_beats(it["id"])
            grms = bm.active_rms(g)
        else:
            c = compact(it)
            g, notes, spans, segs = c["audio"], c["notes"], c["spans"], c["segments"]
            tempo, beats = None, None
            m = np.zeros(len(g), bool)
            for s0, s1 in spans:
                m[int(s0 * ld.SR): int(s1 * ld.SR)] = True
            grms = bm.active_rms(g[m])
            np.save(MIXDIR / f"{it['id']}__ref.npy", np.array([[n["t"], n["pitch"]] for n in notes], np.float64))
            (MIXDIR / f"{it['id']}__ref.json").write_text(json.dumps({"notes": notes, "spans": spans}))
        man["takes"].append(take_record(kind, it, g, notes, spans, {"backing": meta["id"], "tempo": tempo,
                                                                    "guitar_active_rms": round(grms, 6),
                                                                    "segments": segs}))
        variants = [("rand", None)] + ([("beat", (tempo, beats))] if kind == "guitarset" and tempo and beats else [])
        jobs = [("unmixed", None, None, None), ("solo_bus", None, None, None)]
        for vname, tb in variants:
            # one backing excerpt per variant (segment-wise for lessons), shared by every level
            r = rng_of(it["id"], vname, "backing")
            back = np.zeros(len(g), np.float32)
            bits = []
            for s0, s1, _ in segs:
                n = int(round((s1 - s0) * ld.SR))
                if vname == "beat":
                    rate = bm.tempo_ratio(tb[0], meta["tempo"])
                    st, _ = bm.beat_aligned_start(meta, rate, tb[1][0], n / ld.SR, r)
                    ex, info = bank.excerpt(k, n, r, start_s=st, stretch=rate)
                    info["target_beat_s"] = tb[1][0]
                else:
                    ex, info = bank.excerpt(k, n, r)
                a0 = int(round(s0 * ld.SR))
                back[a0: a0 + n] = ex[: len(back) - a0]
                bits.append(info)
            for L in LEVELS:
                jobs.append((f"{vname}@{L:+d}", back, L, bits))
        for cond, back, L, bits in jobs:
            mid = f"{it['id']}__{cond}"
            rec = {"mix": mid, "take": it["id"], "kind": kind, "cond": cond, "backing": None if back is None else meta["id"]}
            if cond == "unmixed":
                y = g
            else:
                y, info = bm.mix_guitar(g, back, L, rng_of(it["id"], cond.split("@")[0], "bus"), guitar_rms=grms)
                rec.update(info)
                if back is not None:      # exact guitar share of the pre-bus energy in the guitar band (80-5000 Hz)
                    rec["guitar_band_share"] = round(bm.band_energy(g) / (bm.band_energy(g + back * info["backing_gain"]) + 1e-20), 4)
                if bits:
                    rec["excerpts"] = bits
            if not (MIXDIR / f"{mid}.npy").exists() or a.force:
                np.save(MIXDIR / f"{mid}.npy", y.astype(np.float16))
            man["mixes"].append(rec)
        log(kind, it["id"], meta["id"], len(jobs), "mixes")
    MANIFEST.write_text(json.dumps(man, indent=1))
    log("manifest", MANIFEST, len(man["takes"]), "takes", len(man["mixes"]), "mixes")


# --------------------------------------------------------------------------- score
def ref_item(take):
    if take["kind"] == "guitarset":
        it = next(d for d in TL.gs_items() if d["id"] == take["take"])
        return it
    r = json.loads((MIXDIR / f"{take['take']}__ref.json").read_text())
    return {"id": take["take"], "kind": "screen", "notes": r["notes"], "spans": r["spans"], "channel": "lesson"}


class Dets:
    def __init__(self):
        self.dev = TL.device()
        self.models = {}

    def model(self, run):
        if run not in self.models:
            from tutortab.listen_model import load
            self.models[run] = load(RUNS[run] / "best.pt", self.dev)[0]
        return self.models[run]

    def probs(self, run, mid, y):
        f = bm.CACHE / "probs" / NAME / run / f"{mid}.npz"
        if f.exists():
            z = np.load(f)
            return z["on"].astype(np.float32), z["fr"].astype(np.float32)
        from tutortab.listen_model import infer
        on, fr = infer(self.model(run), y, self.dev)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, on=on.astype(np.float16), fr=fr.astype(np.float16))
        return on, fr

    def notes(self, det, mid, y):
        if det == "basic_pitch":
            f = bm.CACHE / "bp" / NAME / f"{mid}.csv"
            if not f.exists():
                import soundfile as sf
                from transcribe_baseline import run_basic_pitch
                with tempfile.TemporaryDirectory() as td:
                    w = Path(td) / f"{mid}.wav"
                    sf.write(w, y, ld.SR)
                    run_basic_pitch(w, f)
            from tutortab.tab_io import notes_from_basic_pitch_csv
            return notes_from_basic_pitch_csv(f)
        from tutortab.listen_model import decode
        run, _, thr = det.partition("@")
        th = json.loads((RUNS[run] / "thresholds.json").read_text())
        on, fr = self.probs(run, mid, y)
        return decode(on, fr, float(thr) if thr else th["onset_thr"], th["frame_thr"])


def score_files():
    return sorted(SCORES.parent.glob(SCORES.stem + "*.jsonl"))


def cmd_score(a):
    man = json.loads(MANIFEST.read_text())
    takes = {t["take"]: t for t in man["takes"]}
    done = set()
    out_f = SCORES.with_suffix(f".{a.part}.jsonl") if a.part else SCORES
    for f in score_files():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            done.add((r["det"], r["mix"]))
    D = Dets()
    refs = {}
    dets = a.dets.split(",")
    with open(out_f, "a") as fh:
        for m in man["mixes"]:
            if a.kinds and m["kind"] not in a.kinds.split(","):
                continue
            todo = [d for d in dets if (d, m["mix"]) not in done]
            if not todo:
                continue
            y = load_mix(m["mix"])
            if m["take"] not in refs:
                refs[m["take"]] = ref_item(takes[m["take"]])
            it = refs[m["take"]]
            for det in todo:
                notes = D.notes(det, m["mix"], y)
                s = TL.detect_scores([it], {it["id"]: notes})[0]
                rec = {"det": det, "mix": m["mix"], "take": m["take"], "kind": m["kind"], "cond": m["cond"],
                       "backing": m["backing"], "n_pred": len(notes),
                       **{k: s[k] for k in ("recall_50ms", "precision_50ms", "recall_100ms", "precision_100ms")}}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            log(m["mix"], todo)


# --------------------------------------------------------------------------- table
def paired_diff(rows_a, rows_b, B=2000, seed=0):
    """F1(a) - F1(b) with a paired bootstrap over takes (same takes in both)."""
    import report_listen as RL  # noqa: F401
    ta = {r["take"]: r for r in rows_a}
    tb = {r["take"]: r for r in rows_b}
    ks = sorted(set(ta) & set(tb))

    def arr(rows):
        return (np.array([(rows[k]["precision_50ms"] or {}).get("k", 0) for k in ks], float),
                np.array([(rows[k]["precision_50ms"] or {}).get("n", 0) for k in ks], float),
                np.array([rows[k]["recall_50ms"]["k"] for k in ks], float),
                np.array([rows[k]["recall_50ms"]["n"] for k in ks], float))

    def f1(c, i):
        kp, np_, kr, nr = (x[i].sum(-1) for x in c)
        P, R = kp / np.maximum(np_, 1), kr / np.maximum(nr, 1)
        return np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
    ca, cb = arr(ta), arr(tb)
    idx = np.random.default_rng(seed).integers(0, len(ks), size=(B, len(ks)))
    full = float(f1(ca, np.arange(len(ks))[None])[0] - f1(cb, np.arange(len(ks))[None])[0])
    v = f1(ca, idx) - f1(cb, idx)
    return {"diff": round(full, 4), "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
            "takes": len(ks)}


def cmd_table(a):
    import report_listen as RL
    rows = [json.loads(l) for f in score_files() for l in f.read_text().splitlines()]
    dets = [d for d in ("basic_pitch", "r2-s0", "r5-s0", "r6@0.93", "r6@0.90") if any(r["det"] == d for r in rows)]
    conds = ["unmixed", "solo_bus"] + [f"{v}@{L:+d}" for v in ("rand", "beat") for L in LEVELS]
    out = {"name": NAME, "metric": "note onset+pitch, +-50 ms, offset 0, precision inside labelled spans; pooled; "
                                   "95% bootstrap over takes", "groups": {}, "paired": {}, "by_backing": {}}
    for kind in ("guitarset", "lesson"):
        for c in conds:
            for d in dets:
                rs = [r for r in rows if r["kind"] == kind and r["cond"] == c and r["det"] == d]
                if not rs:
                    continue
                out["groups"].setdefault(kind, {}).setdefault(c, {})[d] = {
                    "takes": len(rs), "f1": RL.f1_boot(rs, "50ms"), "recall": RL.bootstrap(rs, "recall_50ms"),
                    "precision": RL.bootstrap(rs, "precision_50ms"), "pred_per_ref": round(
                        sum(r["n_pred"] for r in rs) / max(1, sum(r["recall_50ms"]["n"] for r in rs)), 3)}
                if d != "basic_pitch":
                    bp = [r for r in rows if r["kind"] == kind and r["cond"] == c and r["det"] == "basic_pitch"]
                    if bp:
                        out["paired"].setdefault(kind, {}).setdefault(c, {})[f"{d} - basic_pitch"] = paired_diff(rs, bp)
                if c != "unmixed":
                    base = [r for r in rows if r["kind"] == kind and r["cond"] == "unmixed" and r["det"] == d]
                    out["paired"].setdefault(kind, {}).setdefault(c, {})[f"{d}: {c} - unmixed"] = paired_diff(rs, base)
        for b in sorted({r["backing"] for r in rows if r["kind"] == kind and r["backing"]}):
            for c in conds[2:]:
                for d in dets:
                    rs = [r for r in rows if r["kind"] == kind and r["cond"] == c and r["det"] == d and r["backing"] == b]
                    if rs:
                        out["by_backing"].setdefault(kind, {}).setdefault(b, {}).setdefault(c, {})[d] = {
                            "takes": len(rs), "f1": RL.f1_boot(rs, "50ms")["f1"]}
    RESULT.write_text(json.dumps(out, indent=1))
    for kind, g in out["groups"].items():
        print(f"\n#### {kind}\n")
        print("| condition | " + " | ".join(dets) + " |")
        print("|---|" + "---|" * len(dets))
        for c in conds:
            if c not in g:
                continue
            cells = []
            for d in dets:
                v = g[c].get(d)
                cells.append("" if not v else f"{v['f1']['f1']:.3f} [{v['f1']['ci95_files'][0]:.3f}, "
                             f"{v['f1']['ci95_files'][1]:.3f}] (R {v['recall']['p']:.2f} P {v['precision']['p']:.2f})")
            print(f"| {c} | " + " | ".join(cells) + " |")


# --------------------------------------------------------------------------- plausibility
def cmd_stats(a):
    """Spectral balance + guitar share of mixes vs train-side recordings (train backing songs: real own-guitar level
    from their separated guitar stem; train-side originals of song_pairs: spectral balance of the full mix)."""
    import csv
    man = json.loads(MANIFEST.read_text())
    out = {"mixes": {}, "train_songs": {}, "train_originals": {}}
    for c in ["unmixed", "solo_bus"] + [f"rand@{L:+d}" for L in LEVELS]:
        sh = []
        for m in man["mixes"]:
            if m["cond"] == c and m["kind"] == "guitarset":
                sh.append(bm.band_shares(load_mix(m["mix"])))
        out["mixes"][c] = {"n": len(sh), "band_shares_mean": np.round(np.mean(sh, 0), 4).tolist()}
    # train backing songs: own guitar level vs the 4-stem backing (what real recordings do)
    for s in bm.load_sources():
        if s["side"] != "train" or "dir" not in s:
            continue
        d = bm.expand(s["dir"])
        g = bm.decode(d / "guitar.wav")
        back = sum(bm.decode(d / f"{st}.wav")[: len(g)] for st in bm.STEMS if (d / f"{st}.wav").exists())
        full = bm.decode(d.parent / "audio.mp3") if (d.parent / "audio.mp3").exists() else None
        rec = {"guitar_minus_backing_db": round(20 * np.log10(bm.active_rms(g) / (bm.active_rms(back) + 1e-12)), 2),
               "guitar_band_share": round(bm.band_energy(g) / (bm.band_energy(g + back[: len(g)]) + 1e-20), 4)}
        if full is not None:
            rec["band_shares_full"] = bm.band_shares(full)
        out["train_songs"][s["id"]] = rec
        log(s["id"], rec)
    for L in LEVELS:
        for kind in ("guitarset", "lesson"):
            v = [m["guitar_band_share"] for m in man["mixes"] if m["cond"] == f"rand@{L:+d}" and m["kind"] == kind]
            if v:
                out["mixes"].setdefault(f"rand@{L:+d}", {})[f"guitar_band_share_{kind}"] = {
                    "median": round(float(np.median(v)), 4), "min": round(float(np.min(v)), 4), "max": round(float(np.max(v)), 4)}
    # train-side originals (full mixes, no separation): spectral balance only
    pairs = list(csv.DictReader(open(ROOT.parent / "gta-data/data/registry/song_pairs.csv")))
    ids = sorted({p["original_id"] for p in pairs if p["split"] == "train" and p["side"] == "train"} - bm.FORBIDDEN)
    rng = rng_of("stats-originals")
    pick = [ids[i] for i in rng.permutation(len(ids))]
    n = 0
    for v in pick:
        src = ld.audio_source(v)
        if src is None:
            continue
        x = bm.decode(src)
        out["train_originals"][v] = {"band_shares": bm.band_shares(x)}
        n += 1
        if n >= a.n_originals:
            break
    out["train_originals_mean"] = np.round(np.mean([r["band_shares"] for r in out["train_originals"].values()], 0), 4).tolist()
    out["bands_hz"] = bm.BANDS
    (ROOT / "results/bandmix-plausibility.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("mixes", "train_originals_mean")}, indent=1))
    print(json.dumps(out["train_songs"], indent=1))


SWEEP = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95)
SUMMARY_CONDS = ("rand@+0", "rand@-6", "rand@-12")


def sweep_run(run, run_dir=None, kinds=("guitarset",), conds=None, grid=SWEEP, mixes_only_cached=True):
    """Pooled F1 / R / P per (kind, cond, onset threshold) from probabilities (computed and cached if missing)."""
    from tutortab.listen_model import decode
    import report_listen as RL
    if run_dir is not None:
        RUNS[run] = Path(run_dir)
    man = json.loads(MANIFEST.read_text())
    takes = {t["take"]: t for t in man["takes"]}
    th = json.loads((RUNS[run] / "thresholds.json").read_text()) if (RUNS[run] / "thresholds.json").exists() else {}
    fthr = th.get("frame_thr", 0.2)
    D = Dets()
    per = {}
    refs = {}
    for m in man["mixes"]:
        if m["kind"] not in kinds or (conds and m["cond"] not in conds):
            continue
        on, fr = D.probs(run, m["mix"], load_mix(m["mix"]))
        if m["take"] not in refs:
            refs[m["take"]] = ref_item(takes[m["take"]])
        it = refs[m["take"]]
        for t in grid:
            s = TL.detect_scores([it], {it["id"]: decode(on, fr, t, fthr)})[0]
            per.setdefault((m["kind"], m["cond"], t), []).append(dict(s, take=m["take"]))
    out = {}
    for (k, c, t), rs in per.items():
        f = RL.f1_boot(rs, "50ms")
        out.setdefault(k, {}).setdefault(c, {})[str(t)] = {
            "f1": f["f1"], "ci95": f["ci95_files"], "r": RL.bootstrap(rs, "recall_50ms")["p"],
            "p": RL.bootstrap(rs, "precision_50ms")["p"]}
    return out


def summary_score(sw, kind="guitarset"):
    """Band-mix summary = mean pooled F1 over SUMMARY_CONDS at the onset threshold maximising that mean."""
    g = sw[kind]
    ts = sorted(g[SUMMARY_CONDS[0]], key=float)
    vals = {t: float(np.mean([g[c][t]["f1"] for c in SUMMARY_CONDS])) for t in ts}
    best = max(ts, key=lambda t: vals[t])
    return {"score": round(vals[best], 4), "onset_thr": float(best), "curve": {t: round(v, 4) for t, v in vals.items()}}


def cmd_sweep(a):
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for spec in a.runs.split(","):
        name, _, d = spec.partition("=")
        if name in res and not a.force:
            continue
        sw = sweep_run(name, d or None, kinds=tuple(a.kinds.split(",")))
        res[name] = {"sweep": sw, "summary": summary_score(sw)}
        Path(a.out).write_text(json.dumps(res, indent=1))
        log(name, res[name]["summary"])


# --------------------------------------------------------------------------- separation front end
SEP_PY = ROOT / ".venv-sep/bin/python"
SEPF_CONDS = ("unmixed", "rand@+6", "rand@+0", "rand@-6", "rand@-12")
SEPF_INPUTS = ("raw", "g", "go")       # the mix as is | htdemucs_6s guitar stem | guitar + other stems
SEPF_GRID = SWEEP + (0.97,)


def cmd_sepfront(a):
    """Pass this set's GuitarSet mixes (SEPF_CONDS) through htdemucs_6s (.venv-sep, mps); keep guitar and guitar + other
    as 16 kHz mono in set <SET>sep (cache audio + data/bandmix/bandmix_dev_<SET>sep.json). Resumable."""
    import soundfile as sf
    from scipy.signal import resample_poly
    base = SET
    man = json.loads(MANIFEST.read_text())
    mixes = [m for m in man["mixes"] if m["kind"] == "guitarset" and m["cond"] in SEPF_CONDS]
    ys = {m["mix"]: load_mix(m["mix"]) for m in mixes}
    use_set(base + "sep")
    MIXDIR.mkdir(parents=True, exist_ok=True)
    todo = [m for m in mixes if not (MIXDIR / f"{m['mix']}__go.npy").exists()]
    log(len(mixes), "mixes,", len(todo), "to separate")
    for i in range(0, len(todo), a.batch):
        part = todo[i: i + a.batch]
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir=bm.CACHE) as td:
            td = Path(td)
            wavs = []
            for m in part:
                w = td / f"{m['mix']}.wav"
                sf.write(w, ys[m["mix"]], ld.SR, subtype="FLOAT")
                wavs.append(str(w))
            r = subprocess.run([str(SEP_PY), "-m", "demucs.separate", "-n", "htdemucs_6s", "-d", "mps", "--float32",
                                "-o", str(td / "sep"), *wavs], capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"demucs failed: {r.stderr[-1500:]}")
            for m in part:
                sd = td / "sep" / "htdemucs_6s" / m["mix"]
                st = {}
                for k in ("guitar", "other"):
                    x, sr = sf.read(sd / f"{k}.wav", dtype="float32")
                    x = x.mean(1) if x.ndim == 2 else x
                    st[k] = resample_poly(x, ld.SR // 100, sr // 100).astype(np.float32) if sr != ld.SR else x
                n = len(ys[m["mix"]])
                for tag, y in (("g", st["guitar"]), ("go", st["guitar"] + st["other"])):
                    y = np.pad(y[:n], (0, max(0, n - len(y))))
                    np.save(MIXDIR / f"{m['mix']}__{tag}.npy", y.astype(np.float16))
        log(f"separated {min(i + a.batch, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)")
    out = {"name": NAME, "base": f"bandmix_dev_{base}", "created": time.strftime("%Y-%m-%d"),
           "separator": "htdemucs_6s (demucs 4.1, .venv-sep, -d mps, float32), stems summed to mono, resampled to 16 kHz",
           "inputs": {"g": "guitar stem", "go": "guitar + other stems"},
           "takes": [t for t in man["takes"] if t["kind"] == "guitarset"],
           "mixes": [dict(m, mix=f"{m['mix']}__{tag}", cond=f"{m['cond']}|{tag}", source_mix=m["mix"])
                     for m in mixes for tag in ("g", "go")]}
    MANIFEST.write_text(json.dumps(out, indent=1))
    log("manifest", MANIFEST, len(out["mixes"]), "mixes")


def cmd_septable(a):
    """Raw mix vs separated front end per detector and level (GuitarSet-04 takes). Each (detector, input) at the onset
    threshold maximising its own band-mix summary (mean F1 over rand 0 / -6 / -12 dB); paired bootstrap of
    separated - raw at each one's own threshold."""
    from tutortab.listen_model import decode
    import report_listen as RL
    base = SET
    runs = []
    for spec in a.runs.split(","):
        name, _, d = spec.partition("=")
        if d:
            RUNS[name] = Path(d)
        runs.append(name)
    per = {}       # (det, input, cond, thr) -> per-take score rows
    for inp in SEPF_INPUTS:
        use_set(base if inp == "raw" else base + "sep")
        man = json.loads(MANIFEST.read_text())
        takes = {t["take"]: t for t in man["takes"]}
        D, refs = Dets(), {}
        for m in man["mixes"]:
            c0, _, tag = m["cond"].partition("|")
            if m["kind"] != "guitarset" or c0 not in SEPF_CONDS or (tag or "raw") != inp:
                continue
            if m["take"] not in refs:
                refs[m["take"]] = ref_item(takes[m["take"]])
            it, y = refs[m["take"]], load_mix(m["mix"])
            s = TL.detect_scores([it], {it["id"]: D.notes("basic_pitch", m["mix"], y)})[0]
            per.setdefault(("basic_pitch", inp, c0, None), []).append(dict(s, take=m["take"]))
            for run in runs:
                fthr = json.loads((RUNS[run] / "thresholds.json").read_text()).get("frame_thr", 0.2)
                on, fr = D.probs(run, m["mix"], y)
                for t in SEPF_GRID:
                    s = TL.detect_scores([it], {it["id"]: decode(on, fr, t, fthr)})[0]
                    per.setdefault((run, inp, c0, t), []).append(dict(s, take=m["take"]))
        log("scored", inp)
    use_set(base)
    res = {"name": f"bandmix_dev_{base} separation front end", "metric": "GuitarSet-04 takes; note onset+pitch +-50 ms, "
           "offset 0; pooled F1, 95% bootstrap over takes; each (detector, input) at its own best summary threshold",
           "inputs": dict(raw="mix as is", g="htdemucs_6s guitar stem", go="guitar + other stems"), "dets": {}}
    for det in ["basic_pitch"] + runs:
        res["dets"][det] = {}
        for inp in SEPF_INPUTS:
            ts = sorted({k[3] for k in per if k[0] == det and k[1] == inp}, key=lambda t: -1 if t is None else t)
            summ = {t: float(np.mean([RL.f1_boot(per[(det, inp, c, t)], "50ms")["f1"] for c in SUMMARY_CONDS])) for t in ts}
            t = max(ts, key=lambda t: summ[t]) if None not in ts else None
            row = {"onset_thr": t, "summary": round(summ[t], 4), "levels": {}}
            for c in SEPF_CONDS:
                rs = per[(det, inp, c, t)]
                row["levels"][c] = {"f1": RL.f1_boot(rs, "50ms"), "recall": RL.bootstrap(rs, "recall_50ms")["p"],
                                    "precision": RL.bootstrap(rs, "precision_50ms")["p"], "takes": len(rs)}
                if inp != "raw":
                    t_raw = res["dets"][det]["raw"]["onset_thr"]
                    row["levels"][c]["minus_raw"] = paired_diff(rs, per[(det, "raw", c, t_raw)])
            res["dets"][det][inp] = row
    out = Path(a.out or ROOT / f"results/bandmix-sepfront-{base}.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"\n#### {res['name']} (F1 [95% CI]; sep rows: paired diff vs raw)\n")
    print("| detector | input | thr | summary | " + " | ".join(SEPF_CONDS) + " |")
    print("|---|---|---|---|" + "---|" * len(SEPF_CONDS))
    for det, d in res["dets"].items():
        for inp, row in d.items():
            cells = []
            for c in SEPF_CONDS:
                v = row["levels"][c]
                f = v["f1"]
                cell = f"{f['f1']:.3f} [{f['ci95_files'][0]:.3f}, {f['ci95_files'][1]:.3f}]"
                if "minus_raw" in v:
                    cell += f" ({v['minus_raw']['diff']:+.3f})"
                cells.append(cell)
            print(f"| {det} | {inp} | {row['onset_thr']} | {row['summary']:.4f} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    sub.add_parser("musdb-root")
    sub.add_parser("solo")
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--dets", default="basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90")
    s.add_argument("--part", default="", help="write to <scores>.<part>.jsonl (parallel scorers)")
    s.add_argument("--kinds", default="", help="only these take kinds (guitarset,lesson); default all")
    sf = sub.add_parser("sepfront")
    sf.add_argument("--batch", type=int, default=24)
    stb = sub.add_parser("septable")
    stb.add_argument("--runs", required=True, help="name[=run_dir],... ; basic_pitch is always included")
    stb.add_argument("--out", default="")
    sub.add_parser("table")
    sw = sub.add_parser("sweep")
    sw.add_argument("--runs", required=True, help="name[=run_dir],... (names in RUNS need no dir)")
    sw.add_argument("--kinds", default="guitarset,lesson")
    sw.add_argument("--out", default=str(ROOT / ("results/bandmix-sweep.json" if SET == "v1" else f"results/bandmix-sweep-{SET}.json")))
    sw.add_argument("--force", action="store_true")
    st = sub.add_parser("stats")
    st.add_argument("--n-originals", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "musdb-root":
        return cmd_musdb_root(a)
    if a.cmd == "prep":
        for s_ in set_sources():
            log(s_["id"], bm.prep_source(s_)["tempo"])
    else:
        {"solo": cmd_solo, "build": cmd_build, "score": cmd_score, "table": cmd_table, "stats": cmd_stats,
         "sweep": cmd_sweep, "sepfront": cmd_sepfront, "septable": cmd_septable}[a.cmd](a)


if __name__ == "__main__":
    main()
