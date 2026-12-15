"""End-to-end operating-point sweep and diagnosis for the Colab-fine-tuned Kong model (inference only, dev only).

    P="nice -n 10 .venv/bin/python"
    $P scripts/kong_e2e_sweep.py infer  [--results R] [--device mps]      # cache onset/frame/offset posteriors
    $P scripts/kong_e2e_sweep.py sweep  [--onsets ...] [--frames ...] [--minlens ...]
    $P scripts/kong_e2e_sweep.py diag   --op ONSET/FRAME/MINLEN            # Kong vs the r7 export on grade-A dev
    $P scripts/kong_e2e_sweep.py report                                  # results/kong-e2e-sweep.{md,json}

infer: best_weights.pt (fp16) -> float32 KongNoteModel, run on every dev item of the pack exactly as the Colab final
sweep (train.dev_windows / train.infer: 10 s chunks, 1 s overlap), posteriors cached under
outputs/cache/kong_sweep/<name>/probs/<id>.npz. FLACs are read directly (no full-pack decode).
sweep: every grid point decoded from the cache, scored exactly as scripts/cloud_import.py (notes inside spans +- 3 s;
TL.detect_scores at fixed offset; listen_e2e.e2e_file with the exported playing model), per-file rows in
outputs/cache/kong_sweep/<name>/sweep.files.jsonl (resumable), summary = listen_audit_table groups (time_fix_r9).
String-CNN probabilities are cached per note in this worktree (seeded from the source worktree's cache, which is only
read). The test split and Layla (Q_L-0Ryhmic) are never touched: only EV.split_items("dev") is scored.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from cloud_pack import FORBIDDEN, GH  # noqa: E402


def _cloud_ft():
    """This worktree's cloud_ft as a standalone package `cloud_ft`, so that the laptop scoring code (imported from the
    source worktree by cloud_pack.setup) keeps its own `tutortab` package."""
    import importlib
    import importlib.util
    if "cloud_ft" not in sys.modules:
        d = HERE / "src/tutortab/cloud_ft"
        spec = importlib.util.spec_from_file_location("cloud_ft", d / "__init__.py", submodule_search_locations=[str(d)])
        m = importlib.util.module_from_spec(spec)
        sys.modules["cloud_ft"] = m
        spec.loader.exec_module(m)
    return importlib.import_module("cloud_ft")


_cloud_ft()
from cloud_ft import sweep as SW  # noqa: E402

RESULTS = HERE / "outputs/cloud_results/mix_v1_kong_s0/results"
PACK = HERE / "outputs/cloud_pack/mix_v1"
CACHE = HERE / "outputs/cache/kong_sweep"
R7 = "r6_cleanAB_big25-s0@0.93"          # the r7 export (models/listening/export/r7) at its standing point
R7_FILES = "dev_lab3_r6_cleanAB_big25-s0@f1"
FPS, MIDI_LO = 100.0, 33


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def op_key(o, f, m, s=0.0) -> str:
    return f"{o:g}/{f:g}/{m:g}" + (f"/{s * 1000:+g}ms" if s else "")


# --------------------------------------------------------------------------- infer
def cmd_infer(a):
    import soundfile as sf
    import torch
    from cloud_ft import data as D
    from cloud_ft import kong as K
    from cloud_ft import train as T
    out = CACHE / a.name / "probs"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.results) / "config.json").read_text())
    hp = dict(T.DEFAULTS, **cfg["hp"])
    ck = torch.load(Path(a.results) / "best_weights.pt", map_location="cpu", weights_only=False)
    model = K.KongNoteModel()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    dev = a.device
    model.to(dev).eval()
    ks = K.key_range(hp["midi_lo"], hp["midi_hi"])
    pack = Path(a.pack)
    items = [it for it in D.read_items(pack) if it["split"] == "dev"]
    assert not any(it["id"] in FORBIDDEN for it in items)

    class FlacPack(D.Pack):          # reads one item's FLAC into memory instead of the decoded npy store
        def __init__(self):
            self._mm = {}

        def audio(self, it):
            if it["id"] not in self._mm:
                self._mm.clear()
                x, sr = sf.read(pack / it["audio"], dtype="int16", always_2d=False)
                assert sr == D.SR
                self._mm[it["id"]] = x
            return self._mm[it["id"]]

    pk = FlacPack()
    t0 = time.time()
    for i, it in enumerate(items):
        f = out / f"{it['id']}.npz"
        if f.exists():
            continue
        ws = []
        for w0, w1 in T.dev_windows(it):
            x = pk.read(it, w0, int(round((w1 - w0) * D.SR)))
            on, fr, off = infer3(model, x, dev, ks, hp, torch, K)
            ws.append((w0, on, fr, off))
        SW.save_probs(f, ws)
        log(f"{i + 1}/{len(items)} {it['id']} ({time.time() - t0:.0f} s)")
    (CACHE / a.name / "infer.json").write_text(json.dumps({"results": str(a.results), "step": ck.get("step"),
                                                           "device": dev, "n": len(items), "fp32": True}))
    log("done")


def infer3(model, x, dev, ks, hp, torch, K):
    """train.infer with the offset head kept too (same chunking, centre frames kept); float32, no autocast."""
    T_ = len(x) // K.HOP + 1
    cf, of = int(hp["infer_chunk_s"] * K.FPS), int(hp["infer_overlap_s"] * K.FPS)
    step = cf - 2 * of
    P = ks.stop - ks.start
    outs = [np.zeros((T_, P), np.float32) for _ in range(3)]
    starts = list(range(0, max(1, T_ - 2 * of), step)) or [0]
    n = (cf - 1) * K.HOP
    clips = []
    for s in starts:
        a0 = (s - of) * K.HOP
        seg = np.zeros(n, np.float32)
        lo, hi = max(0, a0), min(len(x), a0 + n)
        if hi > lo:
            seg[lo - a0: hi - a0] = x[lo:hi]
        clips.append((s, seg))
    with torch.no_grad():
        for i in range(0, len(clips), hp["infer_batch"]):
            grp = clips[i: i + hp["infer_batch"]]
            o = model(torch.from_numpy(np.stack([g[1] for g in grp])).to(dev))
            arr = [torch.sigmoid(o[k][..., ks].float()).cpu().numpy() for k in ("onset", "frame", "offset")]
            for j, (s, _) in enumerate(grp):
                lo, hi = s, min(T_, s + step)
                if hi > lo:
                    for dst, src in zip(outs, arr):
                        dst[lo:hi] = src[j][of: of + hi - lo]
    return outs


# --------------------------------------------------------------------------- laptop scoring context
class Ctx:
    def __init__(self, source_root: Path):
        from cloud_pack import setup
        here_cache = HERE / "outputs/cache/kong_sweep/cnn"
        self.TL, self.EV, self.ld = setup(source_root)
        import listen_audit_table as AT
        import listen_e2e as E
        import listen_stems as LS
        self.AT, self.E, self.LS = AT, E, LS
        # string-CNN cache: seeded once from the source worktree, then written here only
        src = E.CACHE / "cnn" / "mix"
        dst = here_cache / "cnn" / "mix"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
        E.CACHE = here_cache
        gs, sc = self.EV.split_items("dev")
        self.items = gs + sc
        assert not any(it["id"] in FORBIDDEN for it in self.items)
        self.reg = self.TL.registry()
        self.pool = E.Pool(cnn_tag="mix")
        self.fix = Path(os.environ["LISTEN_TIME_FIX"]).resolve()
        tf = json.loads(self.fix.read_text())["videos"]
        self.letters = {v: r["grade"] for v, r in tf.items()}
        self.ceil = {v: r.get("ceil50", 0) for v, r in tf.items()}

    def windows(self, it):
        from cloud_ft import train as T
        return T.dev_windows(it)

    def channel(self, it):
        r = self.reg.get(it["id"], {})
        return "guitarset" if it["kind"] == "guitarset" else r.get("channel", it["channel"])

    def score_file(self, it, notes, det) -> dict:
        TL, E, LS = self.TL, self.E, self.LS
        if it["kind"] == "screen":
            notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
        d = TL.detect_scores([it], {it["id"]: notes}, ref_fn=TL.ref_tab)[0]
        e = E.e2e_file(self.pool, LS.stem_item(it, "mix"), notes, TL.ref_tab, tol100=True)
        r = self.reg.get(it["id"], {})
        return {"det": det, "stem": "mix", "ref": "raw", "file": it["id"], "channel": self.channel(it),
                "style": "guitarset" if it["kind"] == "guitarset" else (r.get("style") or "unknown"),
                "recall_50ms": d["recall_50ms"], "precision_50ms": d["precision_50ms"],
                "recall_100ms": d["recall_100ms"], "precision_100ms": d["precision_100ms"],
                "e2e_recall": e["e2e_recall"], "e2e_precision": e["e2e_precision"],
                "e2e_recall_100": e["e2e_recall_100"], "e2e_precision_100": e["e2e_precision_100"],
                "position_exact": e.get("position_exact_matched")}

    def summarize(self, rows: list[dict]) -> dict:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        t = self.AT.table(fh.name, self.ceil, letters=self.letters)
        os.unlink(fh.name)
        out = {}
        for det, o in t.items():
            g = lambda k, m, x="f1": o.get(k, {}).get(m, {}).get(x)  # noqa: E731
            out[det] = {"standing": g("lesson_mean_A", "e2e_50"), "standing_recall": g("lesson_mean_A", "e2e_50", "recall"),
                        "standing_precision": g("lesson_mean_A", "e2e_50", "precision"),
                        "det_mean_A": g("lesson_mean_A", "det_50"), "det_recall_A": g("lesson_mean_A", "det_50", "recall"),
                        "det_precision_A": g("lesson_mean_A", "det_50", "precision"),
                        "e2e_mean_AB": g("lesson_mean_AB", "e2e_50"), "guitarset_det": g("guitarset", "det_50"),
                        "guitarset_e2e": g("guitarset", "e2e_50")}
        return out

    def grade_rows(self, rows):
        return [dict(r, grade=self.letters.get(r["file"])) for r in rows]


def read_rows(f: Path) -> dict:
    out = {}
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            out.setdefault(r["det"], {})[r["file"]] = r
    return out


# --------------------------------------------------------------------------- sweep
def grid(a):
    fl = lambda s: [float(x) for x in s.split(",") if x]  # noqa: E731
    return [(o, f, m) for f in fl(a.frames) for m in fl(a.minlens) for o in fl(a.onsets)]


def run_points(ctx, name, points, shifts=(0.0,)):
    probs_dir = CACHE / name / "probs"
    fj = CACHE / name / "sweep.files.jsonl"
    done = read_rows(fj)
    probs = {}
    with open(fj, "a") as fh:
        for (o, f, m) in points:
            for s in shifts:
                det = op_key(o, f, m, s)
                todo = [it for it in ctx.items if it["id"] not in done.get(det, {})]
                if not todo:
                    continue
                t0 = time.time()
                for it in todo:
                    if it["id"] not in probs:
                        probs[it["id"]] = SW.load_probs(probs_dir / f"{it['id']}.npz")
                    notes = SW.decode_item(probs[it["id"]], o, f, FPS, MIDI_LO, ctx.windows(it), min_len_s=m, shift_s=s)
                    r = ctx.score_file(it, notes, det)
                    done.setdefault(det, {})[it["id"]] = r
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                sm = ctx.summarize(list(done[det].values()))[det]
                log(f"{det}: standing {sm['standing']} det_A {sm['det_mean_A']} GS det {sm['guitarset_det']} "
                    f"({time.time() - t0:.0f} s)")
    return done


def cmd_sweep(a):
    ctx = Ctx(Path(a.source_root))
    shifts = [float(x) / 1000 for x in a.shifts_ms.split(",")] if a.shifts_ms else [0.0]
    run_points(ctx, a.name, grid(a), shifts)


def cmd_ablate(a):
    """Duration swap: Kong notes at --op with their durations quantile-mapped onto the r7 export's duration
    distribution (pooled over all dev items, notes inside the scoring windows), and the reverse (r7 notes with Kong's
    durations). Rows go to sweep.files.jsonl as 'abl:...' detectors (never picked as operating points)."""
    ctx = Ctx(Path(a.source_root))
    o, f, m = (float(x) for x in a.op.split("/")[:3])
    probs_dir = CACHE / a.name / "probs"
    TL = ctx.TL

    def win(it, ns):
        return TL.notes_in_windows(ns, TL.merged_windows(it["spans"], 3.0)) if it["kind"] == "screen" else ns
    kong = {it["id"]: win(it, SW.decode_item(SW.load_probs(probs_dir / f"{it['id']}.npz"), o, f, FPS, MIDI_LO,
                                             ctx.windows(it), min_len_s=m)) for it in ctx.items}
    r7 = {it["id"]: win(it, r7_notes(ctx, it)) for it in ctx.items}
    variants = {}
    for src_name, src, tgt in (("kong", kong, r7), ("r7", r7, kong)):
        ids = list(src)
        d = np.concatenate([[n.get("dur") or 0.0 for n in src[i]] for i in ids])
        t = np.concatenate([[n.get("dur") or 0.0 for n in tgt[i]] for i in ids])
        mapped = SW.quantile_map(d, t)
        k = 0
        out = {}
        for i in ids:
            out[i] = [dict(n, dur=round(float(mapped[k + j]), 4)) for j, n in enumerate(src[i])]
            k += len(src[i])
        variants[f"abl:{src_name}@{a.op}|dur=" + ("r7" if src_name == "kong" else "kong")] = out
    variants[f"abl:r7@{R7}|rescored"] = r7          # sanity: must reproduce the r7 export's standing score
    fj = CACHE / a.name / "sweep.files.jsonl"
    done = read_rows(fj)
    with open(fj, "a") as fh:
        for det, notes in variants.items():
            for it in ctx.items:
                if it["id"] in done.get(det, {}):
                    continue
                r = ctx.score_file(it, notes[it["id"]], det)
                done.setdefault(det, {})[it["id"]] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
            log(f"{det}: {ctx.summarize(list(done[det].values()))[det]}")


# --------------------------------------------------------------------------- diag
def r7_notes(ctx, it):
    from tutortab.tab_io import notes_from_basic_pitch_csv
    f = ctx.ld.CACHE / "stems" / ctx.ld.tagged("notes") / R7 / "mix" / f"{it['id']}.csv"
    return notes_from_basic_pitch_csv(f)


def matched_position_acc(ctx, it, notes, tol=0.05):
    """String/fret accuracy of the playing model on the correctly detected notes (pitch + onset within tol), and the
    same restricted to the notes both detectors found (via `common` filter by the caller)."""
    TL, E, LS = ctx.TL, ctx.E, ctx.LS
    if it["kind"] == "screen":
        notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
    pred = ctx.pool.tab(LS.stem_item(it, "mix"), notes)
    ref = TL.ref_tab(it, standard_pitch=True)
    rn = [n for n in ref["notes"] if n.get("string") is not None and n.get("fret") is not None]
    spans = ref.get("spans") or ref.get("full_spans") or []
    if spans:
        rn = [n for n in rn if SW.S.in_spans(n["t"], [tuple(s) for s in spans])]
    pairs = SW.S.match_notes(rn, pred, tol)
    out = []
    for i, j in pairs:
        r, p = rn[i], pred[j]
        out.append({"ref_i": i, "t": r["t"], "pitch": r["pitch"], "ok": (p["string"] == r["string"] and
                                                                          p["fret"] == r["fret"])})
    return out, rn, pred


def grade_a_lessons(ctx):
    return [it for it in ctx.items if it["kind"] == "screen" and ctx.letters.get(it["id"]) == "A"
            and it["id"] not in SW.S.EXCL and ctx.channel(it) not in SW.S.DROP_CHANNELS]


def kong_notes(ctx, name, it, op):
    o, f, m = (float(x) for x in op.split("/")[:3])
    ns = SW.decode_item(SW.load_probs(CACHE / name / "probs" / f"{it['id']}.npz"), o, f, FPS, MIDI_LO,
                        ctx.windows(it), min_len_s=m)
    return ctx.TL.notes_in_windows(ns, ctx.TL.merged_windows(it["spans"], 3.0)) if it["kind"] == "screen" else ns


def shift_of(it):
    return it.get("tuning_shift", 0) if it["kind"] == "screen" else 0


def acc_on(ctx, it, notes, tol=0.05):
    """matched_position_acc as {ref_i: ok} plus the (ref_i -> input note) map for the matched notes."""
    acc, rn, pred = matched_position_acc(ctx, it, notes, tol)
    pairs = dict(SW.S.match_notes(rn, pred, tol))
    sh = shift_of(it)
    src = {i: dict(pred[j], pitch=pred[j]["pitch"] + sh) for i, j in pairs.items()}
    return {x["ref_i"]: x["ok"] for x in acc}, src, rn


def mean_ok(d):
    v = list(d)
    return round(float(np.mean(v)), 4) if v else None


def per_lesson(rows, A, ctx):
    out = []
    for it in A:
        r = rows[it["id"]]
        kr, nr = r["recall_50ms"]["k"], r["recall_50ms"]["n"]
        kp, np_ = (r["precision_50ms"] or {}).get("k", 0), (r["precision_50ms"] or {}).get("n", 0)
        ekr, enr = r["e2e_recall"]["k"], r["e2e_recall"]["n"]
        ekp, enp = (r["e2e_precision"] or {}).get("k", 0), (r["e2e_precision"] or {}).get("n", 0)
        f1 = lambda p, q: 2 * p * q / (p + q) if p + q else 0.0  # noqa: E731
        P, R = kp / max(1, np_), kr / max(1, nr)
        eP, eR = ekp / max(1, enp), ekr / max(1, enr)
        out.append({"file": it["id"], "group": "gz2h" if ctx.channel(it) == SW.S.GZ_CHANNEL else "printed",
                    "det_P": round(P, 4), "det_R": round(R, 4), "det_F1": round(f1(P, R), 4), "n_pred": np_,
                    "n_ref": nr, "e2e_F1": round(f1(eP, eR), 4),
                    "ratio": round(f1(eP, eR) / f1(P, R), 4) if f1(P, R) else None,
                    "_c": (kr, nr, kp, np_, ekr, enr, ekp, enp)})
    return out


def pooled(pl):
    c = np.sum([r["_c"] for r in pl], axis=0)
    f1 = lambda k1, n1, k2, n2: (lambda R, P: 2 * P * R / (P + R) if P + R else 0.0)(k1 / max(1, n1), k2 / max(1, n2))  # noqa: E731
    d, e = f1(*c[:4]), f1(*c[4:])
    return {"det_F1_micro": round(d, 4), "e2e_F1_micro": round(e, 4), "ratio_micro": round(e / d, 4) if d else None,
            "det_F1_macro_lessons": round(float(np.mean([r["det_F1"] for r in pl])), 4),
            "e2e_F1_macro_lessons": round(float(np.mean([r["e2e_F1"] for r in pl])), 4)}


def lesson_boot(pa, pb, n=10000, seed=0):
    """Paired bootstrap over lessons (plain resampling of the grade-A lessons): CI of a - b for the micro-pooled and
    the per-lesson macro F1, detection and e2e."""
    rng = np.random.default_rng(seed)
    k = len(pa)
    ca, cb = np.array([r["_c"] for r in pa], float), np.array([r["_c"] for r in pb], float)
    fa = np.array([[r["det_F1"], r["e2e_F1"]] for r in pa])
    fb = np.array([[r["det_F1"], r["e2e_F1"]] for r in pb])

    def mf1(c):
        R, P = c[:, 0] / np.maximum(1, c[:, 1]), c[:, 2] / np.maximum(1, c[:, 3])
        dd = np.where(P + R > 0, 2 * P * R / np.maximum(1e-12, P + R), 0)
        R2, P2 = c[:, 4] / np.maximum(1, c[:, 5]), c[:, 6] / np.maximum(1, c[:, 7])
        ee = np.where(P2 + R2 > 0, 2 * P2 * R2 / np.maximum(1e-12, P2 + R2), 0)
        return dd, ee
    idx = rng.integers(0, k, size=(n, k))
    sa, sb = ca[idx].sum(1), cb[idx].sum(1)
    da, ea = mf1(sa)
    db, eb = mf1(sb)
    q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]  # noqa: E731
    ma, mb = fa[idx].mean(1), fb[idx].mean(1)
    return {"n": n, "lessons": k, "det_micro_diff_ci": q(da - db), "e2e_micro_diff_ci": q(ea - eb),
            "det_macro_diff_ci": q(ma[:, 0] - mb[:, 0]), "e2e_macro_diff_ci": q(ma[:, 1] - mb[:, 1]),
            "p_e2e_micro_diff_le_0": round(float(np.mean(ea - eb <= 0)), 4)}


def overlaps_same_string(notes, sustain=0.0):
    """Pairs of notes where one starts while the other still sounds and their candidate string sets intersect."""
    from tutortab import tab_eval as te
    ns = sorted(notes, key=lambda n: n["t"])
    cand = [{s for s, _ in te.positions_for(int(n["pitch"]), "standard", 0, 22)} for n in ns]
    c = 0
    for i, n in enumerate(ns):
        end = n["t"] + max(n.get("dur") or 0.0, sustain)
        j = i + 1
        while j < len(ns) and ns[j]["t"] < end:
            if ns[j]["t"] > n["t"] + 1e-6 and cand[i] & cand[j]:
                c += 1
            j += 1
    return c


def cmd_diag2(a):
    """Coordinator's extra diagnostics (1-7) on the grade-A dev lessons, Kong (at --ops) vs the r7 export."""
    ctx = Ctx(Path(a.source_root))
    A = grade_a_lessons(ctx)
    rows = read_rows(CACHE / a.name / "sweep.files.jsonl")
    r7rows = laptop_rows(ctx, R7_FILES)
    ops = a.ops.split(",")
    res = {"lessons": [it["id"] for it in A], "ops": ops}
    # 1. per-lesson table + pooled + bootstrap
    pl = {"r7": per_lesson(r7rows, A, ctx)}
    for op in ops:
        pl[f"kong@{op}"] = per_lesson(rows[op], A, ctx)
    res["per_lesson"] = {k: [{x: y for x, y in r.items() if x != "_c"} for r in v] for k, v in pl.items()}
    res["pooled"] = {k: pooled(v) for k, v in pl.items()}
    res["lesson_bootstrap"] = {f"kong@{op}_vs_r7": lesson_boot(pl[f"kong@{op}"], pl["r7"]) for op in ops}
    res["standing_bootstrap_10k"] = {}
    for op in ops:
        ka, kb = ctx.grade_rows(list(rows[op].values())), ctx.grade_rows(list(r7rows.values()))
        res["standing_bootstrap_10k"][f"kong@{op}_vs_r7"] = {
            "e2e": SW.paired_bootstrap(ka, kb, n=10000), "det": SW.paired_bootstrap(ka, kb, n=10000,
                                                                                 key_r="recall_50ms", key_p="precision_50ms")}
    log("1 done")
    # 2-5, 7 per detector
    dets = {"r7": lambda it: ctx.TL.notes_in_windows(r7_notes(ctx, it), ctx.TL.merged_windows(it["spans"], 3.0))}
    for op in ops:
        dets[f"kong@{op}"] = (lambda op_: lambda it: kong_notes(ctx, a.name, it, op_))(op)
    full, srcs, oracle, stats = {}, {}, {}, {}
    for dn, fn in dets.items():
        full[dn], srcs[dn], oracle[dn] = {}, {}, {}
        errs, durs, ovl, secs, pitches, dups = [], [], 0, 0.0, [], 0
        for it in A:
            notes = fn(it)
            ok, src, rn = acc_on(ctx, it, notes)
            full[dn][it["id"]], srcs[dn][it["id"]] = ok, src
            # 2. oracle TP filter: only the matched notes go to the playing model
            ok2, _, _ = acc_on(ctx, it, list(src.values()))
            oracle[dn][it["id"]] = ok2
            # 3. signed onset error (audio-pitch refs, as detection scoring)
            ref = [{"t": n["t"], "pitch": n["pitch"]} for n in ctx.TL.ref_tab(it)["notes"] if SW.S.in_spans(n["t"], it["spans"])]
            pin = [n for n in notes if SW.S.in_spans(n["t"], it["spans"])]
            errs += list(SW.onset_errors(ref, pin) * 1000)
            durs += [n.get("dur") or 0.0 for n in pin]
            ovl += overlaps_same_string([dict(n, pitch=n["pitch"] - shift_of(it)) for n in pin])
            secs += sum(b - a_ for a_, b in it["spans"])
            pitches += [n["pitch"] for n in pin]
            byp = {}
            for n in pin:
                byp.setdefault(n["pitch"], []).append(n["t"])
            dups += sum(int(np.sum(np.diff(sorted(v)) < 0.05)) for v in byp.values())
        e = np.array(errs)
        p = np.array(pitches)
        allok = [v for d in full[dn].values() for v in d.values()]
        oo = [v for d in oracle[dn].values() for v in d.values()]
        same = [full[dn][vid][i] for vid in oracle[dn] for i in oracle[dn][vid] if i in full[dn][vid]]
        same_o = [oracle[dn][vid][i] for vid in oracle[dn] for i in oracle[dn][vid] if i in full[dn][vid]]
        stats[dn] = {"pos_acc_full_sequence": mean_ok(allok), "n_matched": len(allok),
                     "pos_acc_oracle_tp_only": mean_ok(oo), "n_oracle": len(oo),
                     "pos_acc_same_notes_full_vs_oracle": [mean_ok(same), mean_ok(same_o)],
                     "onset_err_ms": {"mean": round(float(e.mean()), 2), "median": round(float(np.median(e)), 2),
                                      "std": round(float(e.std()), 2), "n": int(len(e))},
                     "dur_median_s": round(float(np.median(durs)), 3), "dur_p90_s": round(float(np.percentile(durs, 90)), 3),
                     "same_string_overlaps": ovl, "same_string_overlaps_per_s": round(ovl / secs, 3),
                     "pitch_min": int(p.min()), "pitch_max": int(p.max()),
                     "share_outside_40_88": round(float(np.mean((p < 40) | (p > 88))), 4),
                     "same_pitch_onsets_lt_50ms": dups, "n_notes": int(len(p))}
        log(f"{dn}: {stats[dn]}")
    res["per_det"] = stats
    # 5. common-notes test: labels matched by both; Kong notes with r7's attributes transplanted on those notes
    res["common"] = {}
    for op in ops:
        kn = f"kong@{op}"
        both = [(vid, i) for vid in full[kn] for i in full[kn][vid].keys() & full["r7"][vid].keys()]
        out = {"n": len(both), "acc_kong_own": mean_ok(full[kn][v][i] for v, i in both),
               "acc_r7_own": mean_ok(full["r7"][v][i] for v, i in both)}
        for var in ("dur", "dur+onset"):
            accs = []
            for it in A:
                vid = it["id"]
                ks = srcs[kn][vid]
                rs = srcs["r7"][vid]
                notes = kong_notes(ctx, a.name, it, op)
                repl = {}
                for i in ks.keys() & rs.keys():
                    key = (round(ks[i]["t"], 4), ks[i]["pitch"])
                    repl[key] = dict(ks[i], dur=rs[i].get("dur"), **({"t": rs[i]["t"]} if var == "dur+onset" else {}))
                new = [repl.get((round(n["t"], 4), n["pitch"]), n) for n in notes]
                ok, _, _ = acc_on(ctx, it, new)
                accs += [ok[i] for i in ks.keys() & rs.keys() if i in ok]
            out[f"acc_kong_with_r7_{var}"] = mean_ok(accs)
            out[f"n_{var}"] = len(accs)
        res["common"][op] = out
        log(f"common {op}: {out}")
    # 6. playing model on ground-truth notes
    res["ground_truth"] = gt_eval(ctx, A)
    log(f"gt: {res['ground_truth']}")
    (CACHE / a.name / "diag2.json").write_text(json.dumps(res, indent=1))
    log("diag2 done")


def gt_eval(ctx, A):
    """Label notes (label onset, pitch in audio tuning, duration when known) through the playing model; string+fret
    accuracy split by the number of standard-neck positions of the pitch (1 vs >1)."""
    from tutortab import tab_eval as te
    TL, LS = ctx.TL, ctx.LS
    gs = [it for it in ctx.items if it["kind"] == "guitarset"]
    out = {}
    for name, items, durmode in (("lessons_A_dur_none", A, "none"), ("lessons_A_dur_ioi", A, "ioi"),
                                 ("guitarset04_true_dur", gs, "true")):
        one, many = [], []
        for it in items:
            ref = TL.ref_tab(it, standard_pitch=True)
            rn = [n for n in ref["notes"] if n.get("string") is not None and n.get("fret") is not None]
            if it["kind"] == "screen":
                rn = [n for n in rn if SW.S.in_spans(n["t"], it["spans"])]
            sh = shift_of(it)
            ts = [n["t"] for n in rn]
            inp = []
            for k, n in enumerate(rn):
                if durmode == "true":
                    d = n.get("dur")
                elif durmode == "ioi":
                    nxt = [t for t in ts[k + 1:] if t > n["t"] + 1e-6][:1]
                    d = min(2.0, nxt[0] - n["t"]) if nxt else 0.5
                else:
                    d = None
                inp.append({"t": n["t"], "pitch": n["pitch"] + sh, "dur": d})
            pred = ctx.pool.tab(LS.stem_item(it, "mix"), inp)
            for i, j in SW.S.match_notes(rn, pred, 0.001):
                ok = pred[j]["string"] == rn[i]["string"] and pred[j]["fret"] == rn[i]["fret"]
                (one if len(te.positions_for(rn[i]["pitch"], "standard", 0, 22)) == 1 else many).append(ok)
        out[name] = {"acc_all": mean_ok(one + many), "n": len(one) + len(many), "acc_one_position": mean_ok(one),
                     "n_one": len(one), "acc_several_positions": mean_ok(many), "n_several": len(many)}
    return out


def cmd_dur_clamp(a):
    """Kong e2e with durations clamped to r7's median duration (grade-A lesson notes): 'cap' = min(dur, median),
    'const' = every note gets the median. All 84 dev items scored; rows as 'abl:' detectors."""
    ctx = Ctx(Path(a.source_root))
    A = grade_a_lessons(ctx)
    d = []
    for it in A:
        d += [n.get("dur") or 0.0 for n in r7_notes(ctx, it) if SW.S.in_spans(n["t"], it["spans"])]
    med = float(np.median(d))
    fj = CACHE / a.name / "sweep.files.jsonl"
    done = read_rows(fj)
    with open(fj, "a") as fh:
        for op in a.ops.split(","):
            for var in ("cap", "const"):
                det = f"abl:kong@{op}|dur_{var}={med:.3f}"
                for it in ctx.items:
                    if it["id"] in done.get(det, {}):
                        continue
                    ns = kong_notes(ctx, a.name, it, op)
                    ns = [dict(n, dur=(min(n["dur"], med) if var == "cap" else med)) for n in ns]
                    r = ctx.score_file(it, ns, det)
                    done.setdefault(det, {})[it["id"]] = r
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                log(f"{det}: {ctx.summarize(list(done[det].values()))[det]}")


def cmd_diag(a):
    ctx = Ctx(Path(a.source_root))
    o, f, m = (float(x) for x in a.op.split("/")[:3])
    probs_dir = CACHE / a.name / "probs"
    TL = ctx.TL
    A = [it for it in ctx.items if it["kind"] == "screen" and ctx.letters.get(it["id"]) == "A"
         and it["id"] not in SW.S.EXCL and ctx.channel(it) not in SW.S.DROP_CHANNELS]
    res = {"op": a.op, "videos": [it["id"] for it in A], "per_det": {}}
    acc_rows = {}
    for det in ("kong", "r7"):
        stats = []
        acc_rows[det] = {}
        for it in A:
            if det == "kong":
                notes = SW.decode_item(SW.load_probs(probs_dir / f"{it['id']}.npz"), o, f, FPS, MIDI_LO,
                                       ctx.windows(it), min_len_s=m)
            else:
                notes = r7_notes(ctx, it)
            notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
            ref = [{"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur")} for n in TL.ref_tab(it)["notes"]
                   if SW.S.in_spans(n["t"], it["spans"])]
            pin = [n for n in notes if SW.S.in_spans(n["t"], it["spans"])]
            secs = sum(b - a_ for a_, b in it["spans"])
            st = SW.note_stats(ref, pin, secs)
            st["file"], st["group"] = it["id"], ("gz2h" if ctx.channel(it) == SW.S.GZ_CHANNEL else "printed")
            stats.append(st)
            acc, rn, _ = matched_position_acc(ctx, it, notes)
            acc_rows[det][it["id"]] = acc
        res["per_det"][det] = pool_stats(stats)
    # string/fret accuracy on matched notes: all matched, and on the notes both detectors matched
    for det in ("kong", "r7"):
        allm = [x["ok"] for v in acc_rows[det].values() for x in v]
        res["per_det"][det]["pos_acc_matched"] = round(float(np.mean(allm)), 4) if allm else None
        res["per_det"][det]["n_matched_for_pos"] = len(allm)
    both = []
    for vid in acc_rows["kong"]:
        k = {x["ref_i"]: x["ok"] for x in acc_rows["kong"][vid]}
        r = {x["ref_i"]: x["ok"] for x in acc_rows["r7"][vid]}
        both += [(k[i], r[i]) for i in k.keys() & r.keys()]
    res["common_matched"] = {"n": len(both), "kong_acc": round(float(np.mean([x[0] for x in both])), 4),
                             "r7_acc": round(float(np.mean([x[1] for x in both])), 4)}
    only_k = sum(len({x["ref_i"] for x in acc_rows["kong"][v]} - {x["ref_i"] for x in acc_rows["r7"][v]})
                 for v in acc_rows["kong"])
    only_r = sum(len({x["ref_i"] for x in acc_rows["r7"][v]} - {x["ref_i"] for x in acc_rows["kong"][v]})
                 for v in acc_rows["kong"])
    acc_only = lambda d, other: [x["ok"] for v in acc_rows[d] for x in acc_rows[d][v]  # noqa: E731
                                 if x["ref_i"] not in {y["ref_i"] for y in acc_rows[other][v]}]
    res["only_matched"] = {"kong_n": only_k, "r7_n": only_r,
                           "kong_acc": round(float(np.mean(acc_only("kong", "r7"))), 4) if only_k else None,
                           "r7_acc": round(float(np.mean(acc_only("r7", "kong"))), 4) if only_r else None}
    out = CACHE / a.name / f"diag_{a.op.replace('/', '_')}.json"
    out.write_text(json.dumps(res, indent=1))
    log(json.dumps({k: v for k, v in res.items() if k != "videos"}, indent=1))


def pool_stats(stats):
    e = np.concatenate([np.array(s["onset_err"]) for s in stats]) * 1000
    d = np.concatenate([np.array(s["dur"]) for s in stats])
    ex = {}
    for s in stats:
        for k, v in s["extras"].items():
            ex[k] = ex.get(k, 0) + v
    n_ex = ex.get("n_extra", 0)
    harm = sum(ex.get(k, 0) for k in ("octave", "fifth", "fifth+oct", "third+2oct", "fifth+2oct"))
    by = {}
    for g in ("printed", "gz2h"):
        ss = [s for s in stats if s["group"] == g]
        eg = np.concatenate([np.array(s["onset_err"]) for s in ss]) * 1000 if ss else np.zeros(0)
        by[g] = {"median_onset_err_ms": round(float(np.median(eg)), 1) if len(eg) else None,
                 "notes_per_s": round(sum(s["n_pred"] for s in ss) / max(1e-9, sum(s["seconds"] for s in ss)), 3)}
    return {"n_pred": int(sum(s["n_pred"] for s in stats)), "n_ref": int(sum(s["n_ref"] for s in stats)),
            "notes_per_s": round(sum(s["n_pred"] for s in stats) / sum(s["seconds"] for s in stats), 3),
            "ref_notes_per_s": round(sum(s["n_ref"] for s in stats) / sum(s["seconds"] for s in stats), 3),
            "onset_err_ms": {"median": round(float(np.median(e)), 1), "mean": round(float(np.mean(e)), 1),
                             "iqr": [round(float(np.percentile(e, 25)), 1), round(float(np.percentile(e, 75)), 1)],
                             "n": int(len(e))},
            "dur_s": {"median": round(float(np.median(d)), 3), "p10": round(float(np.percentile(d, 10)), 3),
                      "p90": round(float(np.percentile(d, 90)), 3), "share_lt_50ms": round(float(np.mean(d < .05)), 3)},
            "polyphony_mean": round(float(np.mean([s["poly"] for s in stats])), 2),
            "polyphony_ref_mean": round(float(np.mean([s["poly_ref"] for s in stats])), 2),
            "extras": ex, "extra_share_harmonic": round(harm / max(1, n_ex), 3),
            "extra_share_octave": round(ex.get("octave", 0) / max(1, n_ex), 3), "by_group": by}


def laptop_rows(ctx, name) -> dict:
    f = Path(ctx.EV.__file__).resolve().parents[1] / "outputs/cache/listening/eval_v2" / f"{name}.files.jsonl"
    out = {}
    for l in f.read_text().splitlines():
        r = json.loads(l)
        if r["stem"] == "mix" and r["ref"] == "raw":
            out[r["file"]] = r
    return out


def pick(summ: dict, tol: float = 0.005) -> tuple[str, str]:
    """Best standing point, and the recall-preferring point: the highest e2e recall (lesson_mean_A) among the points
    within tol of the best standing score."""
    best = max(summ, key=lambda k: summ[k]["standing"])
    near = [k for k in summ if summ[k]["standing"] >= summ[best]["standing"] - tol]
    return best, max(near, key=lambda k: (summ[k]["standing_recall"], summ[k]["standing"]))


def gap_accounting(summ, r7, d2, op="0.2/0.2/0") -> dict:
    """Share of the Kong (Colab point) vs r7 gap in e2e/det ratio closed by each intervention (measured runs only).
    Standing-ratio items: standing / det_mean_A after the intervention; accuracy items: playing-model string+fret
    accuracy on matched notes (equal to the pooled e2e/det ratio to 3 decimals)."""
    rk = summ[op]["standing"] / summ[op]["det_mean_A"]
    rr = r7["standing"] / r7["det_mean_A"]
    out = {"ratio_kong": round(rk, 4), "ratio_r7": round(rr, 4), "items": {}}

    def add(name, key):
        if key in summ:
            r = summ[key]["standing"] / summ[key]["det_mean_A"]
            out["items"][name] = {"ratio": round(r, 4), "share_of_gap_closed": round((r - rk) / (rr - rk), 3)}
    add("3_onset_shift_minus_median", f"{op}/-2.4ms")
    for k in summ:
        if k.startswith(f"abl:kong@{op}|dur"):
            add("4_" + k.split("|")[1], k)
    add("frame_thr_0.97", "0.2/0.97/0")
    pk, pr = d2["per_det"][f"kong@{op}"], d2["per_det"]["r7"]
    ak, ar = pk["pos_acc_full_sequence"], pr["pos_acc_full_sequence"]
    out["accuracy_kong"], out["accuracy_r7"] = ak, ar
    ok, orr = pk["pos_acc_oracle_tp_only"], pr["pos_acc_oracle_tp_only"]
    out["items"]["2_oracle_tp_filter"] = {"kong_acc": ok, "r7_acc": orr,
                                          "share_of_gap_closed": round(((ar - ak) - (orr - ok)) / (ar - ak), 3)}
    c = d2["common"][op]
    for v in ("dur", "dur+onset"):
        out["items"][f"5_common_notes_r7_{v}"] = {
            "acc": c[f"acc_kong_with_r7_{v}"],
            "share_of_gap_closed": round((c[f"acc_kong_with_r7_{v}"] - c["acc_kong_own"])
                                         / (c["acc_r7_own"] - c["acc_kong_own"]), 3)}
    return out


def cmd_report(a):
    ctx = Ctx(Path(a.source_root))
    rows = read_rows(CACHE / a.name / "sweep.files.jsonl")
    ids = {it["id"] for it in ctx.items}
    rows = {d: v for d, v in rows.items() if set(v) >= ids}
    summ = {}
    for d, v in rows.items():
        summ.update(ctx.summarize(list(v.values())))
    plain = {k: v for k, v in summ.items() if "ms" not in k and not k.startswith("abl:")}
    best, rec = pick(plain)
    base = {"r7_export": R7_FILES, "best_laptop": "dev_lab3_r6_cleanAB_syn30v3-s0@f1"}
    brows = {k: laptop_rows(ctx, n) for k, n in base.items()}
    bsum = {k: ctx.summarize([dict(r, det=k) for r in v.values()])[k] for k, v in brows.items()}
    boot = {}
    for nm, key in (("best", best), ("recall_pref", rec), ("colab_0.2/0.2/0", "0.2/0.2/0")):
        if key not in rows:
            continue
        for bn in ("r7_export", "best_laptop"):
            ka = ctx.grade_rows(list(rows[key].values()))
            kb = ctx.grade_rows(list(brows[bn].values()))
            boot[f"{nm}_vs_{bn}"] = dict(SW.paired_bootstrap(ka, kb, n=a.boot), kong_point=key)
            boot[f"{nm}_vs_{bn}_det"] = dict(SW.paired_bootstrap(ka, kb, n=a.boot, key_r="recall_50ms",
                                                                 key_p="precision_50ms"), kong_point=key)
    out = {"name": a.name, "points": summ, "best": best, "recall_preferring": rec, "baselines": bsum,
           "bootstrap": boot, "n_dev_items": len(ids), "protocol": "scripts/cloud_import.py (lesson_mean_A e2e +-50 ms, "
           "time_fix_r9 grades, playing model export via listen_e2e.Pool, fixed offset)"}
    if a.diag:
        for f in a.diag.split(","):
            p = CACHE / a.name / f"diag_{f.replace('/', '_')}.json"
            if p.exists():
                out.setdefault("diag", {})[f] = json.loads(p.read_text())
    d2 = CACHE / a.name / "diag2.json"
    if d2.exists():
        out["diag2"] = json.loads(d2.read_text())
        out["gap_accounting"] = gap_accounting(summ, bsum["r7_export"], out["diag2"])
    dst = HERE / "results" / "kong-e2e-sweep.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    log(f"best {best} {summ[best]}\nrecall-pref {rec} {summ[rec]}\n{json.dumps(boot, indent=1)}\n-> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer", "sweep", "diag", "report", "ablate", "diag2", "durclamp"))
    ap.add_argument("--ops", default="0.2/0.2/0,0.2/0.97/0")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--diag", default="")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--pack", default=str(PACK), help="pack whose dev audio is the model input (sep_v1: separated)")
    ap.add_argument("--name", default="kong_mix_v1_s0")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--source-root", default=str(GH / "gta-mix"))
    ap.add_argument("--onsets", default="0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--frames", default="0.2")
    ap.add_argument("--minlens", default="0")
    ap.add_argument("--shifts-ms", default="")
    ap.add_argument("--op", default="0.2/0.2/0")
    a = ap.parse_args()
    {"infer": cmd_infer, "sweep": cmd_sweep, "diag": cmd_diag, "report": cmd_report, "ablate": cmd_ablate, "diag2": cmd_diag2,
     "durclamp": cmd_dur_clamp}[a.cmd](a)


if __name__ == "__main__":
    main()
