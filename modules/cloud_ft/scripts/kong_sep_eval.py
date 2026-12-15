"""Second Colab run (Kong fine-tuned on Demucs-separated guitar + other, pack sep_v1): end-to-end scoring, a fair r7
frame-threshold sweep, a string-CNN-on-separated-audio row, and band-mix robustness. Inference only, dev only.

    P="nice -n 10 .venv/bin/python"
    $P scripts/kong_e2e_sweep.py infer --name kong_sep_v1_s0 --results <sep results> --pack outputs/cloud_pack/sep_v1
    $P scripts/kong_e2e_sweep.py sweep --name kong_sep_v1_s0 --onsets ... --frames ...
    $P scripts/kong_sep_eval.py r7frame                 # r7 (r6_cleanAB_big25-s0) at onset .93, frame grid
    $P scripts/kong_sep_eval.py cnnsep                  # e2e with the string CNN reading the separated audio
    $P scripts/kong_sep_eval.py bandmix                 # GuitarSet-04 band-mix v3 detection, raw vs separated input
    $P scripts/kong_sep_eval.py report                  # results/kong-sep-v1-e2e.{json} (md written by hand)

r7frame decodes r7's cached dev posteriors (gta-mix outputs/cache/listening/probs_lab3/<run>/mix_all, read only)
with listen_model.decode exactly as listen_stems.model_notes does, varying only the frame threshold.
cnnsep: separated dev audio (gta-sep outputs/cache/sep/go/<key>.npy, read only) is written once as 16 kHz PCM16 wav
under outputs/cache/kong_sweep/sepwav/ and given to the string CNN via the item's audio_src (its own CNN cache tag).
bandmix: the v3 band-mix bank of gta-mix (data/bandmix/bandmix_dev_v3{,sep}.json, mixes cached under
outputs/cache/bandmix/, read only), levels unmixed / rand@+6 / +0 / -6 / -12, input raw mix or htdemucs_6s guitar +
other ('go'); scored as bandmix.py septable (TL.detect_scores per take, pooled F1, bootstrap over takes).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import kong_e2e_sweep as K  # noqa: E402

SW = K.SW
R7_RUN = "r6_cleanAB_big25-s0"
SEP_DIR = K.GH / "gta-sep/outputs/cache/sep/go"
RES = {"kong_mix_v1_s0": HERE / "outputs/cloud_results/mix_v1_kong_s0/results",
       "kong_sep_v1_s0": HERE / "outputs/cloud_results/sep_v1_kong_s0/results",
       "kong_sep_v2_bandmix_s0": HERE / "outputs/cloud_results/sep_v2_bandmix_kong_s0/results",
       # same weights file as kong_sep_v2_bandmix_s0 (best step 33k); separate cache name because that row's cached
       # band-mix posteriors predate the 33k download
       "kong_sep_v2_s0_33k": HERE / "outputs/cloud_results/sep_v2_bandmix_kong_s0/results",
       "kong_sep_v2_mun_s0": HERE / "outputs/cloud_results/sep_v2_bandmix_mun_kong_s0/results"}
DEFAULT_BM_JOBS = ("kong_mix_v1_s0|raw,kong_mix_v1_s0|go,kong_sep_v1_s0|go,kong_sep_v2_bandmix_s0|raw,"
                   "kong_sep_v2_bandmix_s0|go")
CONDS = ("unmixed", "rand@+6", "rand@+0", "rand@-6", "rand@-12")
BM_ONSETS = (0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- r7 frame sweep
def cmd_r7frame(a):
    ctx = K.Ctx(Path(a.source_root))
    from tutortab.listen_model import decode
    fj = K.CACHE / "r7_frame" / "sweep.files.jsonl"
    fj.parent.mkdir(parents=True, exist_ok=True)
    done = K.read_rows(fj)
    dev = "cpu"
    probs = {it["id"]: ctx.LS._probs_any(R7_RUN, it, "mix", dev) for it in ctx.items}
    with open(fj, "a") as fh:
        for o in [float(x) for x in a.onsets.split(",")]:
            for f in [float(x) for x in a.frames.split(",")]:
                det = f"r7:{o:g}/{f:g}"
                for it in ctx.items:
                    if it["id"] in done.get(det, {}):
                        continue
                    on, fr, ws = probs[it["id"]]
                    notes = ctx.TL.notes_in_windows(decode(on, fr, o, f), ws)
                    notes = [dict(n, t=round(n["t"], 4)) for n in notes]
                    r = ctx.score_file(it, notes, det)
                    done.setdefault(det, {})[it["id"]] = r
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                log(det, ctx.summarize(list(done[det].values()))[det])


# --------------------------------------------------------------------------- string CNN on separated audio
def sep_wav(it) -> Path:
    import soundfile as sf
    key = ("gs_" if it["kind"] == "guitarset" else "yt_") + it["id"]
    out = K.CACHE / "sepwav" / f"{key}.wav"
    if not out.exists():
        x = np.load(SEP_DIR / f"{key}.npy").astype(np.float32)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.wav")
        sf.write(tmp, np.clip(x, -1, 1), 16000, subtype="PCM_16")
        tmp.replace(out)
    return out


def cmd_cnnsep(a):
    ctx = K.Ctx(Path(a.source_root))
    E = ctx.E
    pool = E.Pool(cnn_tag="sepgo")
    for it in ctx.items:
        sep_wav(it)
    log("separated wavs ready")
    for spec in a.specs.split(","):
        name, op = spec.split("@")
        fj = K.CACHE / name / "sweep.files.jsonl"
        done = K.read_rows(fj)
        det = f"cnnsep:{op}"
        with open(fj, "a") as fh:
            for it in ctx.items:
                if it["id"] in done.get(det, {}):
                    continue
                notes = K.kong_notes(ctx, name, it, op)
                if it["kind"] == "screen":
                    notes = ctx.TL.notes_in_windows(notes, ctx.TL.merged_windows(it["spans"], 3.0))
                d = ctx.TL.detect_scores([it], {it["id"]: notes}, ref_fn=ctx.TL.ref_tab)[0]
                e = E.e2e_file(pool, dict(it, audio_src=str(sep_wav(it))), notes, ctx.TL.ref_tab, tol100=True)
                r = {"det": det, "stem": "mix", "ref": "raw", "file": it["id"], "channel": ctx.channel(it),
                     "recall_50ms": d["recall_50ms"], "precision_50ms": d["precision_50ms"],
                     "recall_100ms": d["recall_100ms"], "precision_100ms": d["precision_100ms"],
                     "e2e_recall": e["e2e_recall"], "e2e_precision": e["e2e_precision"],
                     "e2e_recall_100": e["e2e_recall_100"], "e2e_precision_100": e["e2e_precision_100"]}
                done.setdefault(det, {})[it["id"]] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
        log(name, det, ctx.summarize(list(done[det].values()))[det])


# --------------------------------------------------------------------------- band mix
def load_kong(results: Path, dev: str):
    import torch
    from cloud_ft import kong as KM
    from cloud_ft import train as T
    cfg = json.loads((results / "config.json").read_text())
    hp = dict(T.DEFAULTS, **cfg["hp"])
    ck = torch.load(results / "best_weights.pt", map_location="cpu", weights_only=False)
    m = KM.KongNoteModel()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return m.to(dev).eval(), hp, KM.key_range(hp["midi_lo"], hp["midi_hi"]), torch, KM


def cmd_bandmix(a):
    ctx = K.Ctx(Path(a.source_root))
    import bandmix as BMX
    import report_listen as RL
    jobs = [tuple(j.split("|")) for j in a.bm_jobs.split(",") if j]
    mixes = {}
    for inp in ("raw", "go"):
        BMX.use_set("v3" if inp == "raw" else "v3sep")
        man = json.loads(BMX.MANIFEST.read_text())
        takes = {t["take"]: t for t in man["takes"]}
        sel = []
        for m in man["mixes"]:
            c0, _, tag = m["cond"].partition("|")
            if m["kind"] == "guitarset" and c0 in CONDS and (tag or "raw") == inp:
                sel.append((m["mix"], m["take"], c0, BMX.MIXDIR))
        mixes[inp] = (sel, takes)
        log(inp, len(sel), "mixes")
    refs = {}
    per = {}
    for name, inp in jobs:
        model, hp, ks, torch, KM = load_kong(RES[name], a.device)
        pdir = K.CACHE / "bandmix" / name / inp
        pdir.mkdir(parents=True, exist_ok=True)
        sel, takes = mixes[inp]
        t0 = time.time()
        for i, (mid, take, cond, mixdir) in enumerate(sel):
            f = pdir / f"{mid}.npz"
            if f.exists():
                z = np.load(f)
                on, fr = z["on"].astype(np.float32), z["fr"].astype(np.float32)
            else:
                y = np.load(mixdir / f"{mid}.npy").astype(np.float32)
                on, fr, _ = K.infer3(model, y, a.device, ks, hp, torch, KM)
                np.savez_compressed(f, on=on.astype(np.float16), fr=fr.astype(np.float16))
            if take not in refs:
                refs[take] = BMX.ref_item(takes[take])
            it = refs[take]
            for o in BM_ONSETS:
                notes = SW.S.decode(on, fr, o, 0.97, K.FPS, K.MIDI_LO)
                s = ctx.TL.detect_scores([it], {it["id"]: notes})[0]
                per.setdefault((name, inp, cond, o), []).append(dict(s, take=take))
            if (i + 1) % 50 == 0:
                log(f"{name} {inp} {i + 1}/{len(sel)} ({time.time() - t0:.0f} s)")
        del model
    out = {"metric": "GuitarSet-04 takes, band-mix v3 bank; onset+pitch +-50 ms, offset 0; pooled F1 with 95% bootstrap "
                     "over takes (report_listen.f1_boot); frame threshold .97 (detection does not depend on it)",
           "inputs": {"raw": "mix as is", "go": "htdemucs_6s guitar + other"}, "rows": {}}
    for name, inp in jobs:
        rows = {}
        for o in BM_ONSETS:
            lv = {c: RL.f1_boot(per[(name, inp, c, o)], "50ms") for c in CONDS}
            rows[f"{o:g}"] = {"levels": lv, "summary": round(float(np.mean([lv[c]["f1"] for c in CONDS[2:]])), 4)}
        best = max(rows, key=lambda k: rows[k]["summary"])
        out["rows"][f"{name}|{inp}"] = {"by_onset": rows, "best_summary_onset": best}
        log(name, inp, "@.2", {c: rows["0.2"]["levels"][c]["f1"] for c in CONDS}, "best", best, rows[best]["summary"])
    # paired diffs (same takes) at onset .2: sep_v1|go - mix_v1|raw, sep_v1|go - mix_v1|go
    pd = {}
    pairs = ((("kong_sep_v1_s0", "go"), ("kong_mix_v1_s0", "raw")),
             (("kong_sep_v1_s0", "go"), ("kong_mix_v1_s0", "go")),
             (("kong_mix_v1_s0", "go"), ("kong_mix_v1_s0", "raw")))
    if a.bm_pairs:
        pairs = tuple(tuple(tuple(x.split("|")) for x in p.split("-")) for p in a.bm_pairs.split(","))
    for (an, ai), (bn, bi) in pairs:
        for c in CONDS:
            pd[f"{an}|{ai} - {bn}|{bi} @{c}"] = BMX.paired_diff(per[(an, ai, c, 0.2)], per[(bn, bi, c, 0.2)])
    out["paired_diff_onset_0.2"] = pd
    (K.CACHE / "bandmix" / ("bandmix_kong.json" if a.bm_out == "bandmix-kong-sepv2" else f"{a.bm_out}.json")).write_text(json.dumps(out, indent=1))
    (HERE / "results" / f"{a.bm_out}.json").write_text(json.dumps(out, indent=1))
    log("bandmix done")


# --------------------------------------------------------------------------- report
def cmd_report(a):
    ctx = K.Ctx(Path(a.source_root))
    ids = {it["id"] for it in ctx.items}

    def summ_of(name):
        rows = {d: v for d, v in K.read_rows(K.CACHE / name / "sweep.files.jsonl").items() if set(v) >= ids}
        s = {}
        for d, v in rows.items():
            s.update(ctx.summarize(list(v.values())))
        return s, rows
    out = {"protocol": "as results/kong-e2e-sweep.json (cloud_import.py scoring; standing = e2e lesson_mean_A, 12 grade-A "
                       "dev lessons); string CNN reads the mix unless the detector key starts with 'cnnsep:'"}
    S, R = {}, {}
    models = ("kong_mix_v1_s1", "kong_sep_v1_s0", "kong_mix_v1_s0")
    colab = {"kong_mix_v1_s0": "0.2/0.2/0", "kong_mix_v1_s1": "0.15/0.2/0", "kong_sep_v1_s0": "0.15/0.2/0"}
    for name in models + ("r7_frame",):
        S[name], R[name] = summ_of(name)
    plain = lambda s: {k: v for k, v in s.items() if "/" in k and "ms" not in k and not k.startswith(("abl:", "cnnsep:"))}  # noqa: E731
    best = {}
    for name in models:
        pts = plain(S[name])
        best[name], rec = K.pick(pts)
        out[name] = {"n_points": len(pts), "best": best[name], "recall_preferring": rec, "colab_point": colab[name],
                     "at": {lab: dict(S[name][k], point=k) for lab, k in (("colab", colab[name]), ("s0_point", "0.2/0.97/0"),
                                                                      ("own_best", best[name])) if k in S[name]},
                     "cnnsep_0.2/0.97/0": S[name].get("cnnsep:0.2/0.97/0"), "points": S[name]}
    r7p = {k: v for k, v in S["r7_frame"].items() if k.startswith("r7:")}
    r7best = max(r7p, key=lambda k: r7p[k]["standing"])
    out["r7_frame"] = {"points": r7p, "best": r7best}
    grade = ctx.grade_rows
    boot = {}
    s0, s1, sp = "kong_mix_v1_s0", "kong_mix_v1_s1", "kong_sep_v1_s0"
    pairs = {"s1@.2/.97 - r7": ((s1, "0.2/0.97/0"), ("r7_frame", "r7:0.93/0.2")),
             "s1@own best - r7": ((s1, best[s1]), ("r7_frame", "r7:0.93/0.2")),
             "s1@.2/.97 - s0@.2/.97": ((s1, "0.2/0.97/0"), (s0, "0.2/0.97/0")),
             "s1@own best - s0@own best": ((s1, best[s1]), (s0, best[s0])),
             "sep@.2/.97 - s0@.2/.97": ((sp, "0.2/0.97/0"), (s0, "0.2/0.97/0")),
             "sep@own best - s0@own best": ((sp, best[sp]), (s0, best[s0])),
             "sep@colab - s0@colab": ((sp, colab[sp]), (s0, colab[s0])),
             "sep@own best - r7": ((sp, best[sp]), ("r7_frame", "r7:0.93/0.2"))}
    for lab, ((an, ak), (bn, bk)) in pairs.items():
        if ak not in R[an] or bk not in R[bn]:
            continue
        ra, rb = grade(list(R[an][ak].values())), grade(list(R[bn][bk].values()))
        boot[lab] = {"a": f"{an}:{ak}", "b": f"{bn}:{bk}",
                     "e2e_10k": SW.paired_bootstrap(ra, rb, n=a.boot),
                     "det_2k": SW.paired_bootstrap(ra, rb, n=2000, key_r="recall_50ms", key_p="precision_50ms")}
        log(lab, boot[lab]["e2e_10k"]["a"], boot[lab]["e2e_10k"]["b"], boot[lab]["e2e_10k"]["diff_ci"],
            boot[lab]["e2e_10k"]["p_diff_le_0"], boot[lab]["det_2k"]["diff_ci"])
    out["bootstrap"] = boot
    bmf = K.CACHE / "bandmix" / "bandmix_kong.json"
    if bmf.exists():
        out["bandmix"] = json.loads(bmf.read_text())
    out["parity"] = {}
    for name in models:
        par = K.CACHE / name / "parity.json"
        if par.exists():
            out["parity"][name] = json.loads(par.read_text())
    out["cloud_import"] = {}
    for n in ("kong_sep_v1_s0", "kong_mix_v1_s1"):
        imp = HERE / f"outputs/cloud_import/{n}.report.json"
        if imp.exists():
            out["cloud_import"][n] = json.loads(imp.read_text())["cloud"]
    dst = HERE / "results" / "kong-seeds-e2e.json"
    dst.write_text(json.dumps(out, indent=1))
    log("->", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("r7frame", "cnnsep", "bandmix", "report"))
    ap.add_argument("--source-root", default=str(K.GH / "gta-mix"))
    ap.add_argument("--onsets", default="0.93")
    ap.add_argument("--frames", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.97,0.99")
    ap.add_argument("--specs", default="kong_sep_v1_s0@0.2/0.97/0,kong_mix_v1_s0@0.2/0.97/0")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bm-jobs", default=DEFAULT_BM_JOBS, help="bandmix: name|input,... (input raw or go)")
    ap.add_argument("--bm-pairs", default="", help="bandmix paired diffs at onset .2: a|in-b|in,...")
    ap.add_argument("--bm-out", default="bandmix-kong-sepv2", help="bandmix: results/<name>.json")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    {"r7frame": cmd_r7frame, "cnnsep": cmd_cnnsep, "bandmix": cmd_bandmix, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
