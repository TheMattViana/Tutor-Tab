"""Chord accuracy of every method on identical audio -> results/chord-model.json.

    PYTHONPATH=src .venv/bin/python scripts/eval_chords.py --run c1 [--split dev|test] [--tune]

Methods (all decode the same audio files):
  chordnet        the trained model, beat-synchronous decoding on Beat This! beats/downbeats (what the pipeline runs)
  chordnet_frame  the trained model, frame-level Viterbi (no beats)
  template_hmm    chroma templates (maj, min, 7, maj7, min7) + frame HMM, on the same CQT
  triad_rule_v1   the old pipeline rule over listening-model notes per Beat This! bar
  madmom          madmom CNN features + CRF (major/minor), pretrained, from .venv-madmom (if its outputs exist)
Sets: GuitarSet player 05 (04 for dev) comp / solo; GZ2H lessons of the split, play-through and talk-through
(lesson) segments separately; Layla vs the lesson-key chart (test only); lesson-vs-original pairs (sequence
agreement after alignment, test only). --tune picks decoding settings on dev and writes them to the run folder.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_eval as ce  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

LAB = cd.CACHE / "labels"
BEATS = ROOT / "outputs/cache/beats_eval"
MADMOM = cd.CACHE / "madmom"
LAYLA_ID = "Q_L-0Ryhmic"
LAYLA_CHART = ROOT / "app/charts/layla-unplugged-eric-clapton.json"
PAIRS = [("x11NA63gLDM", "K75O42SlMR4"), (LAYLA_ID, "WHujjJEnZpI"), ("pRbEJ32Bnts", "tYs47MClSQQ")]


def col_time(beats, c):
    c = float(c)
    if c <= 1:
        return c * beats[0]
    i = int(c)
    if i >= len(beats):
        bl = (beats[-1] - beats[0]) / (len(beats) - 1)
        return beats[-1] + (c - len(beats)) * bl
    return beats[i - 1] + (c - i) * (beats[i] - beats[i - 1])


def layla_ref():
    ref = json.loads(LAYLA_CHART.read_text())
    rb = ref["beat_times"]
    out = []
    for s in ref["segments"]:
        p = cv.parse_name(s["chord"])
        if p is None:
            continue
        out.append((col_time(rb, s["start_beat"]), col_time(rb, s["end_beat"]), p))
    downs = [col_time(rb, c) for c in ref["bars"]]
    return out, rb, downs


def items_for(split: str):
    sides = cd.splits()
    items = []
    for p in sorted(LAB.glob("*.json")):
        lab = json.loads(p.read_text())
        if lab["kind"] == "gs":
            if lab["split"] != split:
                continue
            items.append({"key": p.stem, "set": "gs_" + lab["mode"], "audio": str(cd.gs_audio(lab["file"])),
                          "ref": [(s["t"], s["t_end"], tuple(s["chord"])) for s in lab["spans"]], "beats": BEATS / f"{p.stem}.npz"})
        else:
            if sides.get(lab["id"]) != split or not lab["spans"]:
                continue
            for mode, name in (("playthrough", "gz2h_playthrough"), ("lesson", "gz2h_talkthrough"), ("lead_lesson", "gz2h_talkthrough"),
                               ("unknown", "gz2h_unknown_mode")):
                ref = [(s["t"], s["t_end"], tuple(s["chord"])) for s in lab["spans"] if s["mode"] == mode]
                if ref:
                    items.append({"key": p.stem, "set": name, "audio": str(cd.audio_for(lab["id"])), "ref": ref,
                                  "beats": BEATS / f"{p.stem}.npz"})
    items += fullband_items(split)
    if split == "test":
        ref, _, _ = layla_ref()
        items.append({"key": f"rec_{LAYLA_ID}", "set": "layla", "audio": str(cd.audio_for(LAYLA_ID)), "ref": ref,
                      "beats": BEATS / f"rec_{LAYLA_ID}.npz"})
    return items


FULLBAND_STYLES = {"riff", "lead", "blues_lead", "open_chord", "mixed"}


def fullband_items(split: str):
    """Weakly labelled recordings (labels are automatic, not checked by a person):
    tab_fullband  play-along tab channels over the full-band recording, tab-rule beat labels (scripts/tab_chord_labels.py),
                  held labels only (>= 1.5 beats, round 5); tab_fullband_all / tab_solo_all: every label (rounds 1-4)
    tab_solo      the same rule on solo-guitar tab channels (fingerstyle, classical)
    orig_weak     original recordings with lesson chords aligned to them (scripts/weak_labels.py); Layla excluded
                  (it is scored against its chart, and it was looked at during model selection)."""
    out = []
    for p in sorted((cd.CACHE / "tablabels").glob("tab_*.json")):
        j = json.loads(p.read_text())
        if j.get("split") != split or not j["spans"]:
            continue
        a = cd.audio_for(j["id"])
        if a is None:
            continue
        st = "tab_fullband" if j.get("style") in FULLBAND_STYLES else "tab_solo"
        held = cd.held_spans(j)          # round 5: held labels (>= 1.5 beats) only; *_all keeps the old number
        if held:
            out.append({"key": p.stem, "set": st, "audio": str(a), "ref": [(x, y, tuple(c)) for x, y, c in held],
                        "beats": BEATS / f"{p.stem}.npz"})
        out.append({"key": p.stem, "set": st + "_all", "audio": str(a), "ref": [(x, y, tuple(c)) for x, y, c in j["spans"]],
                    "beats": BEATS / f"{p.stem}.npz"})
    seen = set()
    for p in sorted((cd.CACHE / "weak").glob("orig_*.json")) + sorted((cd.CACHE / "weak_model").glob("orig_*.json")):
        j = json.loads(p.read_text())     # on-screen route first; the model route only for originals it alone labels
        if j.get("split") != split or not j.get("spans") or j["original"] == LAYLA_ID or not j.get("verified"):
            continue
        if j["original"] in seen or (j.get("route") == "model" and split == "test"):
            continue      # the orig_weak test set stays on-screen-route only (model route there: validation only)
        seen.add(j["original"])
        a = cd.audio_for(j["original"])
        if a is None:
            continue
        key = f"rec_{j['original']}"
        out.append({"key": key, "set": "orig_weak", "audio": str(a), "ref": [(x, y, tuple(c)) for x, y, c in j["spans"]],
                    "beats": BEATS / f"{key}.npz"})
    frozen = DEVSET
    if split == "dev" and frozen.exists() and not FREEZING:   # round 3: the dev list frozen before model selection
        fz = json.loads(frozen.read_text())
        keep = set(fz["orig_weak_dev"]) | set(fz["tab_fullband_dev"]) | set(fz.get("tab_solo_dev", []))
        out = [it for it in out if it["key"] in keep]
    return out


FREEZING = False
DEVSET = ROOT / "results/chord-round3-devset.json"     # --devset: another frozen list (e.g. the enlarged round-4 one)


def beats_of(path: Path):
    if not path.exists():
        return None
    z = np.load(path)
    return [float(x) for x in z["net_beats"]], [float(x) for x in z["net_downbeats"]]


def learned_transitions() -> dict:
    """From GuitarSet train JAMS (true beats, bar positions, chords): P(change | beat starts a bar), P(change | other
    beat); and the quality prior (seconds per quality over all train labels: lessons + GuitarSet)."""
    ch_bar = [0, 0]
    ch_beat = [0, 0]
    qsec = np.ones(cm.NQ)
    nsec = 1.0
    sides = cd.splits()
    for p in sorted(LAB.glob("*.json")):
        lab = json.loads(p.read_text())
        sp = lab["split"] if lab["kind"] == "gs" else sides.get(lab["id"])
        if sp != "train":
            continue
        for s in lab["spans"]:
            if s["chord"][0] is not None:
                qsec[cv.Q_INDEX[s["chord"][1]]] += s["t_end"] - s["t"]
        nsec += sum(b - a for a, b in lab.get("n_spans", []))
        if lab["kind"] == "gs" and lab.get("beats"):
            spans = lab["spans"]

            def at(t):
                for s in spans:
                    if s["t"] <= t + 0.02 < s["t_end"]:
                        return tuple(s["chord"])
                return None
            prev = None
            for t, pos, nb in lab["beats"]:
                c = at(t)
                if prev is not None and c is not None:
                    arr = ch_bar if pos == 1 else ch_beat
                    arr[0] += c != prev
                    arr[1] += 1
                prev = c
    qp = qsec / qsec.sum()
    return {"p_change_bar": round(ch_bar[0] / max(1, ch_bar[1]), 4), "p_change_beat": round(ch_beat[0] / max(1, ch_beat[1]), 4),
            "n_bar_beats": ch_bar[1], "n_other_beats": ch_beat[1], "quality_prior": [round(float(x), 5) for x in qp],
            "n_share": round(nsec / (nsec + qsec.sum()), 4)}


def state_prior(tr: dict) -> np.ndarray:
    qp = np.array(tr["quality_prior"])
    pr = np.empty(cm.NSTATE)
    pn = 0.05
    pr[0] = math.log(pn)
    pr[1:] = np.log((1 - pn) * np.tile(qp, 12) / 12)
    return pr


def post_cache(net, run, key, audio):
    p = cd.CACHE / "post" / run / f"{key}.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in ("root", "qual", "bass")}
    C = cd.features(key, Path(audio))
    post = cm.posteriors(net, C)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: v.astype(np.float32) for k, v in post.items()})
    return post


def meter_bars(post, beats, npz, dur, run):
    """Bar starts as the pipeline makes them: tutortab.meter over Beat This! beats + the chord model's change evidence."""
    from tutortab import arrange as ar
    from tutortab import meter
    mf = ROOT / "models/chords" / run / "meter.json"
    prm = json.loads(mf.read_text())["params"] if mf.exists() else None
    z = np.load(npz)
    S, _ = ar.beat_rows(post, beats, dur)
    st, ms = meter.decode(meter.downbeat_activation(beats, z["downbeat"]), meter.change_scores(ar.softmax_rows(S), len(beats)), prm)
    return [beats[i] for i in st]


def run_chordnet(post, it, dur, params, prior, beat_level=True, run="c1"):
    if beat_level:
        bt = beats_of(it["beats"])
        if bt is None:
            return None
        downs = meter_bars(post, bt[0], it["beats"], dur, run)
        extra = None
        if params.get("w_fuse", 0) > 0:      # fusion with the template HMM (posterior average per beat)
            extra = cm.template_loglik(cd.features(it["key"], Path(it["audio"])), beta=params.get("tmpl_beta", 20.0))
        segs, _ = cm.decode_beats(post, bt[0], downs, dur, p_change_bar=params["p_change_bar"], p_change_beat=params["p_change_beat"],
                                  prior=prior, bass_thr=params["bass_thr"], obs_scale=params["obs_scale"],
                                  extra=extra, w_extra=params.get("w_fuse", 0.0))
        return segs
    return cm.decode_frames(post, p_change=params["p_change_frame"], prior=prior, bass_thr=params["bass_thr"])


_LM = None


def triad(it, dur):
    global _LM
    bt = beats_of(it["beats"])
    if bt is None:
        return None
    if _LM is None:
        _LM = tx.ListeningModel(tx.load_config())
    audio = Path(it["audio"])
    notes = _LM.detect(audio, f"chordeval-{it['key']}")
    bars = tx.bars_from(bt[0], bt[1], dur)
    return [(c["t"], c["t_end"], cv.parse_name(c["name"]) or (None, None, None)) for c in tx.derive_chords(notes, bars)]


def madmom_segs(key):
    p = MADMOM / f"{key}.json"
    if not p.exists():
        return None
    return [(a, b, lab) for a, b, lab in json.loads(p.read_text())]


LAST_PER = {}      # method -> set -> file -> per-metric labelled / correct seconds of the last evaluate() (--per-file)


def evaluate(split, run, params, methods, tr):
    net = None
    if any(m.startswith("chordnet") for m in methods):
        net, _ = cm.load(ROOT / "models/chords" / run / "best.pt")
    prior = state_prior(tr)
    per = {}       # method -> set -> {file: score}
    est_cache = {}
    for it in items_for(split):
        C = cd.features(it["key"], Path(it["audio"]))
        dur = len(C) / cd.FPS
        for m in methods:
            ck = (m, it["key"])
            if ck not in est_cache:
                if m == "chordnet":
                    est = run_chordnet(post_cache(net, run, it["key"], it["audio"]), it, dur, params, prior, True, run)
                elif m == "chordnet_frame":
                    est = run_chordnet(post_cache(net, run, it["key"], it["audio"]), it, dur, params, prior, False)
                elif m == "template_hmm":
                    est = cm.template_decode(C, p_change=params.get("tmpl_p_change", 0.05), beta=params.get("tmpl_beta", 20.0))
                elif m == "triad_rule_v1":
                    est = triad(it, dur)
                elif m == "madmom":
                    est = madmom_segs(it["key"])
                est_cache[ck] = est
            est = est_cache[ck]
            if est is None:
                continue
            per.setdefault(m, {}).setdefault(it["set"], {})[it["key"]] = ce.score_file(it["ref"], est)
    LAST_PER.clear()
    LAST_PER.update(per)
    out = {}
    for m, sets in per.items():
        out[m] = {s: ce.aggregate(f) for s, f in sets.items()}
        allf = {}
        for s, f in sets.items():
            if s.startswith("gz2h"):
                for k, v in f.items():
                    allf[k + ":" + s] = v
        if allf:
            out[m]["gz2h_all"] = ce.aggregate(allf)
    return out, est_cache


def pairs(run, params, tr, methods):
    """Lesson-vs-original: the lesson's on-screen chord sequence (sounding) vs each method's sequence on the record."""
    net = None
    if any(m.startswith("chordnet") for m in methods):
        net, _ = cm.load(ROOT / "models/chords" / run / "best.pt")
    prior = state_prior(tr)
    res = {}
    for orig, lesson in PAIRS:
        lp = LAB / f"lesson_{lesson}.json"
        lab = json.loads(lp.read_text()) if lp.exists() else {"spans": []}
        pt = [s for s in lab["spans"] if s["mode"] == "playthrough"] or lab["spans"]
        ref_seq = ce.collapse([(s["t"], s["t_end"], tuple(s["chord"])) for s in pt])
        row = {"lesson": lesson, "lesson_split": cd.splits().get(lesson), "original_split": cd.splits().get(orig),
               "ref_chords": len(ref_seq), "ref_source": "playthrough spans" if any(s["mode"] == "playthrough" for s in lab["spans"]) else "all spans"}
        if not ref_seq:
            row["note"] = "lesson has no on-screen chord names; no reference sequence"
            res[orig] = row
            continue
        audio = cd.audio_for(orig)
        it = {"key": f"rec_{orig}", "audio": str(audio), "beats": BEATS / f"rec_{orig}.npz"}
        C = cd.features(it["key"], audio)
        dur = len(C) / cd.FPS
        for m in methods:
            if m == "chordnet":
                est = run_chordnet(post_cache(net, run, it["key"], it["audio"]), it, dur, params, prior, True, run)
            elif m == "chordnet_frame":
                est = run_chordnet(post_cache(net, run, it["key"], it["audio"]), it, dur, params, prior, False)
            elif m == "template_hmm":
                est = cm.template_decode(C, p_change=params.get("tmpl_p_change", 0.05), beta=params.get("tmpl_beta", 20.0))
            elif m == "triad_rule_v1":
                est = triad(it, dur)
            else:
                est = madmom_segs(it["key"])
            if est is None:
                continue
            seq = ce.collapse(est, min_s=1.0)
            row[m] = {k: ce.sequence_agreement(ref_seq, seq, k) for k in ("root", "majmin")}
        res[orig] = row
    return res


STEMS = cd.CACHE / "stems/htdemucs_6s"


def stems_check(run, params, tr):
    """Does a Demucs (htdemucs_6s) guitar stem help chords on full-band records? Same model, same beats (from the
    full mix), audio = mix | guitar stem | guitar + other stems. Layla vs its chart; the pairs by sequence agreement."""
    import soundfile as sf
    net, _ = cm.load(ROOT / "models/chords" / run / "best.pt")
    prior = state_prior(tr)
    ref, _, _ = layla_ref()
    res = {}
    for orig, lesson in PAIRS:
        g = STEMS / "guitar" / f"{orig}.wav"
        o = STEMS / "other" / f"{orig}.wav"
        if not g.exists():
            continue
        lab = json.loads((LAB / f"lesson_{lesson}.json").read_text())
        pt = [s for s in lab["spans"] if s["mode"] == "playthrough"] or lab["spans"]
        ref_seq = ce.collapse([(s["t"], s["t_end"], tuple(s["chord"])) for s in pt])
        row = {}
        for name in ("mix", "guitar", "guitar+other"):
            key = f"rec_{orig}" if name == "mix" else f"rec_{orig}__{name.replace('+', '_')}"
            if name == "mix":
                C = cd.features(key, cd.audio_for(orig))
            else:
                y, sr = sf.read(g, dtype="float32")
                if name == "guitar+other" and o.exists():
                    y2, _ = sf.read(o, dtype="float32")
                    n = min(len(y), len(y2))
                    y = y[:n] + y2[:n]
                C = cd.features(key, y=y)
            it = {"key": key, "audio": str(cd.audio_for(orig)), "beats": BEATS / f"rec_{orig}.npz"}
            pc = cd.CACHE / "post" / run / f"{key}.npz"
            if pc.exists():
                z = np.load(pc)
                post = {k: z[k] for k in ("root", "qual", "bass")}
            else:
                post = cm.posteriors(net, C)
                pc.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(pc, **{k: v.astype(np.float32) for k, v in post.items()})
            dur = len(C) / cd.FPS
            r = {}
            for m, beat in (("chordnet", True), ("chordnet_frame", False)):
                est = run_chordnet(post, it, dur, params, prior, beat, run)
                if est is None:
                    continue
                if orig == LAYLA_ID:
                    sc = ce.score_file(ref, est)
                    r[m] = {k: round(v["hit"] / v["s"], 4) for k, v in sc.items()}
                if ref_seq:
                    r[m + "_seq"] = {k: ce.sequence_agreement(ref_seq, ce.collapse(est, 1.0), k)["agreement"] for k in ("root", "majmin")}
            row[name] = r
        res[orig] = row
    return res


def stems_fullband(split, run, params, tr):
    """Guitar-stem front end on the weakly labelled full-band sets (tab_fullband, orig_weak): same model, same beats
    (from the mix), audio = mix | Demucs guitar stem | guitar + other stems. Only items whose stems exist."""
    import soundfile as sf
    net, _ = cm.load(ROOT / "models/chords" / run / "best.pt")
    prior = state_prior(tr)
    per = {}
    for it in fullband_items(split):
        vid = it["key"].split("_", 1)[1]
        g, o = STEMS / "guitar" / f"{vid}.wav", STEMS / "other" / f"{vid}.wav"
        if not g.exists():
            continue
        for name in ("mix", "guitar", "guitar+other"):
            key = it["key"] if name == "mix" else f"{it['key']}__{name.replace('+', '_')}"
            if name == "mix":
                C = cd.features(key, Path(it["audio"]))
            else:
                y, _ = sf.read(g, dtype="float32")
                if name == "guitar+other" and o.exists():
                    y2, _ = sf.read(o, dtype="float32")
                    n = min(len(y), len(y2))
                    y = y[:n] + y2[:n]
                C = cd.features(key, y=y)
            post = post_cache(net, run, key, it["audio"]) if name == "mix" else None
            if post is None:
                pc = cd.CACHE / "post" / run / f"{key}.npz"
                if pc.exists():
                    z = np.load(pc)
                    post = {k: z[k] for k in ("root", "qual", "bass")}
                else:
                    post = cm.posteriors(net, C)
                    pc.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(pc, **{k: v.astype(np.float32) for k, v in post.items()})
            est = run_chordnet(post, it, len(C) / cd.FPS, params, prior, True, run)
            if est is not None:
                per.setdefault(it["set"] + ":" + name, {})[it["key"]] = ce.score_file(it["ref"], est)
    return {k: ce.aggregate(v) for k, v in per.items()}


DEFAULT = {"p_change_frame": 0.02, "bass_thr": 0.5, "obs_scale": 1.0, "tmpl_p_change": 0.05, "tmpl_beta": 20.0}


def tune(run, tr):
    """Decoding settings picked on dev: mean majmin over GuitarSet comp + GZ2H dev (all modes) + full-band dev sets
    when they exist (tab_fullband, orig_weak). GuitarSet's learned
    P(change on a non-bar beat) is ~0 (its lead sheets change on bars only), so that one is tuned on dev instead."""
    base = {**DEFAULT, "p_change_bar": tr["p_change_bar"], "p_change_beat": tr["p_change_beat"]}
    best, trials = None, []

    def score(res, m):
        a = [res[m][s]["majmin"]["acc"] for s in ("gs_comp", "gz2h_all", "tab_fullband", "orig_weak") if s in res.get(m, {}) and res[m][s]["majmin"]["acc"] is not None]
        return float(np.mean(a)) if a else -1
    grid = [(osc, pb, bthr) for osc in (0.5, 1.0, 2.0) for pb in (0.02, 0.06, 0.15) for bthr in (0.5,)]
    grid += [(1.0, 0.06, 0.35), (1.0, 0.06, 0.7)]
    for osc, pb, bthr in grid:
        if True:
            p = {**base, "obs_scale": osc, "bass_thr": bthr, "p_change_beat": pb}
            res, _ = evaluate("dev", run, p, ["chordnet"], tr)
            trials.append({"params": p, "score": score(res, "chordnet")})
            print("tune", osc, pb, bthr, trials[-1]["score"], flush=True)
            if best is None or trials[-1]["score"] > best[1]:
                best = (p, trials[-1]["score"])
    pf_best = None
    for pf in (0.005, 0.02, 0.08):
        p = {**best[0], "p_change_frame": pf}
        res, _ = evaluate("dev", run, p, ["chordnet_frame"], tr)
        s = score(res, "chordnet_frame")
        trials.append({"params": p, "score_frame": s})
        if pf_best is None or s > pf_best[1]:
            pf_best = (pf, s)
    tb = None
    for tpc in (0.01, 0.05, 0.15):
        for beta in (10.0, 30.0):
            p = {**best[0], "tmpl_p_change": tpc, "tmpl_beta": beta}
            res, _ = evaluate("dev", run, p, ["template_hmm"], tr)
            s = score(res, "template_hmm")
            trials.append({"params": {"tmpl_p_change": tpc, "tmpl_beta": beta}, "score_template": s})
            if tb is None or s > tb[2]:
                tb = (tpc, beta, s)
    final = {**best[0], "p_change_frame": pf_best[0], "tmpl_p_change": tb[0], "tmpl_beta": tb[1]}
    return final, trials


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c1")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--methods", nargs="*", default=["chordnet", "chordnet_frame", "template_hmm", "triad_rule_v1", "madmom"])
    ap.add_argument("--out")
    ap.add_argument("--stems", action="store_true", help="also the guitar-stem front end on the full-band sets")
    ap.add_argument("--devset", help="frozen dev list to use instead of results/chord-round3-devset.json")
    ap.add_argument("--per-file", action="store_true", help="also write per-file scored / correct seconds (scores only)")
    ap.add_argument("--w-fuse", type=float, help="override: fuse the template HMM into chordnet with this weight")
    a = ap.parse_args(argv)
    global DEVSET
    if a.devset:
        DEVSET = Path(a.devset) if Path(a.devset).is_absolute() else ROOT / a.devset
    tr = learned_transitions()
    rd = ROOT / "models/chords" / a.run
    pfile = rd / "decode.json"
    if a.tune:
        params, trials = tune(a.run, tr)
        pfile.write_text(json.dumps({"params": params, "transitions": tr, "trials": trials}, indent=1))
    params = json.loads(pfile.read_text())["params"] if pfile.exists() else {**DEFAULT, "p_change_bar": tr["p_change_bar"], "p_change_beat": tr["p_change_beat"]}
    if a.w_fuse is not None:
        params = {**params, "w_fuse": a.w_fuse}
    res, _ = evaluate(a.split, a.run, params, a.methods, tr)
    out = {"split": a.split, "run": a.run, "params": params, "transitions": tr, "results": res}
    if a.per_file:
        out["per_file"] = {m: {st: {k: {mt: {"s": round(v[mt]["s"], 2), "hit": round(v[mt]["hit"], 2)} for mt in v}
                                    for k, v in f.items()} for st, f in sets.items()} for m, sets in LAST_PER.items()}
    if a.split == "test":
        out["pairs"] = pairs(a.run, params, tr, a.methods)
        out["stems"] = stems_check(a.run, params, tr)
    if a.stems:
        out["stems_fullband"] = stems_fullband(a.split, a.run, params, tr)
    p = Path(a.out) if a.out else ROOT / f"outputs/cache/chords/eval-{a.run}-{a.split}.json"
    p.write_text(json.dumps(out, indent=1))
    for m, sets in res.items():
        for s, r in sorted(sets.items()):
            print(f"{m:15s} {s:20s} " + "  ".join(f"{k} {r[k]['acc']} ({r[k]['seconds']}s)" for k in ce.METRICS))
    print("wrote", p)


if __name__ == "__main__":
    main()
