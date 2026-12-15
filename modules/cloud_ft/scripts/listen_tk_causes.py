"""Three Kings (TK) gap, attributed to causes, per video, with Erik Eklund (EE) as the control channel.

    python scripts/listen_tk_causes.py [--channels three_kings,erik_eklund] [--out outputs/cache/listening/tk_causes.json]

Each reference note (playhead time + per-video offset, audio pitch, tied notes already dropped) goes to the FIRST
stage that explains it, matching one-to-one on what earlier stages left (reference and detector notes alike):
  1 hit            same pitch, +-50 ms, per-video offset (what the test score counts)
  2 run_offset     same pitch, +-50 ms after a per-run offset (fitted to this detector within +-3 s: an upper bound)
  3 jitter         same pitch, +-200 ms (per-run offset): onset timing noise inside a run
  4 bend_target    bend-marked notes: the bent pitch (fret + bend amount), +-200 ms
  5 neighbour      +-1/2 semitones, +-200 ms (fret misread, unmarked bend/slide, slide arriving)
  6 octave         +-12, +-200 ms
  7 audible_missed nothing matched, but the pitch class is in the audio chroma at the label (>= 0.5 of the frame max
                   within 150 ms; guitar stem when one exists, else the mix): a detector miss or a reader error that
                   happens to land on a sounding pitch class
  8 absent         nothing matched and the pitch class is not in the chroma: reader error or tab != what is played
Chance control: the same stages with every reference pitch moved by +6 semitones (wrong labels on purpose); the
explained share there is what the loose stages give by coincidence.
(f) Recall at stage 1 by inter-onset interval to the next reference onset and by the note's level relative to the
mix (CQT dB at the fundamental minus the frame maximum over all pitches, max over the 100 ms after the label).
Diagnosis only: nothing here feeds a test score or a training choice.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import listen_tk_diag as D  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

STAGES = ("hit", "run_offset", "jitter", "bend_target", "neighbour", "octave", "audible_missed", "absent")
STEM_DIR = ld.CACHE / "stems" / "htdemucs_6s"
IOI_BINS = ((0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 99))
LEVEL_BINS = ((-6, 1), (-12, -6), (-20, -12), (-99, -20))


def run_offsets(ref, det) -> dict:
    by = defaultdict(list)
    for i, n in enumerate(ref):
        by[n["run"]].append(i)
    return {r: te.estimate_offset([ref[i] for i in idx], det, max_offset=3.0, tol=0.05)["offset_s"] for r, idx in by.items()}


def staged(ref, det, chroma_present, run_off) -> list[str]:
    """Stage of each reference note (see module doc)."""
    stage = [None] * len(ref)
    used = set()

    def step(name, tol, cand, pitch_fn, per_run):
        idx = [i for i in range(len(ref)) if stage[i] is None and cand(ref[i])]
        dj = [j for j in range(len(det)) if j not in used]
        if not idx or not dj:
            return
        for d_p in pitch_fn:
            idx = [i for i in idx if stage[i] is None]
            dj = [j for j in dj if j not in used]
            rs = [dict(ref[i], t=ref[i]["t"] + (run_off.get(ref[i]["run"], 0.0) if per_run else 0.0),
                       pitch=ref[i]["pitch"] + d_p(ref[i])) for i in idx]
            ds = [det[j] for j in dj]
            for a, b in te.match_notes(rs, ds, tol, 0.0):
                stage[idx[a]] = name
                used.add(dj[b])

    allr = lambda n: True  # noqa: E731
    z = [lambda n: 0]
    step("hit", 0.05, allr, z, False)
    step("run_offset", 0.05, allr, z, True)
    step("jitter", 0.2, allr, z, True)
    step("bend_target", 0.2, lambda n: n["tech"] == "bend",
         [lambda n: int(round(n.get("bend") or 2))], True)
    step("neighbour", 0.2, allr, [lambda n, k=k: k for k in (1, -1, 2, -2)], True)
    step("octave", 0.2, allr, [lambda n: 12, lambda n: -12], True)
    for i in range(len(ref)):
        if stage[i] is None:
            stage[i] = "audible_missed" if chroma_present[i] else "absent"
    return stage


def level_and_ioi(ref, x):
    import librosa
    hop = 512
    fps = ld.SR / hop
    C = np.abs(librosa.cqt(x, sr=ld.SR, hop_length=hop, fmin=librosa.midi_to_hz(33), n_bins=60, bins_per_octave=12))
    dB = librosa.amplitude_to_db(C, ref=np.max)
    onsets = np.array(sorted({round(n["t"], 2) for n in ref}))
    lev, ioi = [], []
    for n in ref:
        a = int(n["t"] * fps)
        b = a + max(1, int(0.1 * fps))
        k = n["pitch"] - 33
        if 0 <= a < dB.shape[1] and 0 <= k < 60:
            lev.append(float(dB[k, a:b].max() - dB[:, a:b].max()))
        else:
            lev.append(None)
        nxt = onsets[onsets > n["t"] + 0.03]
        ioi.append(float(nxt[0] - n["t"]) if len(nxt) else None)
    return lev, ioi


def chroma_presence(ref, x, shift=0):
    C, hop = D.chroma_of(x)
    fps = ld.SR / hop
    out = []
    for n in ref:
        a = int(n["t"] * fps)
        out.append(bool(0 <= a < C.shape[1] and C[(n["pitch"] + shift) % 12, a: a + max(1, int(0.15 * fps))].max() >= 0.5))
    return out


def stage_xtab(st, vals, bins):
    out = {}
    for lo, hi in bins:
        sel = [s for s, v in zip(st, vals) if v is not None and lo <= v < hi]
        out[f"{lo}..{hi}"] = {"n": len(sel), **{s: sel.count(s) for s in STAGES}}
    return out


def binned(vals, hits, bins):
    out = {}
    for lo, hi in bins:
        sel = [h for v, h in zip(vals, hits) if v is not None and lo <= v < hi]
        out[f"{lo}..{hi}"] = te.prop(sum(sel), len(sel))
    return out


def r2_notes(it, role, run="r2-s0"):
    """r2-s0 notes at its operating point on a dev or test video (probabilities cached by train_listen)."""
    from tutortab.listen_model import decode
    split = "test" if role == "test" else "dev"
    f = TL.probs_path(run, split, it["id"])
    if not f.exists():
        return None
    th = json.loads((TL.CK / run / "thresholds.json").read_text())
    z = np.load(f)
    ns = decode(z["on"].astype(np.float32), z["fr"].astype(np.float32), th["onset_thr"], th["frame_thr"])
    return TL.notes_in_windows(ns, TL.merged_windows(it["spans"], 3.0))


def video(it, role):
    vid = it["id"]
    ref = D.ref_notes(it)
    x = ld.cached_audio("yt_" + vid, Path(it["audio_src"]))
    gstem = STEM_DIR / "guitar" / f"{vid}.wav"
    xs = ld.cached_audio(f"stem_guitar_{vid}", gstem) if gstem.exists() else None
    pres = chroma_presence(ref, xs if xs is not None else x)
    pres_null = chroma_presence(ref, xs if xs is not None else x, shift=6)
    lev, ioi = level_and_ioi(ref, x)
    dets = {"basic_pitch": notes_from_basic_pitch_csv(it["bp_csv"])}
    bps = ld.CACHE / "stems" / "bp" / "guitar" / f"{vid}.csv"
    if bps.exists():
        dets["basic_pitch_guitar_stem"] = notes_from_basic_pitch_csv(bps)
    if role in ("dev", "test"):
        n2 = r2_notes(it, role)
        if n2 is not None:
            dets["r2-s0"] = n2
    rec = {"id": vid, "channel": it["channel"], "role": role, "n_ref": len(ref), "chroma_audio": "guitar_stem" if xs is not None else "mix",
           "techniques": dict(Counter(n["tech"] for n in ref)), "by_detector": {}}
    for name, det in dets.items():
        ro = run_offsets(ref, det)
        st = staged(ref, det, pres, ro)
        null_ref = [dict(n, pitch=n["pitch"] + 6) for n in ref]
        st_null = staged(null_ref, det, [False] * len(ref), run_offsets(null_ref, det))
        hits = [s == "hit" for s in st]
        offs = np.array(list(ro.values()))
        tech = {}
        for t in D.TECH:
            sel = [s for s, n in zip(st, ref) if n["tech"] == t]
            tech[t] = {"n": len(sel), "hit": te.prop(sel.count("hit"), len(sel)),
                       "stages": dict(Counter(sel))}
        rec["by_detector"][name] = {
            "stages": {s: st.count(s) for s in STAGES},
            "stages_chance": {s: st_null.count(s) for s in STAGES},
            "run_offsets_s": {"runs": len(ro), "median": round(float(np.median(offs)), 3),
                              "iqr": round(float(np.subtract(*np.percentile(offs, [75, 25]))), 3),
                              "range": [round(float(offs.min()), 3), round(float(offs.max()), 3)],
                              "share_abs_gt_50ms": round(float((np.abs(offs) > 0.05).mean()), 3)},
            "techniques": tech,
            "stages_by_level_db": stage_xtab(st, lev, LEVEL_BINS),
            "stages_by_ioi_s": stage_xtab(st, ioi, IOI_BINS),
            "hit_by_ioi_s": binned(ioi, hits, IOI_BINS),
            "hit_by_level_db": binned(lev, hits, LEVEL_BINS)}
    lv = [v for v in lev if v is not None]
    rec["level_db_quartiles"] = [round(float(q), 1) for q in np.percentile(lv, [25, 50, 75])] if lv else None
    rec["ioi_s_median"] = round(float(np.median([v for v in ioi if v is not None])), 3)
    rec["chroma_present_share"] = round(float(np.mean(pres)), 4)
    rec["chroma_present_share_tritone_null"] = round(float(np.mean(pres_null)), 4)
    rec["n_ref_chroma_present"] = int(sum(pres))
    rec["n_ref_chroma_present_null"] = int(sum(pres_null))
    return rec


def pooled(recs, det):
    tot, ch = Counter(), Counter()
    n = 0
    ioi, lev = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    tech = defaultdict(Counter)
    xl, xi = defaultdict(Counter), defaultdict(Counter)
    cp = cpn = 0
    for r in recs:
        b = r["by_detector"].get(det)
        if not b:
            continue
        n += r["n_ref"]
        cp += r["n_ref_chroma_present"]
        cpn += r["n_ref_chroma_present_null"]
        for k, v in b["stages_by_level_db"].items():
            xl[k].update(v)
        for k, v in b["stages_by_ioi_s"].items():
            xi[k].update(v)
        tot.update(b["stages"])
        ch.update(b["stages_chance"])
        for k, v in b["hit_by_ioi_s"].items():
            ioi[k][0] += v["k"]; ioi[k][1] += v["n"]
        for k, v in b["hit_by_level_db"].items():
            lev[k][0] += v["k"]; lev[k][1] += v["n"]
        for t, v in b["techniques"].items():
            tech[t].update(v["stages"])
    if not n:
        return None
    return {"videos": sum(1 for r in recs if det in r["by_detector"]), "n_ref": n,
            "stages": {s: te.prop(tot[s], n) for s in STAGES},
            "stages_chance": {s: te.prop(ch[s], n) for s in STAGES},
            "chroma_present": te.prop(cp, n), "chroma_present_tritone_null": te.prop(cpn, n),
            "stages_by_level_db": {k: dict(v) for k, v in xl.items()},
            "stages_by_ioi_s": {k: dict(v) for k, v in xi.items()},
            "hit_by_ioi_s": {k: te.prop(*v) for k, v in ioi.items()},
            "hit_by_level_db": {k: te.prop(*v) for k, v in lev.items()},
            "techniques": {t: {"n": sum(c.values()), "share_of_refs": round(sum(c.values()) / n, 4),
                               "stages": dict(c)} for t, c in tech.items()}}


def wrong_label_share(p_obs, p_null, p_true):
    """Mixture estimate of the share of labels whose pitch class does not sound at the labeled time: present rate
    p_obs = (1 - f) p_true + f p_null, with p_true from the control channel (EE) and p_null from tritone-shifted
    labels in the same audio. An upper bound if true notes are harder to see in this audio than in EE's."""
    if p_true - p_null <= 0:
        return None
    return round(float(min(1.0, max(0.0, (p_true - p_obs) / (p_true - p_null)))), 4)


def summarize(res: dict) -> dict:
    P = res["pooled"]
    ee = P["erik_eklund/test/r2-s0"]
    p_true = ee["chroma_present"]["p"]

    def rates(b, n):
        return {s: round(b.get(s, 0) / max(n, 1), 4) for s in STAGES}

    def counterfactual(tk, key):
        """Stage-1 hit rate TK would have with its own bin mix (level or IOI) but EE's hit rate per bin."""
        tot = sum(v["n"] for v in tk[key].values())
        return round(sum(v["n"] * ee[key][k]["p"] for k, v in tk[key].items() if ee[key][k]["p"] is not None) / tot, 4)
    out = {"control_true_note_chroma_present": ee["chroma_present"], "per_video": [], "pooled": {}}
    for r in res["videos"]:
        if r["channel"] != "three_kings":
            continue
        row = {"id": r["id"], "role": r["role"], "n_ref": r["n_ref"], "chroma_audio": r["chroma_audio"],
               "bend_marked": r["techniques"].get("bend", 0), "slide_hammer_pull": sum(r["techniques"].get(t, 0) for t in ("slide", "hammer", "pull")),
               "chroma_present": r["chroma_present_share"], "chroma_present_null": r["chroma_present_share_tritone_null"],
               "wrong_label_share_est": wrong_label_share(r["chroma_present_share"], r["chroma_present_share_tritone_null"], p_true),
               "level_db_quartiles": r["level_db_quartiles"], "ioi_s_median": r["ioi_s_median"]}
        for det in ("basic_pitch", "r2-s0"):
            b = r["by_detector"].get(det)
            if b:
                row[det] = {"stages": rates(b["stages"], r["n_ref"]), "chance": rates(b["stages_chance"], r["n_ref"]),
                            "run_offsets_s": b["run_offsets_s"],
                            "bend_hit_fretted": b["techniques"]["bend"]["hit"]["p"],
                            "bend_target_extra": b["stages"]["bend_target"]}
        out["per_video"].append(row)
    for key in ("three_kings/test/r2-s0", "three_kings/test/basic_pitch", "three_kings/test/basic_pitch_guitar_stem",
                "three_kings/dev/r2-s0", "three_kings/all/basic_pitch", "erik_eklund/test/r2-s0", "erik_eklund/test/basic_pitch"):
        v = P[key]
        n = v["n_ref"]
        st = {s: v["stages"][s]["p"] for s in STAGES}
        ch = {s: v["stages_chance"][s]["p"] for s in STAGES}
        row = {"n_ref": n, "videos": v["videos"], "stages": st, "stages_chance": ch,
               "timing_recoverable_minus_chance": round(st["run_offset"] + st["jitter"] - ch["run_offset"] - ch["jitter"], 4),
               "chroma_present": v["chroma_present"]["p"], "chroma_present_null": v["chroma_present_tritone_null"]["p"],
               "wrong_label_share_est": wrong_label_share(v["chroma_present"]["p"], v["chroma_present_tritone_null"]["p"], p_true),
               "bend_marked_share": v["techniques"].get("bend", {}).get("share_of_refs"),
               "hit_by_level_db": v["hit_by_level_db"], "hit_by_ioi_s": v["hit_by_ioi_s"],
               "level_bin_share": {k: round(x["n"] / n, 4) for k, x in v["hit_by_level_db"].items()},
               "ioi_bin_share": {k: round(x["n"] / n, 4) for k, x in v["hit_by_ioi_s"].items()}}
        if key.startswith("three_kings") and key.endswith("r2-s0"):
            row["hit_if_ee_rates_per_level_bin"] = counterfactual(v, "hit_by_level_db")
            row["hit_if_ee_rates_per_ioi_bin"] = counterfactual(v, "hit_by_ioi_s")
        out["pooled"][key] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="three_kings,erik_eklund")
    ap.add_argument("--out", default=str(ld.CACHE / "tk_causes.json"))
    ap.add_argument("--summarize", action="store_true", help="only (re)write the summary from --out")
    a = ap.parse_args()
    if a.summarize:
        res = json.loads(Path(a.out).read_text())
        res["summary"] = summarize(res)
        Path(a.out).write_text(json.dumps(res, indent=1))
        return
    chans = set(a.channels.split(","))
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    recs = []
    for it in sc:
        if it["channel"] not in chans:
            continue
        r = video(it, roles.get(it["id"]))
        b = r["by_detector"]["basic_pitch"]["stages"]
        print(it["id"], it["channel"], r["role"], r["n_ref"], {k: round(v / r["n_ref"], 3) for k, v in b.items()}, flush=True)
        recs.append(r)
    out = {"about": __doc__.strip(), "videos": recs, "pooled": {}}
    for c in sorted(chans):
        for role in ("all", "test", "dev", "train"):
            sub = [r for r in recs if r["channel"] == c and (role == "all" or r["role"] == role)]
            for det in ("basic_pitch", "basic_pitch_guitar_stem", "r2-s0"):
                p = pooled(sub, det)
                if p:
                    out["pooled"][f"{c}/{role}/{det}"] = p
    if "erik_eklund/test/r2-s0" in out["pooled"]:
        out["summary"] = summarize(out)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
