"""Build a lesson-keyed practice chart for one song: the lessons are the answer key, the record says when.

    python scripts/lesson_chart.py layla-unplugged-eric-clapton [--check-audio OUT.m4a]

Inputs: data/lesson_keys/<song_id>.json (form, per-beat patterns, taught shapes, licks, each with
lesson id + timestamp), the original recording (data/manifest.csv kind=original, audio from
--audio-dir), its Basic Pitch notes (data/notes/<rec>.csv) and WhisperX words (vocal sections).
Beat activations come from the Beat This! network, run in its own venv (.venv-beats, see
scripts/beat_activations.py) and cached in outputs/cache/beats/.

Output: app/charts/<song_id>.json in the existing chart format (beat_times, segments by beat
column, bar_offset) plus: bars (explicit bar-start columns), sections (named, from the lesson form),
shapes (taught frets per chord, or generic), tab (lick notes with record times and confidence),
low_confidence (bars / notes the record does not back up) and quality (before/after numbers).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import lesson_chart as LC  # noqa: E402

SR, HOP = 22050, 512


def load_audio(path: Path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y


def find_audio(audio_dir: Path, vid: str) -> Path:
    for ext in ("m4a", "webm", "opus", "mp3", "wav"):
        p = audio_dir / f"{vid}.{ext}"
        if p.exists():
            return p
    raise SystemExit(f"no audio for {vid} in {audio_dir}")


def beat_cache(rec: str, audio: Path) -> dict:
    out = ROOT / "outputs" / "cache" / "beats" / f"{rec}.npz"
    if not out.exists():
        py = ROOT / ".venv-beats" / "bin" / "python"
        if not py.exists():
            raise SystemExit("beat activations missing and .venv-beats not set up (see scripts/beat_activations.py)")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(py), str(ROOT / "scripts" / "beat_activations.py"), str(audio), str(out)], check=True)
    z = np.load(out)
    return {k: z[k] for k in z.files}


def features(y, cache: Path):
    """Harmonic CQT (C1..B7) -> treble chroma (C3 up), bass chroma (C1..F#3), RMS; frame times."""
    import librosa
    if cache.exists():
        C = np.load(cache)
    else:
        yh = librosa.effects.harmonic(y, margin=2)
        C = np.abs(librosa.cqt(yh, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_bins=84, bins_per_octave=12)).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, C)
    L = np.log1p(20 * C)

    def fold(lo, hi):
        out = np.zeros((12, L.shape[1]))
        for i in range(lo, hi):
            out[i % 12] += L[i]
        return out
    t = librosa.frames_to_time(np.arange(C.shape[1]), sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0][: C.shape[1]]
    return t, fold(24, 84), fold(0, 30), rms


def per_beat(t, X, edges):
    out = np.zeros((X.shape[0], len(edges) - 1))
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (t >= a) & (t < b)
        if m.any():
            out[:, k] = X[:, m].mean(1)
    return out


def onsets_of(y):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=256)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, units="time"), env


def librosa_beats(env):
    import librosa
    _, b = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=256, units="time")
    return b


def read_notes(path: Path):
    rows = []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            rows.append((float(row[0]), float(row[1]), int(row[2]), int(row[3])))
    rows.sort()
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])


def vocal_words(path: Path):
    if not path.exists():
        return []
    d = json.load(open(path))
    return [w["start"] for s in d.get("segments", []) for w in s.get("words", []) if "start" in w]


# ---------------------------------------------------------------------------------------------
def build_grid(bt: dict, onsets, env, music_start: float, log: dict) -> np.ndarray:
    """Beat grid: Beat This! peaks from the first stretch where an independent tracker (librosa DP)
    agrees. Before that stretch (an intro played alone, all pushes on the swung off-beats) the
    network tends to lock onto the strums; if the intro's onsets repeat at a whole number of beats
    of the steady tempo, the grid is continued backwards at that tempo instead. Beats stop at the
    ending (gap > 6 s)."""
    net = LC.dedupe_beats(bt["net_beats"])
    lib = librosa_beats(env)
    i0 = LC.first_reliable(net, lib)
    if i0 is None:
        raise SystemExit("no stretch where the two trackers agree; grid not trustworthy")
    P0 = float(np.median(np.diff(net[i0:i0 + 16])))
    head_end = float(net[i0])
    fps = SR / 256
    t0 = music_start - 0.2
    width = min(6.0, head_end - t0)
    hp = LC.head_repeat(env, fps, t0, width)
    mapped = LC.map_back(net, t0, width, hp["lag_s"], hp["stretch"])
    mid = net[(net >= t0 + width) & (net < head_end)]
    core = np.concatenate([mapped, mid, net[i0:]])
    core = core[np.concatenate([[True], np.diff(core) > 0.5 * P0])]
    per = float(np.median(np.diff(mapped))) if len(mapped) > 2 else P0
    count_in_from = max(0.0, music_start - 4 * per - 0.05)
    lead = core[0] - per * np.arange(int(np.floor((core[0] - count_in_from) / per)), 0, -1)
    ext = np.concatenate([lead, core])
    j = len(lead) + len(mapped)
    hp["join_ibi_dev"] = round(float(abs((ext[j] - ext[j - 1]) / P0 - 1)), 3) if 0 < j < len(ext) else None
    hp["ok"] = bool(hp["corr"] >= 0.4 and abs(hp["stretch"] - 1) <= 0.05 and (hp["join_ibi_dev"] or 0) <= 0.15)
    cand = {"extended": ext,
            "beat_this": np.concatenate([net[(net >= count_in_from) & (net < head_end)], net[i0:]]), "librosa": lib}
    scores = {}
    for name, b in cand.items():
        hb = b[(b >= music_start - 0.7) & (b <= head_end)]
        ho = onsets[(onsets >= music_start - 0.3) & (onsets < head_end)]
        ibi = np.diff(hb)
        scores[name] = {"swing": round(LC.swing_offbeat_score(hb, ho), 3),
                        "max_ibi_dev": round(float(np.max(np.abs(ibi / P0 - 1))) if len(ibi) else 0.0, 3),
                        **{k_: round(v, 3) for k_, v in LC.onset_metrics(hb, ho).items()}}
    pick = "extended" if hp["ok"] else "beat_this"
    log["head"] = {"reliable_from_s": round(head_end, 2), "steady_period_s": round(P0, 4), "head_repeat": hp, "scores": scores, "picked": pick}
    return LC.cut_at_ending(cand[pick])


def grid_report(name, b, onsets, lo, hi):
    bb = b[(b >= lo) & (b < hi)]
    oo = onsets[(onsets >= lo) & (onsets < hi)]
    m = LC.onset_metrics(bb, oo)
    return {"grid": name, "span": [lo, hi], "n": int(len(bb)), "f": round(m["f"], 3), "on_onset": round(m["precision"], 3),
            "residual_ms": round(1000 * m["residual"], 1), "swing": round(LC.swing_offbeat_score(bb, oo), 3)}


def decode(key: dict, edges, TR, BS, EN, db):
    patterns = key["patterns"]
    form = key["form"]
    labels = set()
    for p in patterns.values():
        for lab in p.get("beats", []) + p.get("holds", []):
            labels.add(lab)
            labels.update(lab.split("|"))
    labels = sorted(labels)
    shapes = key["shapes"]
    E = LC.beat_emissions(TR, BS, EN, labels, shapes)
    by_label = {l: E[i] for i, l in enumerate(labels)}
    states = LC.unroll_form(form, patterns)
    em = np.array([by_label[s["chord"]] for s in states])
    lp, lq = np.log(np.clip(db, 0.02, 0.98)), np.log(np.clip(1 - db, 0.02, 0.98))
    down = np.array([s["down"] and not s.get("hold") for s in states])
    em = em + 0.25 * np.where(down[:, None], lp[None, :], lq[None, :])
    start, final = LC.form_bounds(states, len(form))
    path = LC.viterbi_states(em, states, start, stretch_pen=2.5, final=final)
    return states, path, by_label, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song_id")
    ap.add_argument("--audio-dir", default=str(ROOT.parent / "gta-features" / "data" / "audio"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-audio", default=None, help="write recording (L) + click and chord tones (R) to this .m4a")
    a = ap.parse_args()
    key = json.load(open(ROOT / "data" / "lesson_keys" / f"{a.song_id}.json"))
    rec = key["recording"]
    out_path = Path(a.out) if a.out else ROOT / "app" / "charts" / f"{a.song_id}.json"
    base = ROOT / "outputs" / "cache" / "lesson_chart" / f"{a.song_id}.before.json"
    app_chart = ROOT / "app" / "charts" / f"{a.song_id}.json"
    old = json.load(open(app_chart)) if app_chart.exists() else None
    if old and old.get("source") != "lessons":       # keep the chord-guesser chart for before/after
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_text(json.dumps(old))
    old = json.load(open(base)) if base.exists() else old
    audio = find_audio(Path(a.audio_dir), rec)
    y = load_audio(audio)
    dur = len(y) / SR
    bt = beat_cache(rec, audio)
    onsets, env = onsets_of(y)
    nt0, nt1, npitch, nvel = read_notes(ROOT / "data" / "notes" / f"{rec}.csv")
    t, tr, bs, rms = features(y, ROOT / "outputs" / "cache" / "lesson_chart" / f"{rec}_cqt.npy")
    log: dict = {}

    music_start = LC.music_start(nt0, npitch, nvel)
    log["music_start_s"] = round(music_start, 2)
    grid = build_grid(bt, onsets, env, music_start, log)
    # close the last column where the final chord dies away (before the applause)
    end_t = min(dur, LC.music_end(nt0, nt1, nvel, float(grid[-1])))
    log["music_end_s"] = round(end_t, 2)
    beats = np.concatenate([grid, [end_t]])
    # column 0 = before the first beat; a last column after the music (applause) decodes as N
    edges = np.concatenate([[0.0], beats] + ([[dur]] if dur > end_t + 0.5 else []))
    # features per column (column k spans edges[k]..edges[k+1]); decode from column 1 (first beat)
    TR, BS = per_beat(t, tr, edges), per_beat(t, bs, edges)
    EN = per_beat(t, rms[None, :], edges)[0]
    fps = float(bt["fps"])
    dba = bt["downbeat"]
    db = np.array([dba[max(0, int((x - 0.04) * fps)): int((x + 0.04) * fps) + 1].max() if int(x * fps) < len(dba) else 0.0 for x in edges[:-1]])
    cols = slice(1, len(edges) - 1)                   # decode the beat columns
    states, path, by_label_c, labels = decode(key, edges[cols.start:], TR[:, cols], BS[:, cols], EN[cols], db[cols])
    nB = len(path)
    beat_lab = [LC.resolve_label(states[s]["chord"], by_label_c, i) for i, s in enumerate(path)]
    form = key["form"]
    # bars: positions flagged down; holds start a bar; silence states are not bars
    # bar lines: pattern positions flagged as bar starts; inside held chords (the ending) the 4/4
    # grid continues, and a column after a fermata (a beat > 2.5x the median) starts a new bar
    med_ibi = float(np.median(np.diff(grid)))
    bar_cols = []
    for i, s in enumerate(path):
        st = states[s]
        c = i + 1
        new_state = i == 0 or path[i - 1] != s
        if st.get("hold"):
            if st["chord"] == "N":
                continue
            after_fermata = c > 1 and edges[c] - edges[c - 1] > 2.5 * med_ibi
            if not bar_cols or c - bar_cols[-1] >= 4 or after_fermata:
                bar_cols.append(c)
        elif st["down"] and new_state:
            bar_cols.append(c)
    # sections from form items (+ split by vocals)
    words = np.array(vocal_words(ROOT / "data" / "transcripts" / "whisperx" / f"{rec}.json"))
    secs = []
    for i, s in enumerate(path):
        st = states[s]
        item = form[st["item"]]
        lab = item["section"]
        if item.get("split_by_vocals"):
            key_c = (st["item"], st["cycle"])
            lab = ("vocals", key_c)
        if not secs or secs[-1]["key"] != (st["item"], lab if isinstance(lab, str) else st["cycle"]):
            secs.append({"key": (st["item"], lab if isinstance(lab, str) else st["cycle"]), "label": lab, "c0": i + 1, "c1": i + 2, "item": st["item"]})
        else:
            secs[-1]["c1"] = i + 2
    named = []
    for s_ in secs:
        lab = s_["label"]
        if not isinstance(lab, str):
            item = form[s_["item"]]
            t0, t1 = edges[s_["c0"]], edges[min(s_["c1"], len(edges) - 1)]
            sung = bool(len(words) and ((words >= t0) & (words < t1)).sum() >= 2)
            lab = item["split_by_vocals"]["vocals" if sung else "no_vocals"]
        if named and named[-1]["label"] == lab:
            named[-1]["c1"] = s_["c1"]
        else:
            named.append({"label": lab, "c0": s_["c0"], "c1": s_["c1"]})
    named = [n for n in named if n["label"] not in ("Count-in", "End") or True]
    # segments by column; column 0 and the count-in are "N" (not drawn)
    segs = []
    for i, lab in enumerate(beat_lab):
        c = i + 1
        if segs and segs[-1]["chord"] == lab and segs[-1]["end_beat"] == c:
            segs[-1]["end_beat"] = c + 1
        else:
            segs.append({"chord": lab, "start_beat": c, "end_beat": c + 1, "start": round(float(edges[c]), 3)})
    chord_segs = [s_ for s_ in segs if s_["chord"] != "N"]
    # quality ----------------------------------------------------------------------------------
    bar_beats = [c - 1 for c in bar_cols]
    E_all = {l: by_label_c[l] for l in labels}
    fits = LC.bar_fit(E_all, beat_lab, bar_beats, nB)
    for f_, c in zip(fits, bar_cols):
        f_["col"] = c
    music_bars = [(n + 1, f_) for n, f_ in enumerate(fits)]
    # bar numbering for the report: bar 1 = first bar after the count-in
    low = [{"bar": n, "t": round(float(edges[f_["col"]]), 2), "fit": round(f_["fit"], 3), "margin": round(f_["margin"], 3),
            "chords": sorted(set(beat_lab[f_["col"] - 1: (bar_cols[n] - 1 if n < len(bar_cols) else nB)]))}
           for n, f_ in music_bars if f_["margin"] < -0.12]
    on_bar = LC.changes_on_bar([l for l in beat_lab], bar_beats)
    nonN = [i for i, l in enumerate(beat_lab) if l != "N"]
    mean_fit = float(np.mean([E_all[beat_lab[i]][i] for i in nonN])) if nonN else 0.0
    # tab: licks aligned to the record ---------------------------------------------------------
    tab, lick_report = align_licks(key, named, edges, path, states, nt0, npitch, onsets)
    # shapes
    used = sorted({s_["chord"] for s_ in chord_segs})
    shapes_out = {}
    for ch in used:
        sh = key["shapes"].get(ch) or {}
        shapes_out[ch] = {"frets": sh.get("frets"), "generic": not sh.get("frets"),
                          "src": [f"{v}@{ts:.0f}s" for v, ts, *_ in sh.get("src", [])]}
        if sh.get("alt"):
            shapes_out[ch]["alt"] = {"name": sh["alt"]["name"], "frets": sh["alt"]["frets"]}
    untaught = {f["section"] for f in form if not key["patterns"][f["pattern"]].get("src") and f["pattern"] != "silence"}
    # first bar column -> bar_offset (backward compatible: first bar starts at column 1 + bar_offset)
    first_bar = bar_cols[0]
    tempo = round(60.0 / float(np.median(np.diff(grid))), 1)
    chart = {
        "song_id": a.song_id, "title": (old or {}).get("title", a.song_id), "artist": (old or {}).get("artist", ""),
        "recording": rec, "recording_title": (old or {}).get("recording_title", ""),
        "source": "lessons", "lesson_key": f"data/lesson_keys/{a.song_id}.json", "lessons": list(key["lessons"]),
        "tempo": tempo, "beat_times": [round(float(x), 3) for x in beats], "duration": round(dur, 1),
        "vocabulary": [c for c in dict.fromkeys(s_["chord"] for s_ in chord_segs)], "transpose": 0,
        "bar_offset": first_bar - 1, "bars": bar_cols,
        "changes_on_bar": round(on_bar, 3), "mean_fit": round(mean_fit, 3),
        "segments": [{**s_, "fit": round(float(np.mean([E_all[s_["chord"]][c - 1] for c in range(s_["start_beat"], s_["end_beat"])])), 3)} for s_ in chord_segs],
        "sections": [{"label": n["label"], "c0": n["c0"], "c1": n["c1"], "start": round(float(edges[n["c0"]]), 2),
                      **({"conf": "low"} if n["label"] in untaught else {})} for n in named if n["label"] not in ("Count-in", "End")],
        "shapes": shapes_out, "tab": tab,
        "low_confidence": {"bars": low, "note": "bars whose charted chord scores clearly below the best other chord on the record (margin < -0.12)"},
    }
    # bar table (record evidence per beat) for review, next to the cache
    rows = []
    real = [l for l in labels if l != "N" and "|" not in l]
    for n, c0 in enumerate(bar_cols):
        c1 = bar_cols[n + 1] if n + 1 < len(bar_cols) else nB + 1
        beats_ = []
        for c in range(c0, c1):
            i = c - 1
            top = max(real, key=lambda l: E_all[l][i])
            beats_.append(f"{beat_lab[i]}{'' if top == beat_lab[i] else '(' + top + ')'}")
        sec = next((x["label"] for x in named if x["c0"] <= c0 < x["c1"]), "")
        rows.append(f"bar {n + 1:3d} {edges[c0]:7.2f}s {sec:<11} fit {fits[n]['fit']:.2f} margin {fits[n]['margin']:+.2f}  " + " ".join(beats_))
    (ROOT / "outputs" / "cache" / "lesson_chart" / f"{a.song_id}.bars.txt").write_text("\n".join(rows) + "\n")
    q = quality(old, chart, onsets, beats, E_all, labels, TR, BS, EN, edges, key, log, lick_report)
    chart["quality"] = q
    out_path.write_text(json.dumps(chart, indent=1) + "\n")
    print(json.dumps(q, indent=1))
    print_layout(chart)
    if a.check_audio:
        render_check(y, chart, Path(a.check_audio))


def quality(old, chart, onsets, beats, E_all, labels, TR, BS, EN, edges, key, log, lick_report):
    q = {"beat_grid": log, "grids": []}
    span = (log["music_start_s"] - 0.3, float(beats[-1]))
    for name, b in (("old chart", np.array(old["beat_times"]) if old else None), ("new chart", beats[:-1])):
        if b is None:
            continue
        q["grids"].append(grid_report(name, b, onsets, *span))
        q["grids"].append(grid_report(name + " (intro)", b, onsets, span[0], 12.0))
    new_ch = LC.change_columns(chart["segments"])
    q["changes"] = {"new": {"n": len(new_ch), "on_bar": round(LC.share_on(new_ch, chart["bars"]), 3), "on_bar_or_half": round(LC.share_on(new_ch, chart["bars"], True), 3)}}
    if old:
        oc = LC.change_columns(old["segments"])
        last = max(s["end_beat"] for s in old["segments"])
        ob = list(range(1 + old.get("bar_offset", 0), last, 4))
        q["changes"]["old"] = {"n": len(oc), "on_bar": round(LC.share_on(oc, ob), 3), "on_bar_or_half": round(LC.share_on(oc, ob, True), 3),
                               "stored_changes_on_bar": old.get("changes_on_bar")}
    # per-bar chroma fit of the old chart on the NEW features (same templates, no shapes) vs new
    if old:
        shapes = {}
        oc = np.zeros(len(edges) - 1, dtype=object)
        ob = np.array(old["beat_times"])
        labs_old = set(s["chord"] for s in old["segments"])
        E_old = LC.beat_emissions(TR, BS, EN, sorted(labs_old), shapes)
        idx = {l: i for i, l in enumerate(sorted(labs_old))}
        # old chord sounding at each new column midpoint
        mids = (edges[1:-1] + edges[2:]) / 2
        oseg = sorted(old["segments"], key=lambda s: s["start_beat"])
        def old_at(x):
            col = np.searchsorted(ob, x)          # columns: c>=1 starts at ob[c-1]
            for s in oseg:
                if s["start_beat"] <= col < s["end_beat"]:
                    return s["chord"]
            return None
        vals_old, vals_new = [], []
        per_old, per_new = [], []
        E_new_generic = LC.beat_emissions(TR, BS, EN, labels, {})
        lidx = {l: i for i, l in enumerate(labels)}
        for k, x in enumerate(mids):
            c_new = None
            for s in chart["segments"]:
                if s["start_beat"] <= k + 1 < s["end_beat"]:
                    c_new = s["chord"]
            o = old_at(x)
            per_old.append(E_old[idx[o], k + 1] if o else None)
            per_new.append(E_new_generic[lidx[c_new], k + 1] if c_new else None)
            if o and c_new:
                vals_old.append(E_old[idx[o], k + 1])
                vals_new.append(E_new_generic[lidx[c_new], k + 1])
        # per bar (new bar lines): mean fit of the old and the new chords on that bar's beats
        bo, bn_ = [], []
        bars_ = chart["bars"] + [len(mids) + 1]
        for c0, c1 in zip(bars_[:-1], bars_[1:]):
            ks = [k for k in range(c0 - 1, min(c1 - 1, len(per_old)))] if per_old else []
            o_ = [per_old[k] for k in ks if per_old[k] is not None]
            n_ = [per_new[k] for k in ks if per_new[k] is not None]
            if o_ and n_:
                bo.append(np.mean(o_)); bn_.append(np.mean(n_))
        q["bar_chord_fit_same_templates"] = {"old": round(float(np.mean(bo)), 3), "new": round(float(np.mean(bn_)), 3), "bars": len(bo),
                                              "new_better_or_equal": round(float(np.mean(np.array(bn_) >= np.array(bo) - 1e-9)), 3)}
        q["beat_chord_fit_same_templates"] = {"old": round(float(np.mean(vals_old)), 3), "new": round(float(np.mean(vals_new)), 3),
                                               "n_beats": len(vals_new), "note": "generic triad templates for both, scored on the new beat columns"}
    q["low_confidence_bars"] = len(chart["low_confidence"]["bars"])
    q["licks"] = lick_report
    return q


# ---------------------------------------------------------------------------------------------
def lick_events(notes):
    """Key notes [s, f, x] or [[s, f], [s, f], x] -> (events of acceptable pitches, positions)."""
    ev, pos = [], []
    for n in notes:
        if isinstance(n[0], list):
            sf = [tuple(p) for p in n[:-1]]
            ev.append([LC.tab_pitch(s, f) for s, f in sf])
            pos.append({"notes": [{"s": s, "f": f} for s, f in sf], "x": n[-1]})
        else:
            ev.append([LC.tab_pitch(n[0], n[1])])
            pos.append({"notes": [{"s": n[0], "f": n[1]}], "x": n[2]})
    return ev, pos


def align_licks(key, named, edges, path, states, nt0, npitch, onsets):
    tab, rep = [], []
    form = key["form"]
    for lick in key["licks"]:
        w = lick["where"]
        windows = []
        if "section" in w:
            for s in named:
                if s["label"] == w["section"]:
                    windows.append((float(edges[s["c0"]]) - w.get("pad_before_s", 0.0), float(edges[min(s["c1"], len(edges) - 1)]) + 1.0))
        else:   # beats of a pattern, every cycle
            pats = {w["pattern"]} | {f["last"] for f in form if f.get("pattern") == w["pattern"] and f.get("last")} if w["pattern"] == "riff" else {w["pattern"]}
            i = 0
            while i < len(path):
                st = states[path[i]]
                pname = form[st["item"]]["pattern"] if st["cycle"] < form[st["item"]].get("max", 1) - (1 if form[st["item"]].get("last") else 0) else form[st["item"]].get("last")
                if pname in pats and not st.get("hold") and st["pos"] == w["beats"][0]:
                    t0 = float(edges[i + 1]) - 0.25
                    t1 = float(edges[min(len(edges) - 1, i + 1 + (w["beats"][1] - w["beats"][0]))]) + 0.15
                    windows.append((t0, t1))
                    i += w["beats"][1] - w["beats"][0]
                else:
                    i += 1
        phrases = lick.get("phrases") or [{"notes": lick["notes"], "src": lick["src"]}]
        tot = matched = near_onset = 0
        for (t0, t1) in windows:
            m = (nt0 >= t0) & (nt0 < t1)
            rt, rp = nt0[m], npitch[m]
            # all phrases aligned jointly (order kept, rests allowed between phrases); a phrase's
            # alternative reading (another lesson's) replaces it when it matches more notes
            opts = []
            for ph in phrases:
                v = [ph["notes"]] + ([ph["alt"]] if ph.get("alt") else [])
                if ph.get("variants", {}).get("last"):
                    v.append(ph["notes"][:-1] + ph["variants"]["last"])
                opts.append(v)
            choice = [0] * len(phrases)

            def run(ch):
                ev, pos, owner, starts = [], [], [], []
                for pi, vi in enumerate(ch):
                    e_, p_ = lick_events(opts[pi][vi])
                    starts.append(len(ev))
                    ev += e_
                    pos += p_
                    owner += [pi] * len(e_)
                res = LC.align_events(ev, rt, rp, phrase_starts=starts[1:])
                return sum(r is not None for r in res), ev, pos, owner, res
            best = run(choice)
            for pi in range(len(phrases)):
                for vi in range(1, len(opts[pi])):
                    tryc = choice[:]
                    tryc[pi] = vi
                    r_ = run(tryc)
                    if r_[0] > best[0]:
                        best, choice = r_, tryc
            _, ev, pos, owner, res = best
            times = LC.fill_times([float(rt[k]) if k is not None else None for k in res], t0, t1)
            for pi in range(len(phrases)):
                idx = [i for i, o in enumerate(owner) if o == pi]
                n_ok = sum(res[i] is not None for i in idx)
                conf_phrase = n_ok / max(1, len(idx)) >= 0.6
                for i in idx:
                    r = res[i]
                    ok = r is not None and conf_phrase
                    for nn in pos[i]["notes"]:
                        tab.append({"t": round(times[i], 3), "s": nn["s"], "f": nn["f"], "x": pos[i]["x"], "lick": lick["id"], "phrase": pi,
                                    "conf": "ok" if ok else "low"})
                    tot += 1
                    if r is not None:
                        matched += 1
                        if np.abs(onsets - rt[r]).min() <= 0.07:
                            near_onset += 1
                rep.append({"lick": lick["id"], "phrase": pi, "variant": choice[pi], "window": [round(t0, 2), round(t1, 2)],
                            "matched": n_ok, "of": len(idx), "shown_as": "ok" if conf_phrase else "low",
                            "t": [round(times[idx[0]], 2), round(times[idx[-1]], 2)] if idx else None})
        rep.append({"lick": lick["id"], "total": tot, "matched": matched, "matched_frac": round(matched / max(1, tot), 3),
                    "matched_with_audio_onset_70ms": round(near_onset / max(1, matched), 3)})
    tab.sort(key=lambda n: (n["t"], -n["s"]))
    return tab, rep


def print_layout(chart):
    bt = chart["beat_times"]
    tcol = lambda c: 0.0 if c <= 0 else bt[min(c, len(bt)) - 1]
    bars = chart["bars"]
    segs = chart["segments"]
    for s in chart["sections"]:
        bs = [i + 1 for i, c in enumerate(bars) if s["c0"] <= c < s["c1"]]
        line = []
        for b in bs:
            c0 = bars[b - 1]
            c1 = bars[b] if b < len(bars) else s["c1"]
            chs = []
            for g in segs:
                if g["end_beat"] > c0 and g["start_beat"] < c1:
                    chs.append(g["chord"])
            line.append(" ".join(dict.fromkeys(chs)))
        print(f"{s['label']:<11} bars {bs[0] if bs else '-'}-{bs[-1] if bs else '-'}  {tcol(s['c0']):6.2f}s  | " + " | ".join(line))


# ---------------------------------------------------------------------------------------------
def render_check(y, chart, out: Path):
    """Left: the recording. Right: a click on every beat (accented on bar lines) and a quiet
    root + chord tone for the charted chord (taught shape pitches when known)."""
    import soundfile as sf
    sr = SR
    n = len(y)
    R = np.zeros(n, dtype=np.float32)
    bt = chart["beat_times"]
    bars = set(chart["bars"])
    for c, x in enumerate(bt[:-1], start=1):
        i = int(x * sr)
        acc = c in bars
        f = 1760.0 if acc else 1100.0
        L = int(0.03 * sr)
        tt = np.arange(L) / sr
        click = (0.6 if acc else 0.35) * np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.006)
        R[i:i + L] += click[: max(0, min(L, n - i))]
    tcol = lambda c: 0.0 if c <= 0 else bt[min(c, len(bt)) - 1]
    for s in chart["segments"]:
        t0, t1 = tcol(s["start_beat"]), tcol(s["end_beat"])
        sh = chart["shapes"].get(s["chord"], {})
        if sh.get("frets"):
            ps = LC.shape_pitches(sh["frets"])
        else:
            r = LC.root_pc(s["chord"])
            ps = [36 + r + 12] + [48 + p for p in LC.name_pcs(s["chord"])]
        root = min(ps)
        i0, i1 = int(t0 * sr), min(n, int(t1 * sr))
        tt = np.arange(i1 - i0) / sr
        env = np.minimum(1, tt / 0.02) * np.minimum(1, (tt[-1] - tt + 1e-3) / 0.05) if len(tt) else tt
        sig = 0.10 * np.sin(2 * np.pi * 440 * 2 ** ((root - 12 - 69) / 12) * tt)
        for p in ps:
            sig += 0.035 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * tt)
        R[i0:i1] += (sig * env).astype(np.float32)
    Lch = y / max(1e-9, np.abs(y).max()) * 0.8
    Rch = R / max(1e-9, np.abs(R).max()) * 0.8
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.wav")
    sf.write(tmp, np.stack([Lch, Rch], 1), sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-c:a", "aac", "-b:a", "160k", str(out)], check=True)
    tmp.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main()
