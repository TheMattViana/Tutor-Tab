"""Build the MoisesDB "real band" pack: guitar-only + backing audio per track, pseudo-labelled by the solo-path Kong
teacher (preset sep_v2_s0), for the Colab fine-tune (`train.py --moises-pack ... --p-moises ...`).

MoisesDB (CC BY-NC-SA 4.0, not redistributable) is read straight from the zip; nothing is extracted. Stems are
decoded member by member, mixed to mono, summed into guitar (stemName "guitar") and backing (every other stem),
resampled to 16 kHz and written as 16-bit FLAC, the same audio format as the other packs.

Layout (outputs/packs/moisesdb_v1/, gitignored):
  items.jsonl             one track per line: id, kind "moises", split train | dev, audio, backing, duration_s,
                          segments, spans, active (guitar-active regions), guitar_types, gains, stats, flags, train_ok
  audio/<id>.flac         guitar-only (sum of the track's guitar stems)
  backing/<id>.flac       sum of all non-guitar stems (same length, same time axis)
  labels/<id>.npz         pack label format (t, t_ref, pitch, dur, tol_s, ignore) + conf, dur_cap
  pack.json               provenance, teacher, counts
  manifest.csv / .json    per-track stats (also copied to results/ for the repo, without audio)

Stages (each resumable; a track is skipped when its outputs exist):
  audio    parallel workers, zip -> FLAC + per-track stats JSON (meta/<id>.json)
  teacher  Kong sep_v2_s0 on the guitar-only audio (MPS if available) -> labels/<id>.npz
  finish   items.jsonl, manifest, summary markdown
  pack     copy src/tutortab/cloud_ft into code/, manifest.json (bytes + sha256), and with --tar
           outputs/packs/tutortab_pack_<name>.tar (+ .sha256) for upload to Drive

Run the zip-reading stage with `python -I` (the archive is untrusted data); this script adds its own src/ path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SR = 16000
ZIP_DEFAULT = Path.home() / "Downloads" / "moisesdb.zip"
OUT_DEFAULT = ROOT / "outputs" / "packs" / "moisesdb_v1"
TEACHER = {"preset": "sep_v2_s0",
           "checkpoint": "outputs/cloud_results/sep_v2_bandmix_kong_s0/results/best_weights.pt",
           "onset_thr": 0.15, "frame_thr": 0.7, "max_dur_s": 0.35, "midi_range": [33, 88],
           "tuning_normalize": True}
FRAME_S = 0.1                 # activity analysis frame
ACT_ABS_DB = -50.0            # a frame is guitar-active above max(ACT_ABS_DB, loudest frame - ACT_REL_DB)
ACT_REL_DB = 40.0
MIN_ACTIVE_S = 10.0           # fewer guitar-active seconds -> track skipped (near-silent guitar)
BROKEN_MEDIAN_DUR_S = 0.03    # teacher sanity flags
BROKEN_NOTES_PER_S = 15.0    # flag only: chords make many notes per attack
BROKEN_ATTACKS_PER_S = 10.0   # distinct attacks (onsets merged within 30 ms) per active s; above this AND dense -> broken
DEV_MOD = 10                  # split: int(sha1(track_id)[:8], 16) % DEV_MOD == 0 -> dev (about 10%)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split_of(tid: str) -> str:
    return "dev" if int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16) % DEV_MOD == 0 else "train"


def to_int16(x):
    return (np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16)


def db(x):
    return float(20 * np.log10(max(float(x), 1e-12)))


# --------------------------------------------------------------------------- index
def index_zip(zpath: Path) -> dict:
    """track id -> {data_json member, files: {track_file_id: member}}"""
    z = zipfile.ZipFile(zpath)
    tracks: dict = {}
    for i in z.infolist():
        p = i.filename.split("/")
        if len(p) < 4 or p[0] != "moisesdb" or i.is_dir():
            continue
        tid = p[2]
        t = tracks.setdefault(tid, {"data_json": None, "files": {}})
        if p[-1] == "data.json" and len(p) == 4:
            t["data_json"] = i.filename
        elif p[-1].lower().endswith(".wav") and len(p) == 5:
            t["files"][Path(p[-1]).stem] = {"member": i.filename, "stem_dir": p[3], "size": i.file_size}
    return tracks


# --------------------------------------------------------------------------- audio stage
def activity(g: np.ndarray):
    n = int(FRAME_S * SR)
    T = len(g) // n
    if T == 0:
        return np.zeros(0, bool), np.zeros(0)
    fr = g[: T * n].reshape(T, n)
    rms_db = 10 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-20)
    thr = max(ACT_ABS_DB, float(np.max(rms_db)) - ACT_REL_DB)
    return rms_db > thr, rms_db


def regions(act: np.ndarray, gap_s=2.0, min_s=1.0):
    out = []
    idx = np.where(act)[0]
    if not len(idx):
        return out
    a = b = idx[0]
    for k in idx[1:]:
        if (k - b) * FRAME_S <= gap_s:
            b = k
        else:
            out.append([a * FRAME_S, (b + 1) * FRAME_S])
            a = b = k
    out.append([a * FRAME_S, (b + 1) * FRAME_S])
    return [[round(x, 2), round(y, 2)] for x, y in out if y - x >= min_s]


def process_track(zpath: str, tid: str, info: dict, out: str) -> dict:
    """Decode one track's stems from the zip -> audio/<id>.flac, backing/<id>.flac, meta/<id>.json."""
    import soundfile as sf
    import soxr
    out = Path(out)
    mf = out / "meta" / f"{tid}.json"
    if mf.exists():
        return json.loads(mf.read_text())
    t0 = time.time()
    z = zipfile.ZipFile(zpath)
    dj = json.loads(z.read(info["data_json"]))
    gtypes, stems_used, bleed, missing = [], {}, False, []
    guitar_ids, backing_ids = [], []
    for st in dj.get("stems", []):
        for tr in st.get("tracks", []):
            if tr["id"] not in info["files"]:
                missing.append(tr["id"])
                continue
            bleed = bleed or bool(tr.get("has_bleed"))
            if st["stemName"] == "guitar":
                guitar_ids.append(tr["id"])
                gtypes.append(tr.get("trackType", "?"))
            else:
                backing_ids.append(tr["id"])
                stems_used[st["stemName"]] = stems_used.get(st["stemName"], 0) + 1
    meta = {"id": tid, "song": dj.get("song"), "artist": dj.get("artist"), "genre": dj.get("genre"),
            "guitar_types": sorted(set(gtypes)), "guitar_tracks": gtypes, "n_guitar_files": len(guitar_ids),
            "backing_stems": stems_used, "has_bleed": bleed, "missing_files": missing, "split": split_of(tid)}
    if not guitar_ids:
        meta.update(status="skipped", reason="no guitar stem")
        mf.parent.mkdir(parents=True, exist_ok=True)
        mf.write_text(json.dumps(meta, indent=1))
        return meta
    sr0 = None
    acc = {"g": None, "b": None}

    def add(key, x):
        if acc[key] is None:
            acc[key] = x.copy()
        else:
            n = max(len(acc[key]), len(x))
            if len(acc[key]) < n:
                acc[key] = np.pad(acc[key], (0, n - len(acc[key])))
            acc[key][: len(x)] += x

    for key, ids in (("g", guitar_ids), ("b", backing_ids)):
        for fid in ids:
            data = z.read(info["files"][fid]["member"])
            x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            del data
            if sr0 is None:
                sr0 = sr
            if sr != sr0:
                x = soxr.resample(x, sr, sr0)
            add(key, x.mean(axis=1))
            del x
    n = max(len(acc["g"]), len(acc["b"]) if acc["b"] is not None else 0)
    g = np.pad(acc["g"], (0, n - len(acc["g"])))
    b = np.pad(acc["b"], (0, n - len(acc["b"]))) if acc["b"] is not None else np.zeros(n, np.float32)
    g = soxr.resample(g, sr0, SR).astype(np.float32)
    b = soxr.resample(b, sr0, SR).astype(np.float32)
    dur = len(g) / SR
    act, _ = activity(g)
    active_s = float(act.sum() * FRAME_S)
    nf = int(FRAME_S * SR)
    ga = g[: len(act) * nf].reshape(len(act), nf)[act] if act.any() else np.zeros((0, nf))
    ba = b[: len(act) * nf].reshape(len(act), nf)[act] if act.any() else np.zeros((0, nf))
    g_rms = float(np.sqrt(np.mean(ga.astype(np.float64) ** 2))) if ga.size else 0.0
    b_rms_on_g = float(np.sqrt(np.mean(ba.astype(np.float64) ** 2))) if ba.size else 0.0
    b_rms = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
    meta.update(duration_s=round(dur, 3), source_sr=sr0, active_s=round(active_s, 1),
                active_frac=round(active_s / max(dur, 1e-9), 3), active=regions(act),
                guitar_rms_dbfs=round(db(g_rms), 2), backing_rms_dbfs=round(db(b_rms), 2),
                natural_g2b_db=round(db(g_rms) - db(b_rms_on_g), 2) if b_rms_on_g > 0 else None,
                guitar_peak=round(float(np.max(np.abs(g))), 4), backing_peak=round(float(np.max(np.abs(b))), 4))
    if active_s < MIN_ACTIVE_S:
        meta.update(status="skipped", reason=f"near-silent guitar ({active_s:.1f} s active < {MIN_ACTIVE_S} s)")
    else:
        gg = min(1.0, 0.99 / max(meta["guitar_peak"], 1e-9))
        gb = min(1.0, 0.99 / max(meta["backing_peak"], 1e-9))
        for sub, x, gain in (("audio", g, gg), ("backing", b, gb)):
            f = out / sub / f"{tid}.flac"
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.stem + ".tmp.flac")
            sf.write(tmp, to_int16(x * gain), SR, subtype="PCM_16", format="FLAC")
            os.replace(tmp, f)
        meta.update(status="ok", guitar_gain=round(gg, 5), backing_gain=round(gb, 5))
    meta["audio_s_elapsed"] = round(time.time() - t0, 1)
    mf.parent.mkdir(parents=True, exist_ok=True)
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, mf)
    return meta


def stage_audio(zpath: Path, out: Path, workers: int, limit: int | None):
    tracks = index_zip(zpath)
    log(f"zip index: {len(tracks)} tracks")
    todo = sorted(t for t in tracks if tracks[t]["data_json"])
    if limit:
        todo = todo[:limit]
    pending = [t for t in todo if not (out / "meta" / f"{t}.json").exists()]
    log(f"audio: {len(todo) - len(pending)} done, {len(pending)} to do, {workers} workers")
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_track, str(zpath), t, tracks[t], str(out)): t for t in pending}
        for f in as_completed(futs):
            t = futs[f]
            try:
                m = f.result()
                done += 1
                log(f"[{done}/{len(pending)}] {t} {m['status']} {m.get('reason', '')} "
                    f"dur {m.get('duration_s')} active {m.get('active_s')} g {m.get('guitar_rms_dbfs')} dBFS "
                    f"({m.get('audio_s_elapsed')} s)")
            except Exception as e:  # report, keep going; the track is retried on the next run
                log(f"FAILED {t}: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- teacher stage
class Teacher:
    """The gta-arrange KongDetector (preset sep_v2_s0) without its caches: same chunked inference, tuning
    normalisation and decode (src/tutortab/transcribe.py in gta-arrange)."""

    def __init__(self, device=None):
        import torch
        from tutortab.cloud_ft import kong as KM
        from tutortab.cloud_ft import score as SC
        self.torch, self.KM, self.SC = torch, KM, SC
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ck = torch.load(ROOT / TEACHER["checkpoint"], map_location="cpu", weights_only=False)
        m = KM.KongNoteModel()
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        self.m = m.to(self.dev).eval()
        self.ks = KM.key_range(*TEACHER["midi_range"])
        h = hashlib.sha256()
        with open(ROOT / TEACHER["checkpoint"], "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.sha = h.hexdigest()

    def tuning(self, x, active):
        """librosa tuning estimate (semitones) on up to 45 s of guitar-active audio; shift applied if .12..48."""
        import librosa
        segs, tot = [], 0
        for a, b in active:
            s = x[int(a * SR): int(b * SR)]
            segs.append(s)
            tot += len(s)
            if tot >= 45 * SR:
                break
        y = np.concatenate(segs)[: 45 * SR] if segs else x[: 45 * SR]
        if len(y) < SR:
            return 0.0, False
        t = float(librosa.estimate_tuning(y=y, sr=SR))
        return t, 0.12 <= abs(t) <= 0.48

    def probs(self, x):
        KM, torch, ks = self.KM, self.torch, self.ks
        T_ = len(x) // KM.HOP + 1
        cf, of = int(10.0 * KM.FPS), int(1.0 * KM.FPS)
        step = cf - 2 * of
        P = ks.stop - ks.start
        on_out = np.zeros((T_, P), np.float32)
        fr_out = np.zeros((T_, P), np.float32)
        starts = list(range(0, max(1, T_ - 2 * of), step)) or [0]
        n = (cf - 1) * KM.HOP
        clips = []
        for s in starts:
            a0 = (s - of) * KM.HOP
            seg = np.zeros(n, np.float32)
            lo, hi = max(0, a0), min(len(x), a0 + n)
            if hi > lo:
                seg[lo - a0: hi - a0] = x[lo:hi]
            clips.append((s, seg))
        with torch.no_grad():
            for i in range(0, len(clips), 8):
                grp = clips[i: i + 8]
                o = self.m(torch.from_numpy(np.stack([g[1] for g in grp])).to(self.dev))
                on_b = torch.sigmoid(o["onset"][..., ks].float()).cpu().numpy()
                fr_b = torch.sigmoid(o["frame"][..., ks].float()).cpu().numpy()
                for j, (s, _) in enumerate(grp):
                    lo, hi = s, min(T_, s + step)
                    if hi > lo:
                        on_out[lo:hi] = on_b[j][of: of + hi - lo]
                        fr_out[lo:hi] = fr_b[j][of: of + hi - lo]
        return on_out, fr_out

    def notes(self, x, active):
        t_st, shift = self.tuning(x, active) if TEACHER["tuning_normalize"] else (0.0, False)
        if shift:
            import librosa
            x = librosa.effects.pitch_shift(x, sr=SR, n_steps=-t_st).astype(np.float32)
        on, fr = self.probs(x)
        raw = self.SC.decode(on, fr, TEACHER["onset_thr"], TEACHER["frame_thr"], self.KM.FPS, TEACHER["midi_range"][0])
        return raw, {"tuning_st": round(t_st, 3), "tuning_shifted": bool(shift)}


def write_labels(f: Path, notes):
    t = np.array([n["t"] for n in notes], np.float64)
    dur = np.array([n["dur"] for n in notes], np.float32)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, t=t, t_ref=t.copy(), pitch=np.array([n["pitch"] for n in notes], np.int16),
                        dur=dur, dur_cap=np.minimum(dur, TEACHER["max_dur_s"]).astype(np.float32),
                        tol_s=np.zeros(len(notes), np.float32), ignore=np.zeros(len(notes), bool),
                        conf=np.array([n.get("velocity", 64) / 127.0 for n in notes], np.float32))
    os.replace(tmp, f)


def label_stats(notes, meta) -> dict:
    d = np.array([n["dur"] for n in notes], float)
    act = [[a, b] for a, b in meta.get("active", [])]
    in_act = sum(1 for n in notes if any(a <= n["t"] < b for a, b in act))
    act_s = sum(b - a for a, b in act) or 1e-9
    ts = sorted(n["t"] for n in notes if any(a <= n["t"] < b for a, b in act))
    attacks = sum(1 for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > 0.03)
    return {"n_notes": len(notes), "attacks_per_active_s": round(attacks / act_s, 3), "notes_per_s": round(len(notes) / max(meta["duration_s"], 1e-9), 3),
            "notes_per_active_s": round(in_act / act_s, 3),
            "frac_notes_outside_active": round(1 - in_act / max(1, len(notes)), 3),
            "median_dur_s": round(float(np.median(d)), 4) if len(d) else None,
            "p90_dur_s": round(float(np.percentile(d, 90)), 4) if len(d) else None,
            "frac_dur_le_20ms": round(float(np.mean(d <= 0.02)), 3) if len(d) else None,
            "pitch_median": int(np.median([n["pitch"] for n in notes])) if notes else None}


def stage_teacher(out: Path, device=None):
    import soundfile as sf
    metas = sorted((out / "meta").glob("*.json"))
    ok = [json.loads(m.read_text()) for m in metas]
    ok = [m for m in ok if m["status"] == "ok"]
    pending = [m for m in ok if not (out / "labels" / f"{m['id']}.npz").exists()
               or not (out / "teacher" / f"{m['id']}.json").exists()]
    log(f"teacher: {len(ok) - len(pending)} done, {len(pending)} to do")
    if not pending:
        return
    T = Teacher(device)
    log(f"teacher {TEACHER['preset']} on {T.dev}, weights sha256 {T.sha[:16]}")
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "teacher").mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(pending):
        t0 = time.time()
        x, sr = sf.read(out / "audio" / f"{m['id']}.flac", dtype="float32")
        assert sr == SR
        notes, tinfo = T.notes(x, m.get("active", []))
        write_labels(out / "labels" / f"{m['id']}.npz", notes)
        st = {**label_stats(notes, m), **tinfo, "teacher_s": round(time.time() - t0, 1)}
        (out / "teacher" / f"{m['id']}.json").write_text(json.dumps(st, indent=1))
        log(f"[{k + 1}/{len(pending)}] {m['id']} notes {st['n_notes']} ({st['notes_per_active_s']}/active s) "
            f"median dur {st['median_dur_s']} tuning {tinfo['tuning_st']} ({st['teacher_s']} s)")


# --------------------------------------------------------------------------- finish
MANIFEST_COLS = ["track_id", "split", "status", "train_ok", "dur_ok", "flags", "reason", "artist", "song", "genre",
                 "duration_s", "active_s", "active_frac", "guitar_types", "n_guitar_files", "has_bleed",
                 "guitar_rms_dbfs", "backing_rms_dbfs", "natural_g2b_db", "n_notes", "notes_per_s",
                 "notes_per_active_s", "attacks_per_active_s", "median_dur_s", "p90_dur_s", "frac_dur_le_20ms",
                 "tuning_st"]


def flags_of(st) -> list[str]:
    f = []
    if st.get("median_dur_s") is not None and st["median_dur_s"] < BROKEN_MEDIAN_DUR_S:
        f.append("teacher_short_notes")
    if st.get("notes_per_active_s", 0) > BROKEN_NOTES_PER_S:
        f.append("teacher_dense")
    if st.get("notes_per_active_s", 0) < 0.2:
        f.append("teacher_sparse")
    return f


def stage_finish(out: Path, results: Path, name: str):
    rows, items = [], []
    for mf in sorted((out / "meta").glob("*.json")):
        m = json.loads(mf.read_text())
        st = {}
        tf = out / "teacher" / f"{m['id']}.json"
        if m["status"] == "ok":
            if not tf.exists():
                raise SystemExit(f"teacher stage incomplete: {m['id']}")
            st = json.loads(tf.read_text())
        fl = flags_of(st) if st else []
        # short median notes = the teacher's frame head collapsed (onsets still agree with the stem's acoustic
        # onsets as often as on long-note tracks, see the summary): kept for onsets, durations not trusted (dur_ok)
        # sparse = almost no notes on audible guitar: training would teach silence on it
        broken = "teacher_sparse" in fl or ("teacher_dense" in fl
                                            and st.get("attacks_per_active_s", 0) > BROKEN_ATTACKS_PER_S)
        train_ok = m["status"] == "ok" and not broken and st.get("n_notes", 0) > 0
        dur_ok = "teacher_short_notes" not in fl
        row = {"track_id": m["id"], "split": m["split"], "status": m["status"], "train_ok": train_ok,
               "dur_ok": dur_ok if m["status"] == "ok" else None,
               "flags": ";".join(fl), "reason": m.get("reason", ""), "artist": m.get("artist"), "song": m.get("song"),
               "genre": m.get("genre"), "guitar_types": ";".join(m.get("guitar_types", [])),
               **{k: m.get(k) for k in ("duration_s", "active_s", "active_frac", "n_guitar_files", "has_bleed",
                                        "guitar_rms_dbfs", "backing_rms_dbfs", "natural_g2b_db")},
               **{k: st.get(k) for k in ("n_notes", "notes_per_s", "notes_per_active_s", "attacks_per_active_s", "median_dur_s",
                                         "p90_dur_s", "frac_dur_le_20ms", "tuning_st")}}
        rows.append(row)
        if m["status"] == "ok":
            d = m["duration_s"]
            items.append({"id": m["id"], "kind": "moises", "split": m["split"], "audio": f"audio/{m['id']}.flac",
                          "backing": f"backing/{m['id']}.flac", "duration_s": d, "segments": [[0.0, d, 0]],
                          "spans": [[0.0, d]], "active": m["active"], "active_s": m["active_s"],
                          "n_notes": st["n_notes"], "guitar_types": m["guitar_types"],
                          "natural_g2b_db": m.get("natural_g2b_db"), "guitar_gain": m["guitar_gain"],
                          "backing_gain": m["backing_gain"], "flags": fl, "train_ok": train_ok,
                          "dur_ok": dur_ok})
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    for dest in (out, results):
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / f"{name}-manifest.csv" if dest == results else dest / "manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
            w.writeheader()
            w.writerows(rows)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    ok = [r for r in rows if r["status"] == "ok"]
    use = [r for r in ok if r["train_ok"]]
    hours = lambda rs: round(sum(r["duration_s"] for r in rs) / 3600, 2)
    def dist(key, rs):
        v = np.array([r[key] for r in rs if r.get(key) is not None], float)
        if not len(v):
            return {}
        return {q: round(float(np.percentile(v, p)), 4) for q, p in
                (("min", 0), ("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("max", 100))}
    from collections import Counter
    summary = {
        "name": name, "created": time.strftime("%Y-%m-%d %H:%M"), "teacher": TEACHER,
        "split_rule": f"int(sha1(track_id)[:8], 16) % {DEV_MOD} == 0 -> dev",
        "thresholds": {"activity_frame_s": FRAME_S, "active_abs_dbfs": ACT_ABS_DB, "active_rel_db": ACT_REL_DB,
                       "min_active_s": MIN_ACTIVE_S, "broken_median_dur_s": BROKEN_MEDIAN_DUR_S,
                       "broken_notes_per_active_s": BROKEN_NOTES_PER_S,
                       "broken_attacks_per_active_s": BROKEN_ATTACKS_PER_S, "sparse_notes_per_active_s": 0.2},
        "counts": {"tracks_in_zip": len(rows), "with_guitar_ok": len(ok),
                   "skipped": dict(Counter(r["reason"].split(" (")[0] for r in rows if r["status"] != "ok")),
                   "flagged": dict(Counter(f for r in ok for f in r["flags"].split(";") if f)),
                   "teacher_broken": sum(1 for r in ok if not r["train_ok"]),
                   "dur_not_ok": sum(1 for r in ok if not r["dur_ok"]),
                   "usable_train_dur_ok": sum(1 for r in ok if r["train_ok"] and r["dur_ok"] and r["split"] == "train"),
                   "usable": len(use), "usable_train": sum(r["split"] == "train" for r in use),
                   "usable_dev": sum(r["split"] == "dev" for r in use),
                   "ok_train": sum(r["split"] == "train" for r in ok), "ok_dev": sum(r["split"] == "dev" for r in ok),
                   "hours_ok": hours(ok), "hours_usable_train": hours([r for r in use if r["split"] == "train"]),
                   "hours_usable_dev": hours([r for r in use if r["split"] == "dev"]),
                   "guitar_active_hours_usable": round(sum(r["active_s"] for r in use) / 3600, 2),
                   "pseudo_notes_usable": int(sum(r["n_notes"] for r in use))},
        "guitar_types": dict(Counter(t for r in ok for t in r["guitar_types"].split(";") if t)),
        "dist": {k: dist(k, ok) for k in ("notes_per_active_s", "attacks_per_active_s", "median_dur_s", "frac_dur_le_20ms",
                                         "guitar_rms_dbfs", "natural_g2b_db", "duration_s")},
        "pack_bytes": size,
        "dev_ids": sorted(r["track_id"] for r in ok if r["split"] == "dev"),
    }
    (out / "pack.json").write_text(json.dumps({"name": name, "version": 1, "sr": SR, "format": "flac pcm16 mono",
                                               "source": "MoisesDB v0.1 (CC BY-NC-SA 4.0; not redistributable)",
                                               "source_commit": git_head(), **summary}, indent=1))
    (results / f"{name}-summary.json").write_text(json.dumps(summary, indent=1))
    write_md(results / f"{name}.md", summary, rows)
    log(json.dumps(summary["counts"], indent=1))
    log(f"pack size {size / 1e9:.2f} GB")


def git_head():
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return None


def write_md(f: Path, s: dict, rows):
    c = s["counts"]
    L = [f"# MoisesDB real-band pack `{s['name']}` ({s['created']})", "",
         "Guitar-only and backing audio from MoisesDB v0.1 (240 multitrack songs, CC BY-NC-SA 4.0, not "
         "redistributable; the pack is local only, under `outputs/packs/`, gitignored), pseudo-labelled by the "
         f"solo-path Kong teacher `{s['teacher']['preset']}` (onset {s['teacher']['onset_thr']}, frame "
         f"{s['teacher']['frame_thr']}, MIDI {s['teacher']['midi_range'][0]}-{s['teacher']['midi_range'][1]}, tuning "
         "normalised) run on the isolated guitar sum. Training input = guitar + same-song backing at a random level; "
         "targets = the clean-stem pseudo-labels. Built by `scripts/moises_pack.py`.", "",
         "## Counts", "",
         f"| | tracks |", "|---|---|",
         f"| in archive | {c['tracks_in_zip']} |",
         *[f"| skipped: {k} | {v} |" for k, v in c["skipped"].items()],
         f"| with usable guitar audio | {c['with_guitar_ok']} ({c['hours_ok']} h) |",
         f"| teacher-broken (excluded from training, `train_ok=false`) | {c['teacher_broken']} |",
         f"| short-note teacher output (kept for onsets, durations dropped, `dur_ok=false`) | {c['dur_not_ok']} |",
         f"| **usable train** | **{c['usable_train']}** ({c['hours_usable_train']} h) |",
         f"| usable train with trusted durations (`dur_ok`) | {c['usable_train_dur_ok']} |",
         f"| usable dev (held out, never trained on) | {c['usable_dev']} ({c['hours_usable_dev']} h) |",
         "", f"Guitar-active time in usable tracks: {c['guitar_active_hours_usable']} h; pseudo-notes: "
         f"{c['pseudo_notes_usable']:,}. Split: {s['split_rule']} (all {c['ok_train']} train / {c['ok_dev']} dev "
         "tracks with audio, before the teacher filter). Pack size on disk: "
         f"{s['pack_bytes'] / 1e9:.2f} GB.", "",
         "Flags among tracks with audio: " + (", ".join(f"`{k}` {v}" for k, v in c["flagged"].items()) or "none") +
         f". `teacher_short_notes`: median note < {s['thresholds']['broken_median_dur_s'] * 1000:.0f} ms; "
         f"`teacher_dense`: > {s['thresholds']['broken_notes_per_active_s']:g} notes per guitar-active second. "
         "`teacher_short_notes` tracks are kept for their onsets with durations dropped (`dur_ok=false`; the "
         "trainer's default `--moises-frame-mode auto` trains them like lesson labels: 50 ms frame positives, ring "
         "masked, no offsets; `--moises-skip-short` drops them). Excluded from training (`train_ok=false`): "
         f"`teacher_dense` tracks that also have > {s['thresholds']['broken_attacks_per_active_s']:g} distinct attacks (onsets merged "
         "within 30 ms) per active second (dense tracks with fewer attacks are chord-heavy, not broken, and are "
         "kept), and `teacher_sparse` tracks (< 0.2 notes per active second on audible guitar).", "",
         "## Guitar stem types (tracks with audio)", "",
         ", ".join(f"{k} {v}" for k, v in sorted(s["guitar_types"].items(), key=lambda kv: -kv[1])), "",
         "## Pseudo-label sanity (tracks with audio)", "",
         "| stat | min | p10 | p25 | median | p75 | p90 | max |", "|---|---|---|---|---|---|---|---|"]
    for k, d in s["dist"].items():
        if d:
            L.append(f"| {k} | " + " | ".join(str(d[q]) for q in ("min", "p10", "p25", "median", "p75", "p90", "max"))
                     + " |")
    # by guitar type
    L += ["", "By guitar type (tracks containing it):", "", "| type | tracks | median notes/active s | median of median dur (s) | broken |",
          "|---|---|---|---|---|"]
    ok = [r for r in rows if r["status"] == "ok"]
    types = sorted({t for r in ok for t in r["guitar_types"].split(";") if t})
    for t in types:
        rs = [r for r in ok if t in r["guitar_types"].split(";")]
        L.append(f"| {t} | {len(rs)} | {np.median([r['notes_per_active_s'] for r in rs]):.2f} | "
                 f"{np.median([r['median_dur_s'] for r in rs if r['median_dur_s'] is not None]):.3f} | "
                 f"{sum(not r['train_ok'] for r in rs)} |")
    bad = [r for r in ok if r["flags"]]
    if bad:
        L += ["", "## Flagged tracks", "", "| track | split | types | notes/active s | median dur | flags |",
              "|---|---|---|---|---|---|"]
        for r in sorted(bad, key=lambda r: r["flags"]):
            L.append(f"| {r['track_id'][:8]} | {r['split']} | {r['guitar_types']} | {r['notes_per_active_s']} | "
                     f"{r['median_dur_s']} | {r['flags']} |")
    L += ["", "## Use in training", "",
          f"Upload `outputs/packs/tutortab_pack_{s['name']}.tar` to `My Drive/TutorTab/` next to the main pack, set "
          f"`MOISES_PACK = \"{s['name']}\"` in the notebook's settings cell (it unpacks the tar, overlays the pack's "
          "`code/` and appends `--moises-pack`), and add the share to `EXTRA_ARGS`, e.g. `--p-moises 0.2`.", "",
          f"Command line equivalent: `--moises-pack /content/tutortab_pack_{s['name']} --p-moises 0.2` "
          "(optional: `--moises-lo-db -14 --moises-hi-db 4 --moises-p-solo 0.1 --moises-p-active 0.9 "
          "--moises-frame-mode auto`, the defaults; the natural guitar-to-backing level above has median -8 dB).",
          "",
          "See `docs/COLAB.md` (MoisesDB section). Only `split=train`, `train_ok=true` tracks are sampled.", ""]
    f.write_text("\n".join(L))


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_pack(out: Path, name: str, tar: bool):
    import shutil
    import tarfile
    if not (out / "items.jsonl").exists():
        raise SystemExit("run the finish stage first")
    cd = out / "code" / "tutortab" / "cloud_ft"
    cd.mkdir(parents=True, exist_ok=True)
    for f in sorted((ROOT / "src" / "tutortab" / "cloud_ft").glob("*.py")):
        shutil.copy2(f, cd / f.name)
    (out / "code" / "tutortab" / "__init__.py").write_text('"""TutorTab (pack copy: cloud_ft only)."""\n')
    (out / "README.md").write_text(
        f"# {name}: MoisesDB real-band pack (private)\n\nMoisesDB v0.1 stems (CC BY-NC-SA 4.0, Moises Systems): "
        "research use only, not redistributable. Keep in your own Drive, never share, delete after the experiment.\n"
        "Built by gta-cloud scripts/moises_pack.py; see pack.json.\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json" and ".tmp" not in p.name)
    man = {"name": name, "files": {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256_of(p)}
                                   for p in files}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    size = sum(v["bytes"] for v in man["files"].values())
    log(f"pack dir {out}: {len(files)} files, {size / 1e9:.2f} GB")
    if tar:
        tf = out.parent / f"tutortab_pack_{name}.tar"
        tmp = tf.with_suffix(".tar.tmp")
        with tarfile.open(tmp, "w") as t:
            for p in files + [out / "manifest.json"]:
                t.add(p, arcname=f"tutortab_pack_{name}/{p.relative_to(out)}")
        os.replace(tmp, tf)
        (tf.parent / (tf.name + ".sha256")).write_text(f"{sha256_of(tf)}  {tf.name}\n")
        log(f"tar {tf}: {tf.stat().st_size / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("audio", "teacher", "finish", "pack", "all"))
    ap.add_argument("--tar", action="store_true", help="pack stage: also write the upload tar")
    ap.add_argument("--zip", default=str(ZIP_DEFAULT))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N tracks only (smoke test)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out.name
    if a.stage in ("audio", "all"):
        stage_audio(Path(a.zip), out, a.workers, a.limit)
    if a.stage in ("teacher", "all"):
        stage_teacher(out, a.device)
    if a.stage in ("finish", "all"):
        stage_finish(out, Path(a.results), name)
    if a.stage in ("pack", "all"):
        stage_pack(out, name, a.tar)


if __name__ == "__main__":
    main()
