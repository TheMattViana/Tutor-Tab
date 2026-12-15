"""Build the Colab data pack: training + dev audio and labels for fine-tuning a pretrained transcription model.

    nice -n 15 $P scripts/cloud_pack.py --name mix_v1 [--tar]                       # mix audio (raw lessons)
    nice -n 15 $P scripts/cloud_pack.py --name sep_v1 --input-audio ../gta-sep/outputs/cache/sep/go \
        --input-pattern '{key}.npy' --no-backing --tar             # separated guitar_plus_other, lessons + GuitarSet
    $P scripts/cloud_pack.py --name tiny --limit-train 2 --limit-dev 1 --limit-gs 2 --no-backing   # local test

Data = exactly the laptop's training set for condition r6_cleanAB_big25_lab3 (env9.sh: frozen label snapshot
snap_c594735, time_fix_r9.json = label audit v3 timing, grade A + B train videos, GuitarSet players 00-03) and the dev
set scored by scripts/listen_eval_v2.py --split dev (GuitarSet player 04 + the frozen dev lessons). Test-side videos,
held-out test channels and Layla (Q_L-0Ryhmic) are refused: the script stops if any would enter the pack.
Labels and items are read from the source worktree (--source-root, default ../gta-mix) read-only.

Audio: 16 kHz mono 16-bit FLAC; for lessons only the labelled windows (spans +- --pad s) are stored, concatenated
(item `segments` map them back to video time). The pack holds creators' media and labels: it is PRIVATE. It is written
to outputs/cloud_pack/ (gitignored) and goes only to the owner's own Google Drive.
Resumable: finished items are listed in items.partial.jsonl and skipped on a rerun.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent
SR = 16000
ENV9 = {   # outputs/cache/runlogs/env9.sh of claude/band-mix (label round v3)
    "LISTEN_ITEMS": "items_r7", "LISTEN_SPLIT": "v2",
    "LISTEN_SNAPSHOT": "outputs/cache/listening/snap_c594735",
    "LISTEN_LABEL_FIX": "outputs/cache/listening/label_fix_r4b.csv",
    "LISTEN_READER_SHIFT": "1", "LISTEN_EVAL_IDS": "outputs/cache/listening/r4b_ids.json", "LISTEN_USABLE_STRICT": "1",
    "LISTEN_TIME_FIX": "outputs/cache/listening/time_fix_r9.json", "LISTEN_SCORE_OFFSET": "fixed",
    "LISTEN_CACHE_TAG": "lab3",
}
FORBIDDEN = {"Q_L-0Ryhmic"}
PRIVATE_NOTE = """PRIVATE DATA: NOT FOR SHARING OR PUBLICATION

This pack contains audio excerpts from YouTube guitar lessons and tab-derived note labels made from the creators'
lessons. It exists only so its owner can train a model in their own Google Colab session. Upload it to your own Google
Drive only. Do not share the file or the Drive folder, do not make it public, and do not redistribute any part of it.
Delete it when the experiment is over. GuitarSet (CC BY 4.0) is included with attribution, see GUITARSET_ATTRIBUTION.txt.
"""
GS_ATTR = """GuitarSet (included under audio/ and labels/ as the items whose kind is "guitarset", players 00-04 only)

Q. Xi, R. M. Bittner, J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for Guitar Transcription",
in Proc. 19th International Society for Music Information Retrieval Conference (ISMIR), Paris, France, 2018.
Dataset: https://zenodo.org/records/3371780 (licence: Creative Commons Attribution 4.0 International).
Changes: mono-mic recordings resampled to 16 kHz mono 16-bit FLAC; note annotations converted to onset/offset/pitch
arrays. Player 05 (our test player) is not included.
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup(source_root: Path):
    for k, v in ENV9.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("PYTHONPATH", "src")
    os.chdir(source_root)
    sys.path[:0] = [str(source_root / "src"), str(source_root / "scripts")]
    import train_listen as TL  # noqa: E402
    import listen_eval_v2 as EV  # noqa: E402
    from tutortab import listen_data as ld  # noqa: E402
    return TL, EV, ld


def collect(TL, EV, ld, cond: str):
    """(train lessons, train GuitarSet, dev GuitarSet, dev lessons, band-mix train sources, grade_of) as the laptop uses them."""
    c = dict(TL.CONDS[cond])
    bmix = c.pop("bandmix", None)
    c.pop("sep_input", None)
    TL.CONDS["_cloud_pack"] = c
    smp = TL.CropSampler("_cloud_pack", 0)
    gs_dev, sc_dev = EV.split_items("dev")
    srcs = []
    if bmix:
        from tutortab import bandmix as bm
        srcs = bm.resolve_sources(bmix.get("sources") or [str(bm.SOURCES_V1)])
        bm.check_sources(srcs, {v for v, s in ld.sides_v2().items() if s == "test"})
        srcs = [s for s in srcs if s["side"] == "train"]
    grade_of = getattr(smp, "_grade_of", None)
    return smp.sc, smp.gs, gs_dev, sc_dev, srcs, grade_of


def check_exclusions(TL, ld, lesson_items, split_files):
    """Stop if any lesson is test-side, from a held-out test channel, or Layla."""
    reg = TL.registry()
    held, test_ids = set(), set()
    for f in split_files:
        j = json.loads(Path(f).read_text())
        held |= set(j.get("unseen_channels_test", []))
        test_ids |= {v for v, d in j["videos"].items() if d.get("side") == "test"}
    bad = []
    for it in lesson_items:
        v = it["id"]
        ch = reg.get(v, {}).get("channel", "")
        if v in FORBIDDEN or v in test_ids or ch in held:
            bad.append((v, ch))
    if bad:
        raise SystemExit(f"refusing: {len(bad)} test-side / held-out / forbidden items would enter the pack: {bad[:10]}")
    return sorted(held), len(test_ids)


def load_audio(ld, it, input_audio, pattern):
    """float32 16 kHz mono audio of an item: --input-audio override (lessons) or the laptop's decoded cache, else
    ffmpeg from the original file (nothing is written to the source worktree)."""
    key = ("gs_" if it["kind"] == "guitarset" else "yt_") + it["id"]
    # a pattern with {key} (gs_<id> / yt_<id>, the listen_data cache key) also replaces GuitarSet audio; .npy files
    # are taken as 16 kHz mono (the gta-sep cache: <LISTEN_SEP_DIR>/<key>.npy, float16 guitar_plus_other)
    if input_audio and (it["kind"] != "guitarset" or "{key}" in pattern):
        hits = sorted(glob.glob(str(Path(input_audio) / pattern.format(id=it["id"], key=key))))
        if not hits:
            return None
        if hits[0].endswith(".npy"):
            return np.load(hits[0]).astype(np.float32)
        return ld.decode(Path(hits[0]))
    f = ld.CACHE / "audio" / f"{key}.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    return ld.decode(Path(it["audio_src"]))


def to_int16(x):
    return (np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16)


def write_item(out: Path, it, x, notes, split, rec_extra, pad, TL):
    import soundfile as sf
    dur = len(x) / SR
    if it["kind"] == "guitarset":
        wins = [[0.0, dur]]
    else:
        wins = TL.merged_windows(it["spans"], pad, dur)
    parts, segs, off = [], [], 0
    for a, b in wins:
        s0, s1 = int(round(a * SR)), int(round(a * SR)) + int(round((b - a) * SR))
        seg = x[s0:min(s1, len(x))]
        segs.append([round(a, 4), round(a + len(seg) / SR, 4), off])
        parts.append(seg)
        off += len(seg)
    audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    af = out / "audio" / f"{it['id']}.flac"
    tmp = af.with_name(af.stem + ".tmp.flac")
    sf.write(tmp, to_int16(audio), SR, subtype="PCM_16", format="FLAC")
    os.replace(tmp, af)
    lf = out / "labels" / f"{it['id']}.npz"
    np.savez_compressed(lf.with_name(lf.stem + ".tmp.npz"),
                        t=np.array([n["t"] for n in notes], np.float64),
                        t_ref=np.array([n["t_ref"] for n in notes], np.float64),
                        pitch=np.array([n["pitch"] for n in notes], np.int16),
                        dur=np.array([np.nan if n.get("dur") is None else n["dur"] for n in notes], np.float32),
                        tol_s=np.array([n.get("tol_s", 0.0) for n in notes], np.float32),
                        ignore=np.array([bool(n.get("ignore")) for n in notes], bool))
    os.replace(lf.with_name(lf.stem + ".tmp.npz"), lf)
    spans = [[round(a, 4), round(b, 4)] for a, b in it["spans"]]
    return {"id": it["id"], "kind": "guitarset" if it["kind"] == "guitarset" else "lesson", "split": split,
            "audio": f"audio/{it['id']}.flac", "duration_s": round(dur, 3), "segments": segs, "spans": spans,
            "n_notes": len(notes), "stored_s": round(off / SR, 2), **rec_extra}


def item_notes(it, ld):
    """Labels in pack form. Lessons: times after the v3 time fix (train t, reference t_label), audio-tuning pitch,
    onset tolerance as the laptop (GZ2H per-label tol; refined 1 frame; else 3 frames, 16 ms frames)."""
    fr = ld.HOP / ld.SR
    out = []
    if it["kind"] == "guitarset":
        for n in (it.get("ref_notes") or it["notes"]):
            out.append({"t": n["t"], "t_ref": n["t"], "pitch": n["pitch"], "dur": n.get("dur"), "tol_s": 1 * fr})
        return out
    for n in it["notes"]:
        tol = n["tol"] if n.get("tol") is not None else (1 if n.get("refined") else 3)
        out.append({"t": n["t"], "t_ref": n.get("t_label", n["t"]), "pitch": n["pitch"], "dur": None,
                    "tol_s": tol * fr, "ignore": bool(n.get("ignore"))})
    return out


def write_backing(out: Path, srcs, log_every=10):
    import soundfile as sf
    from tutortab import bandmix as bm
    done = []
    for k, s in enumerate(srcs):
        meta = bm.prep_source(s)
        d = bm.CACHE / "backing" / s["id"]
        stems = {st: np.load(d / f"{st}.npy").astype(np.float32) for st in meta["stems"]}
        n = min(len(v) for v in stems.values())
        pk = max(float(np.max(np.abs(v[:n]))) for v in stems.values())
        scale = min(1.0, 0.99 / max(pk, 1e-9))
        od = out / "backing" / s["id"]
        od.mkdir(parents=True, exist_ok=True)
        for st, v in stems.items():
            f = od / f"{st}.flac"
            if not f.exists():
                sf.write(od / f"{st}.tmp.flac", to_int16(v[:n] * scale), SR, subtype="PCM_16", format="FLAC")
                os.replace(od / f"{st}.tmp.flac", f)
        done.append({"id": s["id"], "side": "train", "stems": sorted(stems), "duration_s": round(n / SR, 3),
                     "rms": float(meta["rms"]) * scale, "scale": scale})
        if (k + 1) % log_every == 0:
            log(f"backing {k + 1}/{len(srcs)}")
    (out / "backing" / "backing.json").write_text(json.dumps({"stems": list(bm.STEMS), "sources": done}, indent=1))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--source-root", default=str(GH / "gta-mix"))
    ap.add_argument("--cond", default="r6_cleanAB_big25_lab3")
    ap.add_argument("--out-root", default=str(HERE / "outputs/cloud_pack"))
    ap.add_argument("--input-audio", help="directory of replacement lesson audio (e.g. a separated-guitar cache)")
    ap.add_argument("--input-pattern", default="{id}.*",
                    help="glob under --input-audio, {id} = video id; {key} = gs_/yt_ cache key (then GuitarSet too)")
    ap.add_argument("--pad", type=float, default=6.0, help="seconds kept around the labelled spans")
    ap.add_argument("--no-backing", action="store_true")
    ap.add_argument("--sep-bank", help="optional pre-separated band-mix bank dir (containing go.npy and meta.jsonl)")
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-dev", type=int)
    ap.add_argument("--limit-gs", type=int, help="GuitarSet files per split (train, dev)")
    ap.add_argument("--split-files", default=str(GH / "gta-data/data/eval/split_v2.json"))
    ap.add_argument("--tar", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_root).resolve() / a.name
    input_audio = str(Path(a.input_audio).resolve()) if a.input_audio else None
    TL, EV, ld = setup(Path(a.source_root).resolve())
    for sub in ("audio", "labels", "code/tutortab/cloud_ft"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tr_les, tr_gs, dv_gs, dv_les, srcs, grade_of = collect(TL, EV, ld, a.cond)
    tr_gs = [d for d in tr_gs if d["player"] in ("00", "01", "02", "03")]
    dv_gs = [d for d in dv_gs if d["player"] == "04"]
    if a.limit_train is not None:
        tr_les = tr_les[: a.limit_train]
    if a.limit_dev is not None:
        dv_les = dv_les[: a.limit_dev]
    if a.limit_gs is not None:
        tr_gs, dv_gs = tr_gs[: a.limit_gs], dv_gs[: a.limit_gs]
    snap = ld.snapshot_dir()
    split_files = [f for f in a.split_files.split(",") if f] + ([str(snap / "split_v2.json")] if snap else [])
    held, n_test = check_exclusions(TL, ld, tr_les + dv_les, split_files)
    overlap = {d["id"] for d in tr_les} & {d["id"] for d in dv_les}
    assert not overlap, overlap
    reg = TL.registry()
    tfix = json.loads(Path(os.environ["LISTEN_TIME_FIX"]).read_text())["videos"]
    log(f"pack {a.name}: train lessons {len(tr_les)}, train GuitarSet {len(tr_gs)}, dev GuitarSet {len(dv_gs)}, "
        f"dev lessons {len(dv_les)}, backing {0 if a.no_backing else len(srcs)}; held-out channels refused: {held}")
    part = out / "items.partial.jsonl"
    done = {}
    if part.exists():
        for l in part.read_text().splitlines():
            r = json.loads(l)
            if (out / r["audio"]).exists() and (out / "labels" / f"{r['id']}.npz").exists():
                done[r["id"]] = r
    todo = [(it, "train") for it in tr_les + tr_gs] + [(it, "dev") for it in dv_gs + dv_les]
    skipped = []
    t0 = time.time()
    with open(part, "a") as fh:
        for k, (it, split) in enumerate(todo):
            if it["id"] in done:
                continue
            x = load_audio(ld, it, input_audio, a.input_pattern)
            if x is None:
                skipped.append(it["id"])
                continue
            r = reg.get(it["id"], {})
            extra = ({"channel": "guitarset", "style": "guitarset", "grade": None, "player": it["player"]}
                     if it["kind"] == "guitarset" else
                     {"channel": r.get("channel", it.get("channel")), "style": r.get("style") or "unknown",
                      "grade_registry": r.get("label_grade") or None,
                      "grade_audit": (tfix.get(it["id"]) or {}).get("grade"),
                      # train: the registry grade (or v4_grade for label-audit-v4 conditions); dev: the audit
                      # grade of the time-fix file (what listen_audit_table.py groups by)
                      "grade": ((grade_of(it["id"]) if grade_of else r.get("label_grade")) or None) if split == "train" else (tfix.get(it["id"]) or {}).get("grade")})
            rec = write_item(out, it, x, item_notes(it, ld), split, extra, a.pad, TL)
            done[it["id"]] = rec
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if len(done) % 25 == 0:
                log(f"{len(done)}/{len(todo)} items ({time.time() - t0:.0f} s)")
    if skipped:
        log(f"no input audio for {len(skipped)} items (left out): {skipped[:10]}")
    backing = [] if a.no_backing else write_backing(out, srcs)
    n_sep_bank = 0
    if a.sep_bank:
        sb_src = Path(a.sep_bank).resolve()
        if not (sb_src / "go.npy").exists() or not (sb_src / "meta.jsonl").exists():
            raise SystemExit(f"--sep-bank missing go.npy or meta.jsonl in {sb_src}")
        sb_dst = out / "sep_bank"
        sb_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sb_src / "go.npy", sb_dst / "go.npy")
        shutil.copy2(sb_src / "meta.jsonl", sb_dst / "meta.jsonl")
        n_sep_bank = sum(1 for l in (sb_dst / "meta.jsonl").read_text().splitlines() if l.strip())
        log(f"sep_bank copied: {n_sep_bank} clips from {sb_src}")
    items = [done[it["id"]] for it, _ in todo if it["id"] in done]
    (out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    dev = [r for r in items if r["split"] == "dev"]
    les = [r for r in dev if r["kind"] == "lesson" and r["channel"] != "Lex Guitar Tabs" and r["id"] != "-PWu3Ristmc"]
    gz = lambda r: r["channel"] == "GuitarZero2Hero"  # noqa: E731
    dev_lists = {"guitarset": [r["id"] for r in dev if r["kind"] == "guitarset"],
                 "printed_A": [r["id"] for r in les if not gz(r) and r["grade"] == "A"],
                 "gz2h_A": [r["id"] for r in les if gz(r) and r["grade"] == "A"],
                 "printed_AB": [r["id"] for r in les if not gz(r) and r["grade"] in ("A", "B")],
                 "gz2h_AB": [r["id"] for r in les if gz(r) and r["grade"] in ("A", "B")],
                 "lessons_all": [r["id"] for r in dev if r["kind"] == "lesson"],
                 "left_out_of_groups": [r["id"] for r in dev if r["kind"] == "lesson" and r not in les],
                 "rule": "standing score = mean of printed_A and gz2h_A pooled F1 (+-50 ms, offset 0, precision inside "
                         "labelled spans); laptop version end to end, Colab version detection only"}
    (out / "dev_lists.json").write_text(json.dumps(dev_lists, indent=1))
    src_code = HERE / "src/tutortab/cloud_ft"
    for f in sorted(src_code.glob("*.py")):
        shutil.copy2(f, out / "code/tutortab/cloud_ft" / f.name)
    (out / "code/tutortab/__init__.py").write_text("")
    shutil.copy2(HERE / "notebooks/requirements-colab.txt", out / "code/requirements-colab.txt")
    (out / "README.md").write_text(PRIVATE_NOTE + "\nSee docs/COLAB.md in the TutorTab repo for the steps.\n")
    (out / "GUITARSET_ATTRIBUTION.txt").write_text(GS_ATTR)
    tr = [r for r in items if r["split"] == "train"]
    meta = {"name": a.name, "version": 1, "created": time.strftime("%Y-%m-%d %H:%M"), "sr": SR, "format": "flac pcm16 mono",
            "condition": a.cond, "label_env": ENV9, "source_commit": os.popen("git rev-parse --short HEAD").read().strip(),
            "time_fix_sha256": sha256(Path(os.environ["LISTEN_TIME_FIX"])), "input_audio": input_audio,
            "input_pattern": a.input_pattern if input_audio else None, "pad_s": a.pad,
            "counts": {"train_lessons": sum(r["kind"] == "lesson" for r in tr),
                       "train_guitarset": sum(r["kind"] == "guitarset" for r in tr),
                       "dev_lessons": sum(r["kind"] == "lesson" for r in dev),
                       "dev_guitarset": sum(r["kind"] == "guitarset" for r in dev),
                       "train_notes": sum(r["n_notes"] for r in tr), "backing_sources": len(backing), "sep_bank_clips": n_sep_bank,
                       "train_grades": {g: sum(r.get("grade") == g for r in tr if r["kind"] == "lesson") for g in "ABC"},
                       "stored_hours": round(sum(r["stored_s"] for r in items) / 3600, 2)},
            "held_out_channels_refused": held, "test_ids_refused": n_test, "forbidden": sorted(FORBIDDEN),
            "skipped_no_audio": skipped, "private": True}
    (out / "pack.json").write_text(json.dumps(meta, indent=1))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json" and ".tmp" not in p.name
                   and p.name != "items.partial.jsonl")
    man = {"name": a.name, "files": {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    size = sum(v["bytes"] for v in man["files"].values())
    log(f"pack dir {out}: {len(files)} files, {size / 1e9:.2f} GB; counts {meta['counts']}")
    if a.tar:
        tf = out.parent / f"tutortab_pack_{a.name}.tar"
        tmp = tf.with_suffix(".tar.tmp")
        with tarfile.open(tmp, "w") as t:
            for p in files + [out / "manifest.json"]:
                t.add(p, arcname=f"tutortab_pack_{a.name}/{p.relative_to(out)}")
        os.replace(tmp, tf)
        (tf.parent / (tf.name + ".sha256")).write_text(f"{sha256(tf)}  {tf.name}\n")
        log(f"tar {tf}: {tf.stat().st_size / 1e9:.2f} GB")
    log("PACKDONE")


if __name__ == "__main__":
    main()
