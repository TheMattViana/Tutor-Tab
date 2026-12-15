"""Frozen baseline `r7 + r3` (custom CRNN listening model export r7 @ onset 0.93 / frame 0.2 + playing model r3) on the
held-out test split: one read-only scoring pass, with paired bootstraps vs the four locked Kong systems.

    P="nice -n 10 ../Guitar-Transcript-App/.venv/bin/python"
    $P scripts/final_test_r7_baseline.py --split dev                          # reproduction check (dev only)
    $P scripts/final_test_r7_baseline.py --split test --confirm-final-test    # the one test pass (needs a passing dev run)

Nothing is tuned here. The configuration is the dev-locked one used for the `r7 + r3` dev row
(`scripts/kong_e2e_sweep.py`: R7 = "r6_cleanAB_big25-s0@0.93", `abl:r7@...|rescored` = .5063):
  * detector: gta-mix models/listening/export/r7/best.pt (sha256 655b9237..., identical to
    models/listening/r6_cleanAB_big25-s0/best.pt), inference exactly as gta-mix scripts/listen_stems.py model_notes:
    TL.predict_item (GuitarSet: whole file; lessons: merged label spans +- 3 s), probabilities rounded through float16
    (as the laptop probability cache stores them), listen_model.decode(on, fr, 0.93, 0.2), notes kept inside the
    inference windows, written to / read back from a notes CSV.
  * playing model: listen_e2e.Pool default = gta-model/models/playing_model (r3_p100/d3/s012) with the string CNN
    gta-features/models/string_cnn.pt.
  * scoring: kong_e2e_sweep.Ctx.score_file / summarize / grade_rows, the same as run_final_test.py for r3/r4 systems.

Writes only under outputs/cache/final_test_r7/<split>/ (notes CSVs, string-CNN cache, per-file rows; resumable) and
results/final-test-r7-baseline{,-dev}.json. The laptop caches in gta-mix are only read (decoded audio, if present).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
GH = HERE.parent
CACHE = HERE / "outputs/cache/final_test_r7"
DET = "r7_r3"
ONSET_THR, FRAME_THR = 0.93, 0.2
EXPECTED_DEV = {"standing": 0.5063, "det_mean_A": 0.6087, "guitarset_det": 0.8279, "guitarset_e2e": 0.6475}
DEV_TOL = 0.0006            # "within rounding" (.6472 vs .6475 are both quoted for the GuitarSet e2e)
KONG_SYSTEMS = ("kong_ens_all3_r4", "kong_sep_s0_r4", "kong_sep_v2_s0_r5", "kong_sep_v2_s0s1_r5")
DEV_OUT = HERE / "results/final-test-r7-baseline-dev.json"
TEST_OUT = HERE / "results/final-test-r7-baseline.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audio_readonly(ld, it) -> np.ndarray:
    """TL.audio_of without writing: the laptop's float16 audio cache if present, else a fresh decode rounded through
    float16 (what the cache would hold)."""
    key = ("gs_" if it["kind"] == "guitarset" else "yt_") + it["id"]
    f = ld.CACHE / "audio" / f"{key}.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    return ld.decode(Path(it["audio_src"])).astype(np.float16).astype(np.float32)


def r7_notes(ctx, model, it, dev, notes_dir: Path):
    from tutortab.listen_model import decode, write_notes_csv
    from tutortab.tab_io import notes_from_basic_pitch_csv
    TL, ld = ctx.TL, ctx.ld
    f = notes_dir / f"{it['id']}.csv"
    if not f.exists():
        x = audio_readonly(ld, it)
        orig = TL.audio_of
        TL.audio_of = lambda _it: x          # predict_item reads audio through TL.audio_of
        try:
            on, fr, ws = TL.predict_item(model, it, dev)
        finally:
            TL.audio_of = orig
        on = on.astype(np.float16).astype(np.float32)
        fr = fr.astype(np.float16).astype(np.float32)
        tmp = f.with_suffix(".tmp.csv")
        write_notes_csv(TL.notes_in_windows(decode(on, fr, ONSET_THR, FRAME_THR), ws), tmp)
        tmp.rename(f)
    return notes_from_basic_pitch_csv(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--confirm-final-test", action="store_true",
                    help="REQUIRED with --split test (the one read-only held-out pass).")
    ap.add_argument("--source-root", default=str(GH / "gta-mix"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    if a.split == "test":
        if not a.confirm_final_test:
            raise SystemExit("refusing: --split test needs --confirm-final-test")
        if not DEV_OUT.exists() or not json.loads(DEV_OUT.read_text()).get("reproduced"):
            raise SystemExit(f"refusing: no passing dev reproduction in {DEV_OUT}")

    src = Path(a.source_root).resolve()
    ck = src / "models/listening/export/r7/best.pt"
    thr_json = json.loads((src / "models/listening/export/r7/thresholds.json").read_text())
    assert (thr_json["onset_thr"], thr_json["frame_thr"]) == (ONSET_THR, FRAME_THR), thr_json
    ck_sha = sha256(ck)
    assert ck_sha.startswith("655b9237f6139d89"), ck_sha

    sys.path.insert(0, str(HERE / "scripts"))
    import kong_e2e_sweep as K  # noqa: E402

    ctx = K.Ctx(src)                      # chdir to gta-mix, ENV9; pool = listen_e2e.Pool (r3 playing model)
    E = ctx.E
    pm_dir = Path(ctx.pool.dir).resolve()
    assert ctx.pool.name == "r3_p100/d3/s012", ctx.pool.name
    work = CACHE / a.split
    (work / "notes").mkdir(parents=True, exist_ok=True)
    E.CACHE = work / "e2e"                # fresh string-CNN cache for this script (Pool reads E.CACHE at call time)

    gs, sc = ctx.EV.split_items(a.split)
    items = gs + sc
    assert not any(it["id"] in K.FORBIDDEN for it in items)
    log(f"{a.split}: {len(gs)} GuitarSet + {len(sc)} lessons; r7 {ck} @ {ONSET_THR}/{FRAME_THR}; pm {pm_dir}")

    from tutortab.listen_model import load
    model = load(ck, a.device)[0]
    rows_f = work / "rows.jsonl"
    done = {}
    if rows_f.exists():
        for l in rows_f.read_text().splitlines():
            r = json.loads(l)
            done[r["file"]] = r
    t0 = time.time()
    with open(rows_f, "a") as fh:
        for i, it in enumerate(items):
            if it["id"] in done:
                continue
            notes = r7_notes(ctx, model, it, a.device, work / "notes")
            r = ctx.score_file(it, notes, DET)
            done[it["id"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(items):
                log(f"{i + 1}/{len(items)} ({time.time() - t0:.0f} s)")
    rows = [done[it["id"]] for it in items]
    summ = ctx.summarize(rows)[DET]
    log(f"{a.split} summary: {summ}")

    prov = {"detector_checkpoint": str(ck), "detector_sha256": ck_sha,
            "same_weights_as": str(src / "models/listening/r6_cleanAB_big25-s0/best.pt"),
            "onset_thr": ONSET_THR, "frame_thr": FRAME_THR, "thresholds_json": str(ck.parent / "thresholds.json"),
            "inference_windows": "GuitarSet whole file; lessons merged label spans +- 3 s (TL.predict_item)",
            "scoring_windows": "lesson notes inside label spans +- 3 s (Ctx.score_file), offset fixed 0",
            "playing_model_dir": str(pm_dir), "playing_model_name": ctx.pool.name,
            "string_cnn": str(Path(E.CNN_PATH).resolve()), "source_root": str(src)}
    from cloud_pack import ENV9
    prov["env"] = ENV9

    if a.split == "dev":
        diff = {k: round(summ[k] - v, 4) for k, v in EXPECTED_DEV.items()}
        ok = all(abs(d) <= DEV_TOL for d in diff.values())
        # also compare against the laptop's cached r7 dev notes (read only), file by file
        same, tot = 0, 0
        for it in items:
            lf = ctx.ld.CACHE / "stems" / ctx.ld.tagged("notes") / K.R7 / "mix" / f"{it['id']}.csv"
            if lf.exists():
                tot += 1
                same += lf.read_text() == (work / "notes" / f"{it['id']}.csv").read_text()
        out = {"created": time.strftime("%Y-%m-%d %H:%M"), "split": "dev", "summary": summ, "expected": EXPECTED_DEV,
               "diff": diff, "tolerance": DEV_TOL, "reproduced": ok,
               "notes_csv_identical_to_laptop_cache": {"identical": same, "compared": tot},
               "provenance": prov, "rows": rows}
        DEV_OUT.write_text(json.dumps(out, indent=1))
        log(f"dev reproduction {'PASSED' if ok else 'FAILED'}: diff {diff}; notes identical {same}/{tot} -> {DEV_OUT}")
        return

    # ---- test: paired bootstraps of each Kong system (rows from results/final-test-eval.json) vs r7 + r3
    fte = json.loads((HERE / "results/final-test-eval.json").read_text())
    ids = [it["id"] for it in items]
    boot, align = {}, {}
    rb = ctx.grade_rows(rows)
    for name in KONG_SYSTEMS:
        krows = fte["systems"][name]["rows"]
        kid = [r["file"] for r in krows]
        align[name] = {"same_ids": set(kid) == set(ids), "same_order": kid == ids, "n": len(kid)}
        assert set(kid) == set(ids), (name, len(set(kid) ^ set(ids)))
        boot[f"{name}_vs_r7_r3"] = K.SW.paired_bootstrap(ctx.grade_rows(krows), rb, n=a.boot)
        log(f"BOOT {name} vs r7_r3: {boot[f'{name}_vs_r7_r3']}")
    dev = json.loads(DEV_OUT.read_text())
    out = {"created": time.strftime("%Y-%m-%d %H:%M"), "split": "test", "system": DET,
           "n_guitarset_test": len(gs), "n_lesson_test": len(sc), "summary": summ,
           "bootstrap": boot, "bootstrap_stat": "SW.paired_bootstrap(grade_rows(kong), grade_rows(r7_r3), n=%d, seed=0)"
           % a.boot, "id_alignment": align, "provenance": prov,
           "dev_reproduction": {k: dev[k] for k in ("summary", "expected", "diff", "tolerance", "reproduced",
                                                     "notes_csv_identical_to_laptop_cache")},
           "rows": rows}
    TEST_OUT.write_text(json.dumps(out, indent=1))
    log(f"WROTE -> {TEST_OUT}")


if __name__ == "__main__":
    main()
