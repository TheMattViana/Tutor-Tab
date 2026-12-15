"""Listening model (note detector): data prep, training, threshold tuning on dev, test scoring vs Basic Pitch.

    python scripts/train_listen.py prep                       # audio cache, screen items, label timing -> cache
    python scripts/train_listen.py train --cond gs_aug_screen --seed 0 [--minutes 50]
    python scripts/train_listen.py tune  --cond gs_aug_screen --seed 0     # thresholds on dev only
    python scripts/train_listen.py test  --cond gs_aug_screen --seed 0     # notes on every test file (once)
    python scripts/train_listen.py report                      # results/listening-model.json (+ end to end)

Conditions: gs (GuitarSet only, no augmentation), gs_aug (GuitarSet + augmentation), gs_aug_screen (GuitarSet +
augmentation + on-screen tab runs of the Three Kings train videos).
Split: GuitarSet players 00-03 train, 04 dev, 05 test (as the playing model). On-screen: data/eval/split.json
(frozen): test = every test video (all Erik Eklund, Three Kings test); train = Three Kings (and other non-EE)
train videos, minus 2 held out as on-screen dev, picked by sha256('pm-screen-dev:<id>') as in
scripts/playing_model_screen.py. Test videos never enter training or tuning.
Outputs (gitignored): outputs/cache/listening/ (audio, items, probabilities, notes), models/listening/<cond>-s<seed>/
(checkpoints, resumable each epoch), logs outputs/cache/runlogs/listen_*.log.
"""
import argparse
import csv
import hashlib
import os
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import listen_data as ld  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402

CACHE = ld.CACHE
ITEMS = CACHE / os.environ.get("LISTEN_ITEMS", "items_r2")   # round 2: items_r2 (MIDI 33..88, GZ2H not refined);
# round 3: LISTEN_ITEMS=items_r3 (labels on disk at round-3 start, registry-accepted training videos); round 1: items/
CK = ROOT / "models/listening"
GS_SPLIT = {"train": ["00", "01", "02", "03"], "dev": ["04"], "test": ["05"]}
CONDS = {"gs": dict(aug=False, screen=False, gz=False), "gs_aug": dict(aug=True, screen=False, gz=False),
         "gs_aug_screen": dict(aug=True, screen=True, gz=False),
         "gs_aug_screen_gz": dict(aug=True, screen=True, gz=True),   # + GuitarZero2Hero train lessons
         # round 2: outputs MIDI 33..88 with pitch shift down into the new range, every lesson on disk, trained to
         # convergence (LR halved after 2 epochs without dev gain, stop after 5)
         "r2": dict(aug=True, screen=True, gz=True, low=True, plateau=True),
         "r2_gs_aug": dict(aug=True, screen=False, gz=False, low=True, plateau=True),
         # r2 + the printed-tab videos that landed after round-2 training started (Three Kings train only)
         "r2_more": dict(aug=True, screen=True, gz=True, low=True, plateau=True, late=True)}
HP = dict(crop_s=5.0, batch=12, lr=1e-3, wd=1e-4, steps_per_epoch=400, max_epochs=12, patience=4,
          p_screen=0.35, p_shift=0.6, pos_weight=30.0, w_frame=1.0)
HP_R2 = dict(HP, max_epochs=40, patience=5, plateau=2, p_low=0.35, gz_tol_frames=2, min_label_check=0.15)
# round 3 (LISTEN_ITEMS=items_r3): every condition = r2 recipe on the round-3 data; ablations change one thing each.
#   r3_raw: labels as in round 2 (Three Kings onset-refined, GZ2H at label time) -- isolates the data growth
#   r3: cleaned labels (scripts/listen_clean.py; dropped labels ignored, aligned times) -- isolates the cleaning
#   r3_big / r3_ctx / r3_nohs: r3 + larger network / 10 s crops / plain CQT input (no harmonic stack)
#   r3_bpt: r3 + Basic Pitch as teacher (its notes as labels on lesson audio outside the tab runs, music windows only)
_R3 = dict(aug=True, screen=True, gz=True, low=True, plateau=True, late=True, r3=True)
CONDS.update({
    "r3_raw": dict(_R3, clean=False),
    "r3": dict(_R3, clean=True),
    "r3_big": dict(_R3, clean=True, model=dict(ch=(48, 64, 96, 96), lin=384, hidden=192)),
    "r3_ctx": dict(_R3, clean=True, hp=dict(crop_s=10.0, batch=6)),
    "r3_nohs": dict(_R3, clean=True, model=dict(harmonics=[1])),
    "r3_bpt": dict(_R3, clean=True, bp_teacher="bp"),
})
# round 4 (LISTEN_ITEMS=items_r4 LISTEN_SPLIT=v2): split v2.1, every registry-accepted v2.1 train video with timed notes.
#   r4: the r3_raw recipe (raw labels); r4_f25 / r4_f50: learning curve on nested 25% / 50% subsets of the lesson
#   train videos (fixed hash order); r4_align: cleaner alignment only (aligned times, nothing dropped)
CONDS.update({
    "r4": dict(_R3, clean=False),
    "r4_f25": dict(_R3, clean=False, frac=0.25),
    "r4_f50": dict(_R3, clean=False, frac=0.50),
    "r4_align": dict(_R3, clean="align"),
})
# round 4b (LISTEN_ITEMS=items_r4b, LISTEN_LABEL_FIX=label_fix_v1.csv): references with the rule-(a) transposition
#   fix, excluded videos removed. r4b: r4 recipe; r4b_tol: printed-tab labels (not GZ2H, not GuitarSet, not onset-
#   refined labels) get a +-TOL_PRINTED-frame multiple-instance onset window; r4b_align: the cleaner's per-run
#   alignment (nothing dropped), adopted per video only where it raises the Basic Pitch match share (ALIGN_ADOPT)
CONDS.update({
    "r4b": dict(_R3, clean=False),
    "r4b_tol": dict(_R3, clean=False, tol_printed=True),
    "r4b_align": dict(_R3, clean="align_adopt"),
})
TOL_PRINTED = 6          # frames: +-96 ms
# r4b_weak: r4b_tol + the train-side videos timed only by the reader's audio alignment (static printed pages:
#   timing_source audio_match; GZ2H panels: align), audio_conf (or conf) >= WEAK_CONF, as weak labels with a
#   +-WEAK_TOL-frame multiple-instance onset window (no sharp onset target) and frame-presence targets
CONDS["r4b_weak"] = dict(_R3, clean=False, tol_printed=True, weak=True)
CONDS["r5"] = dict(_R3, clean=False)      # = r4b on the 50526ed snapshot (LISTEN_ITEMS=items_r5, env5.sh)
CONDS["r6"] = dict(_R3, clean=False)      # = r4b on the 5dc3dc9 snapshot (LISTEN_ITEMS=items_r6, env6.sh)
CONDS["r6_chw"] = dict(_R3, clean=False, chw=True)  # r6, lesson crops sampled x channel audible-evidence weight
CHW_FILE = CACHE / "channel_weights_r6.json"   # scripts/listen_ceiling.py train table -> clip(ceil50, 0.1, 1)
CONDS["r6_long"] = dict(_R3, clean=False, model=dict(ch=(48, 64, 96, 96), lin=384, hidden=192))   # r6, larger net; --max-epochs 80
# r6_clean (label audit): r6 with every lesson item's times moved by its evidence offset (LISTEN_TIME_FIX, from
#   scripts/listen_evidence.py; no Basic Pitch onset refinement), Lex Guitar Tabs dropped, and only train videos whose
#   own ceil50 (after the offset, reader shift) >= min_ceil. r6_clean60: the same at >= .6.
CONDS["r6_clean"] = dict(_R3, clean=False, time_fix=True, min_ceil=0.35)
CONDS["r6_clean60"] = dict(_R3, clean=False, time_fix=True, min_ceil=0.6)
# r6_cleanA / r6_cleanAB (coordinator, registry 39a16a6, items_r7, env7.sh): times from the registry time_offset_s
#   (time_fix_r7.json, scripts/listen_registry_fix.py), training videos of registry label_grade A / A or B, no Lex.
CONDS["r6_cleanA"] = dict(_R3, clean=False, time_fix=True, grades=("A",))
CONDS["r6_cleanAB"] = dict(_R3, clean=False, time_fix=True, grades=("A", "B"))
# r6_cleanA2 / r6_cleanAB2 (registry 516262d, label_audit_v2: offsets latency-corrected at source, stricter grades;
#   env8.sh, time_fix_r8.json from listen_registry_fix.py --no-recentre): same recipe as r6_cleanA / r6_cleanAB.
CONDS["r6_cleanA2"] = dict(CONDS["r6_cleanA"])
CONDS["r6_cleanAB2"] = dict(CONDS["r6_cleanAB"])
# Synthetic-data mix (from claude/synth-data a350e47: src/tutortab/synth_*.py, bank v2): with probability p a crop is a
#   synthetic clip with exact labels, drawn before the usual lesson / GuitarSet draw (the real sources keep their shares).
#   The bank is read in place from LISTEN_SYNTH_DIR (default: this worktree's outputs/cache/synth).
_SYN = dict(bank="v2")
for _c in ("r6", "r6_cleanA", "r6_cleanAB", "r6_cleanA2", "r6_cleanAB2"):
    CONDS[f"{_c}_syn30"] = dict(CONDS[_c], synth=dict(_SYN, p=0.30))
# Band-mix augmentation (claude/band-mix, src/tutortab/bandmix.py): with probability p a GuitarSet or grade-A (registry
#   label_grade, the snapshot in use) train-lesson crop is mixed with TRAIN-side real backing stems (drums + bass +
#   vocals + piano of separated recordings, data/bandmix/backing_sources_v1.json or LISTEN_BANDMIX_SOURCES) at a
#   guitar-to-backing level uniform in [-12, +6] dB, then (p .5) the band-mix bus, after the condition's usual chain.
for _p in (25, 50):
    CONDS[f"r6_cleanAB_mix{_p}"] = dict(CONDS["r6_cleanAB"], bandmix=dict(p=_p / 100, lo_db=-12.0, hi_db=6.0))
    # the same with MUSDB18-HQ "train" songs as backing (drums + bass + vocals; research-only licence), drop-in folder
    CONDS[f"r6_cleanAB_mus{_p}"] = dict(CONDS["r6_cleanAB"], bandmix=dict(p=_p / 100, lo_db=-12.0, hi_db=6.0,
                                                                         sources="outputs/cache/bandmix/musdb_root"))
    pass
# r6_cleanAB + 30 % synthetic bank v3 (attack-fixed, claude/synth-data round 2b's r6_cleanAB_syn30v3) + band-mix
#   augmentation at p = .10 with the large backing (coordinator, 2026-11-29). Bank read from LISTEN_SYNTH_DIR (env7.sh).
CONDS["r6_cleanAB_syn30v3_big10"] = dict(CONDS["r6_cleanAB"], synth=dict(bank="v3", p=0.30), bandmix=dict(p=0.10, lo_db=-12.0, hi_db=6.0, sources=[
    "data/bandmix/backing_sources_v1.json", "outputs/cache/bandmix/sep_root"]))
# the same at band-mix p = .25 (coordinator, 2026-11-29: the natural final candidate)
CONDS["r6_cleanAB_syn30v3_big25"] = dict(CONDS["r6_cleanAB_syn30v3_big10"], bandmix=dict(CONDS["r6_cleanAB_syn30v3_big10"]["bandmix"], p=0.25))
for _p in (25, 50):
    # larger backing: the 5 songs + the 35 separated train-side originals (htdemucs_6s, scripts/bandmix_separate.py);
    #   no MUSDB (its licence is research-only; kept out of the main line)
    CONDS[f"r6_cleanAB_big{_p}"] = dict(CONDS["r6_cleanAB"], bandmix=dict(p=_p / 100, lo_db=-12.0, hi_db=6.0, sources=[
        "data/bandmix/backing_sources_v1.json", "outputs/cache/bandmix/sep_root"]))
# label round v3 (coordinator, 2026-11-29; gta-data c594735, env9.sh): <cond>_lab3 = the same recipe, trained and scored
#   on the v3 offsets / grades (snap_c594735, time_fix_r9.json, LISTEN_CACHE_TAG=lab3); a separate run name only
for _c in [c for c in CONDS if c.startswith("r6_cleanAB")]:
    CONDS[f"{_c}_lab3"] = dict(CONDS[_c])
DROP_CHANNELS = ("Lex Guitar Tabs",)     # registry channel names unusable as references (merged guitar parts)
WEAK_TOL = 9             # frames: +-144 ms
WEAK_CONF = 0.75
ALIGN_ADOPT = CACHE / "align_adopt_r4b.json"
HP_R3 = dict(HP_R2, max_epochs=20)     # ablations: same cap for all; final configurations use --max-epochs 40
REGISTRY = ROOT.parent / "gta-data/data/registry/videos.csv"
R3_TK_DEV = ("7c4sNZ5eg54", "AITckgMMddI", "DkE4FugYzsU", "VrqfnaAwC7Y")   # round-2 Three Kings dev, kept fixed


def registry():
    snap = ld.snapshot_dir()
    if snap:
        with open(snap / "videos.csv") as f:
            return {r["video_id"]: r for r in csv.DictReader(f)}
    if not REGISTRY.exists():
        return {}
    with open(REGISTRY) as f:
        return {r["video_id"]: r for r in csv.DictReader(f)}


def apply_hp(cond):
    """Per-condition overrides of the global HP (crop length, batch) -- called in the trainer and every worker."""
    HP.update(CONDS[cond].get("hp", {}))


def label_check(it) -> float:
    """Share of an on-screen video's labels that Basic Pitch explains by pitch class within +-200 ms (after the
    per-video offset). Round 2 keeps a training video only if this is >= min_label_check: Three Kings train
    FShvOrojDBs scored 0.073 (its tab does not match its audio)."""
    ref = [{"t": n.get("t_label", n["t"]), "pitch": n["pitch"]} for n in it["notes"]]
    bp = notes_from_basic_pitch_csv(it["bp_csv"])
    m = te.match_notes(ref, bp, 0.2, 0.0, key=lambda n: n["pitch"] % 12)
    return len(m) / max(1, len(ref))
R1_TK_TRAIN = ("AITckgMMddI", "Jq8ZkzVM5W8", "Jy8cckn4-5E", "RBMyVmrPPdY", "TEoAa-PGogs", "VrqfnaAwC7Y", "Xy_U3kOXx_Y",
               "g6mrijCxmz0", "q4u95s-fG-g", "sYUHQo7P9eY", "wAzlDMmFTrU")   # usable at round 1 (2 of them dev)


# Three Kings / other on-screen videos that landed after round-2 training had started (printed-tab batch of
# 2026-11-18): train-only, never dev, so the dev set stays the same for every round-2 run. Filled from the ids
# present at round-2 start (R2_START_IDS); anything else is late.
R2_START_IDS_FILE = ROOT / "outputs/cache/listening/r2_start_screen_ids.json"
R2_LATE = set()
if R2_START_IDS_FILE.exists():
    R2_LATE = set()  # computed lazily in screen_roles from the snapshot


def hp_of(cond):
    if CONDS[cond].get("r3"):
        return dict(HP_R3, **CONDS[cond].get("hp", {}))
    return HP_R2 if CONDS[cond].get("plateau") else HP
SPEECH = [Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-am_michael.wav",
          Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-am_adam.wav",
          Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-bm_george.wav",
          Path.home() / "Documents/GitHub/guitar-player/backend/cache/kseSoguuiCs/vocals.wav",
          Path.home() / "Documents/GitHub/guitar-player/backend/cache/Man4Xw8Xypo/vocals.wav"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------- items
def gs_items() -> list[dict]:
    f = ITEMS / "guitarset.json"
    if f.exists():
        return json.loads(f.read_text())
    out = [ld.guitarset_item(j) for j in ld.guitarset_files()]
    ITEMS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def screen_items() -> list[dict]:
    out = []
    fix = time_fix()["videos"] if os.environ.get("LISTEN_TIME_FIX") else None
    for f in sorted(ITEMS.glob("screen_*.json")) + sorted(ITEMS.glob("gz_*.json")):
        d = json.loads(f.read_text())
        if d.get("usable"):
            out.append(apply_time_fix(d, fix[d["id"]]) if fix and d["id"] in fix else d)
    return out


_TIME_FIX = {}


def time_fix() -> dict:
    """LISTEN_TIME_FIX: scripts/listen_evidence.py --merge output {videos: {id: {delta_s, abs_s, source, ceil50}}}."""
    p = os.environ["LISTEN_TIME_FIX"]
    if p not in _TIME_FIX:
        _TIME_FIX[p] = json.loads(Path(p).read_text())
    return _TIME_FIX[p]


def apply_time_fix(d: dict, fx: dict) -> dict:
    """Move an item's label times and spans by its evidence offset delta_s. Training times become t_label + delta
    (the Basic Pitch onset refinement is dropped: one offset per video, no per-note detector snapping); references
    (t_label) move by the same delta. The item keeps time_fix = fx for reporting.
    With abs_s (registry / meta time_offset_s, round 6 audit): audio time = reader time + abs_s + drift * reader time,
    reader time = t_label - the item's own (Basic Pitch) offset_s."""
    off0 = d.get("offset_s", 0.0)
    if "abs_s" in fx:
        ab, dr = float(fx["abs_s"]), float(fx.get("drift_s_per_s") or 0.0)
    else:
        ab, dr = off0 + float(fx["delta_s"]), 0.0
    mv = lambda t: round((t - off0) * (1.0 + dr) + ab, 4)  # noqa: E731
    notes = []
    for n in d["notes"]:
        tl = mv(n.get("t_label", n["t"]))
        notes.append(dict(n, t=tl, t_label=tl, refined=False))
    return dict(d, notes=notes, spans=[[mv(a), mv(b)] for a, b in d["spans"]], offset_s=round(ab, 4), time_fix=fx)


def screen_roles(items) -> dict:
    """id -> train | dev | test for usable on-screen items."""
    if ITEMS.name == "items_r3":
        return screen_roles_r3(items)
    if ITEMS.name.startswith(("items_r4", "items_r5", "items_r6", "items_r7")):
        return screen_roles_r4(items)
    return screen_roles_r2(items)


def screen_roles_r3(items) -> dict:
    """Round 3: test = split.json test (+ every Erik Eklund), as rounds 1-2; dev = the round-2 Three Kings dev videos
    and every usable split.json dev lesson; train = registry accepted == 1 and registry split == train. Videos with no
    registry split yet (new channels awaiting split_v2) and rejected videos are 'excluded' (never trained on)."""
    reg = registry()
    roles = {}
    for d in items:
        v = d["id"]
        r = reg.get(v, {})
        if d["side"] == "test" or d["channel"] == "erik_eklund":
            roles[v] = "test"
        elif v in R3_TK_DEV or d["side"] == "dev":
            roles[v] = "dev"
        elif r.get("accepted") == "1" and r.get("split") == "train" and d["side"] == "train":
            roles[v] = "train"
        else:
            roles[v] = "excluded"
    return roles


def screen_roles_r4(items) -> dict:
    """Round 4 (split v2.1): role = the video's v2.1 side, for registry-accepted videos only; others 'excluded'."""
    reg = registry()
    side = ld.sides_v2()
    fix = ld.label_fix()
    roles = {d["id"]: (side.get(d["id"], "excluded") if reg.get(d["id"], {}).get("accepted") == "1"
                       and fix.get(d["id"], {}).get("action") != "exclude" else "excluded") for d in items}
    if os.environ.get("LISTEN_EVAL_IDS"):      # r5: dev / test frozen to an earlier snapshot's ids; train = accepted,
        ev = json.loads(Path(os.environ["LISTEN_EVAL_IDS"]).read_text())        # label_usable != 0, v2.1 train
        dv, ts = set(ev["dev"]), set(ev["test"])
        roles = {}
        for d in items:
            v, r = d["id"], reg.get(d["id"], {})
            roles[v] = ("dev" if v in dv else "test" if v in ts else
                        "train" if (r.get("accepted") == "1" and side.get(v) == "train"
                                    and (r.get("label_usable") == "1" if os.environ.get("LISTEN_USABLE_STRICT")
                                         else r.get("label_usable") != "0")
                                    and fix.get(v, {}).get("action") != "exclude") else "excluded")
    if os.environ.get("LISTEN_TRAIN_IDS"):     # freeze the training set to a given run's ids
        keep = set(json.loads(Path(os.environ["LISTEN_TRAIN_IDS"]).read_text())["screen"])
        roles = {v: ("excluded" if r == "train" and v not in keep else r) for v, r in roles.items()}
    return roles


def frac_subset(ids, frac):
    """Nested subsets: the first ceil(frac * n) ids in a fixed hash order (so 25% is inside 50% inside 100%)."""
    key = lambda v: hashlib.sha256(("listen-curve:" + v).encode()).hexdigest()  # noqa: E731
    order = sorted(ids, key=key)
    return set(order[: int(math.ceil(frac * len(order)))])


def screen_roles_r2(items) -> dict:
    key = lambda v: hashlib.sha256(("pm-screen-dev:" + v).encode()).hexdigest()  # noqa: E731
    global R2_LATE
    if R2_START_IDS_FILE.exists():
        start = set(json.loads(R2_START_IDS_FILE.read_text()))
        R2_LATE = {d["id"] for d in items if d["id"] not in start}
    tr = [d["id"] for d in items if d["side"] == "train" and d["channel"] not in ("erik_eklund", "gz2h")]
    old = sorted((v for v in tr if v in R1_TK_TRAIN), key=key)
    new = sorted((v for v in tr if v not in R1_TK_TRAIN and v not in R2_LATE), key=key)
    dev_ids = old[:2] + new[:2]      # round-1 dev pair + 2 of the videos added before round 2 started (same hash)
    roles = {v: ("dev" if v in dev_ids else "train") for v in tr}
    for d in items:
        if d["side"] == "test" or d["channel"] == "erik_eklund":
            roles[d["id"]] = "test"
        elif d["side"] == "dev":
            roles[d["id"]] = "dev"
        elif d["channel"] == "gz2h":
            roles[d["id"]] = "train"
    return roles


def audio_of(item) -> np.ndarray:
    key = ("gs_" if item["kind"] == "guitarset" else "yt_") + item["id"]
    return ld.cached_audio(key, Path(item["audio_src"]))


def merged_windows(spans, pad: float, dur: float | None = None):
    ws = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - pad), b + pad
        if dur is not None:
            b = min(dur, b)
        if ws and a <= ws[-1][1]:
            ws[-1][1] = max(ws[-1][1], b)
        else:
            ws.append([a, b])
    return ws


def cmd_prep(a):
    t0 = time.time()
    gs = gs_items()
    for i, it in enumerate(gs if not a.gz_only else []):
        audio_of(it)
    log(f"GuitarSet: {len(gs)} items, audio cached ({time.time() - t0:.0f}s)")
    for vid in ([] if a.gz_only else ld.screen_ids()):
        f = ITEMS / f"screen_{vid}.json"
        if f.exists() and not a.force and (a.keep_existing or f.stat().st_mtime >= (ld.SL_DIR / f"{vid}.jsonl").stat().st_mtime):
            continue
        rec = ld.screen_item(vid)
        if rec.get("usable"):
            x = audio_of(rec)
            rec["audio_duration_s"] = round(len(x) / ld.SR, 2)
            bp = notes_from_basic_pitch_csv(rec["bp_csv"])
            bp = [n for n in bp]
            rec["timing_vs_bp_before"] = ld.detector_residuals(rec["notes"], bp)
            # pitch-specific novelty on the labeled windows only
            T = len(x) // ld.HOP + 1
            nov = np.zeros((T, ld.N_PITCH), np.float32)
            for w0, w1 in merged_windows(rec["spans"], 1.0, len(x) / ld.SR):
                f0 = ld.frame_of(w0)
                nv = ld.onset_novelty(x[f0 * ld.HOP: int(w1 * ld.SR)])
                n = min(len(nv), T - f0)
                nov[f0:f0 + n] = np.maximum(nov[f0:f0 + n], nv[:n])
            rec["refine"] = ld.refine_onsets(rec["notes"], nov, rec["spans"])
            rec["timing_vs_bp_after"] = ld.detector_residuals(rec["notes"], bp)
        if rec.get("usable"):
            rec["label_check"] = round(label_check(rec), 4)
        ITEMS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec))
        log(f"{vid} {rec['channel']} {rec['side']} usable={rec.get('usable')} notes={rec['n_notes']} "
            f"shift={rec.get('tuning_shift')} off={rec.get('offset_s')} refine={rec.get('refine')}")
    for vid in ld.gz_ids():
        f = ITEMS / f"gz_{vid}.json"
        if f.exists() and not a.force and (a.keep_existing or f.stat().st_mtime >= (ld.GZ_SL_DIR / f"{vid}.jsonl").stat().st_mtime):
            continue
        rec = ld.gz_item(vid)
        if rec.get("usable"):
            refine_item(rec)           # only to find whether a clear onset of the pitch lies within +-100 ms
            dropped = 0
            for n in rec["notes"]:
                n["onset_dist_s"] = round(n["t"] - n["t_label"], 4) if n["refined"] else None
                n["t"] = n["t_label"]  # round 2: GZ2H labels keep their own time (refinement made them worse)
                n["refined"] = False
                if n["onset_dist_s"] is None:
                    n["ignore"] = True     # no clear audio onset within the window: not used as a training positive
                    dropped += 1
                else:
                    n["tol"] = HP_R2["gz_tol_frames"]
            rec["onset_check"] = rec.pop("refine")
            rec["timing_vs_bp_after"] = rec["timing_vs_bp_before"]
            rec["dropped_no_onset"] = dropped
            rec["label_check"] = round(label_check(rec), 4)
        ITEMS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec))
        log(f"gz {vid} {rec['side']} usable={rec.get('usable')} notes={rec['n_notes']} off={rec.get('offset_s')} "
            f"shifts={rec.get('shifts_used')} dropped={rec.get('dropped_no_onset')} refine={rec.get('refine')}")
    log("prep done")


def refine_item(rec):
    x = audio_of(rec)
    rec["audio_duration_s"] = round(len(x) / ld.SR, 2)
    bp = notes_from_basic_pitch_csv(rec["bp_csv"])
    rec["timing_vs_bp_before"] = ld.detector_residuals(rec["notes"], bp)
    T = len(x) // ld.HOP + 1
    nov = np.zeros((T, ld.N_PITCH), np.float32)
    for w0, w1 in merged_windows(rec["spans"], 1.0, len(x) / ld.SR):
        f0 = ld.frame_of(w0)
        nv = ld.onset_novelty(x[f0 * ld.HOP: int(w1 * ld.SR)])
        n = min(len(nv), T - f0)
        nov[f0:f0 + n] = np.maximum(nov[f0:f0 + n], nv[:n])
    rec["refine"] = ld.refine_onsets(rec["notes"], nov, rec["spans"])
    rec["timing_vs_bp_after"] = ld.detector_residuals(rec["notes"], bp)


# --------------------------------------------------------------------------- training data
class CropSampler:
    """Random training crops (waveform + targets) for one condition. Deterministic per (seed, worker, step)."""

    def __init__(self, cond: str, seed: int):
        self.cfg = CONDS[cond]
        self.hp = hp_of(cond)
        self.seed = seed
        self.gs = [d for d in gs_items() if d["player"] in GS_SPLIT["train"]]
        sc = screen_items()
        roles = screen_roles(sc)
        self.sc = [d for d in sc if roles.get(d["id"]) == "train" and
                   ((self.cfg["screen"] and d["channel"] != "gz2h") or (self.cfg.get("gz") and d["channel"] == "gz2h"))]
        if self.cfg.get("time_fix"):      # r6_clean: evidence offsets, no Lex, per-video evidence grade
            assert os.environ.get("LISTEN_TIME_FIX"), f"{cond} needs LISTEN_TIME_FIX (env6c.sh)"
            g, reg = time_fix()["videos"], registry()
            if self.cfg.get("grades"):    # registry label_grade (gta-data label audit)
                ok = lambda d: reg.get(d["id"], {}).get("label_grade") in self.cfg["grades"]  # noqa: E731
            else:                         # own probe grade (scripts/listen_evidence.py)
                ok = lambda d: g.get(d["id"], {}).get("ceil50", -1.0) >= self.cfg["min_ceil"]  # noqa: E731
            self.sc = [d for d in self.sc if reg.get(d["id"], {}).get("channel") not in DROP_CHANNELS and ok(d)]
        if self.cfg.get("plateau"):
            self.sc = [d for d in self.sc if d.get("label_check", label_check(d)) >= self.hp["min_label_check"]]
            if not self.cfg.get("late"):
                self.sc = [d for d in self.sc if d["id"] not in R2_LATE]
        if self.cfg.get("frac"):
            keep = frac_subset([d["id"] for d in self.sc], self.cfg["frac"])
            self.sc = [d for d in self.sc if d["id"] in keep]
        if self.cfg.get("clean") == "align_adopt":
            adopt = set(json.loads(ALIGN_ADOPT.read_text())["adopt"])
            self.sc = [cleaned_item(d, align_only=True) if d["id"] in adopt else d for d in self.sc]
        elif self.cfg.get("clean"):
            self.sc = [cleaned_item(d, align_only=self.cfg["clean"] == "align") for d in self.sc]
        if self.cfg.get("tol_printed"):
            self.sc = [d if d["channel"] == "gz2h" else
                       dict(d, notes=[n if n.get("refined") else dict(n, tol=TOL_PRINTED) for n in d["notes"]])
                       for d in self.sc]
        if self.cfg.get("weak"):
            self.sc = self.sc + weak_items()
        self.teach = teacher_items(self.sc, self.cfg["bp_teacher"]) if self.cfg.get("bp_teacher") else []
        self._sc_w = None
        if self.cfg.get("chw"):           # round 6: down-weight channels whose references carry little audible evidence
            cw, reg = json.loads(CHW_FILE.read_text()), registry()
            self._sc_w = np.array([sum(b - a for a, b in d["spans"]) *
                                   cw.get(reg.get(d["id"], {}).get("channel", ""), cw["_default"]) for d in self.sc])
        self.syn = None
        if self.cfg.get("synth"):
            from tutortab.synth_data import SYN, Bank
            sy = self.cfg["synth"]
            root = Path(os.environ.get("LISTEN_SYNTH_DIR") or SYN)
            self.syn, self.p_syn = Bank(root / f"bank_{sy['bank']}", sy.get("filter")), float(sy["p"])
        self.bmix = None
        if self.cfg.get("bandmix"):
            from tutortab import bandmix as bm
            srcs = bm.resolve_sources(os.environ.get("LISTEN_BANDMIX_SOURCES") or self.cfg["bandmix"].get("sources")
                                      or [str(bm.SOURCES_V1)])
            bm.check_sources(srcs, {v for v, s_ in ld.sides_v2().items() if s_ == "test"})
            self.bmix = bm.Backing(srcs, "train")
            reg = registry()
            self._grade_a = {d["id"] for d in self.sc if reg.get(d["id"], {}).get("label_grade") == "A"}
        self._audio = {}
        self.speech = None
        self.L = int(HP["crop_s"] * ld.SR)
        self.n_frames = self.L // ld.HOP + 1

    def audio(self, it):
        if it["id"] not in self._audio:       # float16 memory map: nothing held in RAM beyond the OS page cache
            key = ("gs_" if it["kind"] == "guitarset" else "yt_") + it["id"]
            self._audio[it["id"]] = ld.audio_mmap(key, Path(it["audio_src"]))
        return self._audio[it["id"]]

    def load_speech(self):
        if self.speech is None:
            self.speech = []
            for p in SPEECH:
                if p.exists():
                    try:
                        self.speech.append(ld.decode(p))
                    except Exception:  # noqa: BLE001
                        pass
        return self.speech

    def sample(self, rng: np.random.Generator) -> dict:
        from tutortab import listen_aug as la
        if self.syn is not None and rng.random() < self.p_syn:
            return self.sample_synth(rng)
        use_sc = bool(self.sc) and rng.random() < HP["p_screen"]
        if self.teach and not use_sc and rng.random() < HP.get("p_teacher", 0.25):
            return self.sample_teacher(rng)
        if use_sc:
            lens = self._sc_w if self._sc_w is not None else np.array([sum(b - a for a, b in d["spans"]) for d in self.sc])
            it = self.sc[rng.choice(len(self.sc), p=lens / lens.sum())]
            sp = it["spans"][rng.choice(len(it["spans"]), p=np.array([b - a for a, b in it["spans"]]) /
                                        sum(b - a for a, b in it["spans"]))]
            x = self.audio(it)
            t0 = float(rng.uniform(sp[0] - HP["crop_s"] * 0.5, max(sp[0] - HP["crop_s"] * 0.5, sp[1] - HP["crop_s"] * 0.5)))
            t0 = max(0.0, min(t0, len(x) / ld.SR - HP["crop_s"]))
            s = 0
            if self.cfg["aug"] and rng.random() < 0.3:
                s = int(rng.choice([-1, 1]))
            if self.cfg.get("low") and rng.random() < 0.15:
                s = int(rng.integers(-5, -1))          # -5..-2: lesson audio into the new low range
            wav, fa = la.pitch_shift_crop(x, int(t0 * ld.SR), self.L, s)
            notes = ld.crop_notes(it["notes"], t0, HP["crop_s"], fa, s)
            spans = ld.crop_spans(it["spans"], t0, HP["crop_s"], fa)
            kind = "screen"
            if self.cfg["aug"]:
                if rng.random() < 0.4:
                    wav = la.random_eq(wav, rng)
                pk = np.max(np.abs(wav)) + 1e-9
                wav = (wav / pk * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
        else:
            lens = np.array([d["duration_s"] for d in self.gs])
            it = self.gs[rng.choice(len(self.gs), p=lens / lens.sum())]
            x = self.audio(it)
            s = int(rng.integers(-2, 3)) if (self.cfg["aug"] and rng.random() < HP["p_shift"]) else 0
            if self.cfg.get("low") and s == 0 and rng.random() < self.hp["p_low"]:
                s = int(rng.integers(-7, -2))          # -7..-3: GuitarSet (lowest note E2) down to A1
            fa = 2.0 ** (s / 12.0)
            span_src = HP["crop_s"] * fa
            t0 = float(rng.uniform(0, max(0.0, len(x) / ld.SR - span_src)))
            wav, fa = la.pitch_shift_crop(x, int(t0 * ld.SR), self.L, s)
            notes = ld.crop_notes(it["notes"], t0, HP["crop_s"], fa, s)
            spans = [[0.0, min(HP["crop_s"], (len(x) / ld.SR - t0) / fa)]]
            kind = "guitarset"
            if self.cfg["aug"]:
                wav, _ = la.augment(wav, rng, speech=self.load_speech())
            else:
                pk = np.max(np.abs(wav)) + 1e-9
                wav = (wav / pk * 0.5).astype(np.float32)
        if self.bmix is not None and (kind == "guitarset" or it["id"] in self._grade_a) \
                and rng.random() < self.cfg["bandmix"]["p"]:
            wav = self.band_mix(wav, rng)
        tg = ld.crop_targets(notes, spans, self.n_frames, kind)
        tg["wav"] = wav.astype(np.float32)
        return tg

    def band_mix(self, wav, rng):
        """Crop + a train-side backing excerpt at a random level (labels unchanged), optional bus, random gain."""
        from tutortab import bandmix as bm
        from tutortab import listen_aug as la
        k = int(rng.integers(len(self.bmix)))
        back, _ = self.bmix.excerpt(k, len(wav), rng, stem_jitter_db=6.0)
        if rng.random() < 0.5:
            back = la.random_eq(back, rng)
        bc = self.cfg["bandmix"]
        L = float(rng.uniform(bc["lo_db"], bc["hi_db"]))
        gr, br = bm.active_rms(wav), bm.active_rms(back)
        if gr <= 0 or br <= 0:
            return wav
        y = wav + back * (gr / br * 10 ** (-L / 20))
        if rng.random() < 0.5:
            y, _ = bm.apply_bus(y, rng)
        pk = np.max(np.abs(y)) + 1e-9
        return (y / pk * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)


    def sample_synth(self, rng):
        """A synthetic clip (exact onsets, note ends, pitches): GuitarSet-style targets over the whole crop."""
        wav, notes, _ = self.syn.sample(rng)
        if len(wav) != self.L:
            wav = np.pad(wav, (0, max(0, self.L - len(wav))))[: self.L]
        tg = ld.crop_targets(notes, [[0.0, HP["crop_s"]]], self.n_frames, "guitarset")
        tg["wav"] = wav.astype(np.float32)
        return tg

    def sample_teacher(self, rng):
        """A crop of lesson audio outside the tab runs, inside a music window, labeled by the teacher's notes."""
        from tutortab import listen_aug as la
        lens = np.array([sum(b - a for a, b in d["windows"]) for d in self.teach])
        it = self.teach[rng.choice(len(self.teach), p=lens / lens.sum())]
        w = it["windows"][rng.choice(len(it["windows"]), p=np.array([b - a for a, b in it["windows"]]) /
                                     sum(b - a for a, b in it["windows"]))]
        x = self.audio(it)
        t0 = float(rng.uniform(w[0] - HP["crop_s"] * 0.5, max(w[0] - HP["crop_s"] * 0.5, w[1] - HP["crop_s"] * 0.5)))
        t0 = max(0.0, min(t0, len(x) / ld.SR - HP["crop_s"]))
        wav, fa = la.pitch_shift_crop(x, int(t0 * ld.SR), self.L, 0)
        notes = ld.crop_notes(it["notes"], t0, HP["crop_s"], fa, 0)
        spans = ld.crop_spans(it["windows"], t0, HP["crop_s"], fa)
        if self.cfg["aug"]:
            if rng.random() < 0.4:
                wav = la.random_eq(wav, rng)
            pk = np.max(np.abs(wav)) + 1e-9
            wav = (wav / pk * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
        tg = ld.crop_targets(notes, spans, self.n_frames, "screen")
        tg["wav"] = wav.astype(np.float32)
        return tg


def weak_items():
    return [json.loads(f.read_text()) for f in sorted(ITEMS.glob("weak_*.json"))]


def weak_item(vid):
    """Audio-aligned (reader) notes of a train video as a weak item: runs as usual, times as given (already audio
    time), pitch = written + reader shift (printed meta pitch_offset / GZ2H tab_shift), tolerance WEAK_TOL."""
    from tutortab import fingering as fg
    from tutortab.tab_eval import OPEN_MIDI
    gz = (ld.GZ_SL_DIR / f"{vid}.jsonl").exists()
    f = (ld.GZ_SL_DIR if gz else ld.SL_DIR) / f"{vid}.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if gz:
        old = ld.GZ_TIMING, ld.GZ_MIN_CONF
        ld.GZ_TIMING, ld.GZ_MIN_CONF = ("align",), WEAK_CONF
        try:
            notes = ld.gz_notes(rows)
        finally:
            ld.GZ_TIMING, ld.GZ_MIN_CONF = old
    else:
        meta = ld.SL_DIR / f"{vid}.meta.json"
        k = int((json.loads(meta.read_text()).get("pitch_offset") if meta.exists() else 0) or 0)
        notes, last = [], {}
        for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
            if r.get("timing_source") != "audio_match" or r.get("technique") == "tied":
                continue
            if float(r.get("audio_conf", r.get("conf")) or 0) < WEAK_CONF:
                continue
            s_, f_ = r.get("string"), r.get("fret")
            if s_ is None or f_ is None or int(s_) not in OPEN_MIDI:
                continue
            key = (int(s_), int(f_))
            if key in last and r["t"] - last[key] <= 0.03:
                continue
            last[key] = r["t"]
            notes.append({"t": float(r["t"]), "pitch": OPEN_MIDI[int(s_)] + int(f_) + k})
        notes.sort(key=lambda n: (n["t"], n["pitch"]))
    rr = fg.runs(notes, ld.RUN_GAP_S, ld.MIN_RUN)
    src = ld.audio_source(vid)
    if not rr or src is None:
        return None
    ns = [{"t": round(n["t"], 4), "pitch": int(n["pitch"]), "tol": WEAK_TOL, "refined": False, "weak": True}
          for r in rr for n in r]
    return {"id": vid, "kind": "screen", "channel": ld.channels().get(vid, "other"), "side": "train", "usable": True,
            "weak": True, "notes": ns, "spans": [[round(r[0]["t"] - 0.1, 4), round(r[-1]["t"] + 0.1, 4)] for r in rr],
            "audio_src": str(src), "n_notes": len(ns), "label_check": 1.0}


def cmd_weak_prep(a):
    """Weak items for every train-side accepted video (snapshot) that is not a playhead-timed training item and
    not excluded by the label-fix table."""
    reg, side, fix = registry(), ld.sides_v2(), ld.label_fix()
    have = {d["id"] for d in screen_items()}
    n = 0
    for v, r in sorted(reg.items()):
        if r.get("accepted") != "1" or side.get(v) != "train" or v in have:
            continue
        if fix.get(v, {}).get("action") == "exclude":
            continue
        if not ((ld.SL_DIR / f"{v}.jsonl").exists() or (ld.GZ_SL_DIR / f"{v}.jsonl").exists()):
            continue
        it = weak_item(v)
        if it:
            (ITEMS / f"weak_{v}.json").write_text(json.dumps(it))
            n += len(it["notes"])
            log(v, it["channel"], len(it["notes"]))
    log("weak items done, notes", n)


CLEAN_DIR = CACHE / ("clean" if ITEMS.name in ("items_r2", "items_r3") else f"clean_{ITEMS.name}")   # per item set


def cleaned_item(d, align_only=False):
    """A training item with its cleaned labels (scripts/listen_clean.py): aligned times; dropped labels ignored
    (neither positive nor negative); labels snapped to an onset of their pitch get the refined tolerance (1 frame)."""
    f = CLEAN_DIR / f"{d['id']}.json"
    if not f.exists():
        raise FileNotFoundError(f"no cleaned labels for {d['id']} (run scripts/listen_clean.py clean)")
    cl = json.loads(f.read_text())["notes"]
    assert len(cl) == len(d["notes"]), d["id"]
    notes = []
    for n, c in zip(d["notes"], cl):
        m = dict(n, t=c["t"], ignore=(not c["keep"]) and not align_only, refined=bool(c.get("snapped")))
        if c.get("snapped"):
            m["tol"] = 1
        notes.append(m)
    return dict(d, notes=notes)


WHISPERX = ROOT.parent / "Guitar-Transcript-App/data/transcripts/whisperx"
SPEECH_PAD_S = 0.5
RUN_PAD_S = 1.0
MIN_WIN_S = 2.0
MIN_RATE = 1.0     # teacher notes per second needed for a music window


def music_windows(dur, spans, words, notes):
    """Music windows of a lesson for pseudo-labels: outside the tab runs (+-RUN_PAD_S), at least SPEECH_PAD_S from
    any transcribed word (WhisperX), at least MIN_WIN_S long and with >= MIN_RATE teacher notes per second."""
    blocked = sorted([[a - RUN_PAD_S, b + RUN_PAD_S] for a, b in spans] +
                     [[w0 - SPEECH_PAD_S, w1 + SPEECH_PAD_S] for w0, w1 in words])
    free, t = [], 0.0
    for a, b in blocked:
        if a > t:
            free.append([t, a])
        t = max(t, b)
    if t < dur:
        free.append([t, dur])
    on = np.array(sorted(n["t"] for n in notes)) if notes else np.zeros(0)
    out = []
    for a, b in free:
        if b - a >= MIN_WIN_S and ((on >= a) & (on < b)).sum() >= MIN_RATE * (b - a):
            out.append([round(a, 3), round(b, 3)])
    return out


def words_of(vid):
    f = WHISPERX / f"{vid}.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    return [(w["start"], w["end"]) for s in j.get("segments", []) for w in s.get("words", [])
            if w.get("start") is not None and w.get("end") is not None]


def teacher_items(train_items, source):
    """Pseudo-labelled music windows of the training lessons (only videos with a WhisperX transcript, for the speech
    mask). source 'bp': Basic Pitch notes (round-3 teacher ablation); otherwise a directory of note CSVs (noisy student)."""
    from tutortab.tab_io import notes_from_basic_pitch_csv
    out = []
    for d in train_items:
        words = words_of(d["id"])
        if words is None:
            continue
        if source == "bp":
            csvf = d.get("bp_csv")
        else:
            csvf = str(Path(source) / f"{d['id']}.csv")
        if not csvf or not Path(csvf).exists():
            continue
        notes = [{"t": n["t"], "pitch": n["pitch"], "dur": n.get("dur"), "tol": 2}
                 for n in notes_from_basic_pitch_csv(csvf) if ld.MIDI_LO <= n["pitch"] <= ld.MIDI_HI]
        dur = len(audio_of(d)) / ld.SR
        ws = music_windows(dur, d["spans"], words, notes)
        if ws:
            notes = [n for n in notes if any(a <= n["t"] <= b for a, b in ws)]
            out.append(dict(d, notes=notes, windows=ws))
    return out


def _worker_iter(cond, seed, worker, n_workers, start_step, q):
    apply_hp(cond)
    smp = CropSampler(cond, seed)
    step = start_step
    while True:
        rng = np.random.default_rng([seed, worker, step])
        batch = [smp.sample(rng) for _ in range(HP["batch"] // n_workers + (1 if worker < HP["batch"] % n_workers else 0))]
        q.put(batch)
        step += 1


class Batches:
    """Background worker processes filling a queue with lists of samples; `next()` returns one stacked batch."""

    def __init__(self, cond, seed, start_step, n_workers=4):
        self.n_workers = n_workers
        self.ps = []
        if n_workers == 0:             # in-process sampling (one process in all; slower)
            self.smp, self.seed, self.step = CropSampler(cond, seed), seed, start_step * 1000
            return
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=8 * n_workers)
        self.ps = [ctx.Process(target=_worker_iter, args=(cond, seed, w, n_workers, start_step * 1000, self.q), daemon=True)
                   for w in range(n_workers)]
        for p in self.ps:
            p.start()
        self.n_workers = n_workers

    def next(self, dev):
        import torch
        samples = []
        if self.n_workers == 0:
            rng = np.random.default_rng([self.seed, 0, self.step])
            self.step += 1
            samples = [self.smp.sample(rng) for _ in range(HP["batch"])]
        while len(samples) < HP["batch"]:
            samples += self.q.get()
        samples = samples[: HP["batch"]]
        out = {k: torch.tensor(np.stack([s[k] for s in samples]), device=dev)
               for k in ("wav", "onset_c", "onset_w", "onset_neg", "frame", "frame_mask")}
        return out

    def close(self):
        for p in self.ps:
            p.terminate()


# --------------------------------------------------------------------------- inference helpers
def predict_item(model, it, dev, cache_key=None) -> tuple[np.ndarray, np.ndarray, list]:
    """Onset/frame probabilities for an item (GuitarSet: whole file; screen: merged windows around the runs)."""
    from tutortab.listen_model import infer
    x = audio_of(it)
    if it["kind"] == "guitarset":
        return (*infer(model, x, dev), [[0.0, len(x) / ld.SR]])
    T = len(x) // ld.HOP + 1
    P_on = np.zeros((T, ld.N_PITCH), np.float16)
    P_fr = np.zeros((T, ld.N_PITCH), np.float16)
    ws = merged_windows(it["spans"], 3.0, len(x) / ld.SR)
    for w0, w1 in ws:
        s0, s1 = int(w0 * ld.SR), int(w1 * ld.SR)
        on, fr = infer(model, x[s0:s1], dev)
        f0 = ld.frame_of(w0)
        n = min(len(on), T - f0)
        P_on[f0:f0 + n] = on[:n]
        P_fr[f0:f0 + n] = fr[:n]
    return P_on, P_fr, ws


def notes_in_windows(notes, ws):
    return [n for n in notes if any(a <= n["t"] <= b for a, b in ws)]


def detect_scores(items, notes_by_id, standard_pitch=False, ref_fn=None) -> list[dict]:
    """Per-file note-detection counts (harness definitions: auto offset, +-50/100 ms, precision inside spans)."""
    per = []
    for it in items:
        ref = (ref_fn or ref_tab)(it, standard_pitch)
        pred = te.make_tab(notes_by_id[it["id"]], video_id=it["id"], source="pred", full_spans=None, sparse=False)
        off = (0.0 if score_offset_fixed() else
               te.estimate_offset(ref["notes"], pred["notes"], max_offset=1.0, tol=0.05)["offset_s"])
        nd = te.note_detection(ref, pred, off)
        rec = {"file": it["id"], "mode": it.get("channel", "guitarset"), "offset_s": off}
        for tol in ("50ms", "100ms"):
            b = nd["by_tol"][tol]
            rec[f"recall_{tol}"] = b["recall_in_spans"] if b.get("recall_in_spans") else b["recall"]
            rec[f"precision_{tol}"] = b["precision"]
        per.append(rec)
    return per


def score_offset_fixed() -> bool:
    """LISTEN_SCORE_OFFSET=fixed: score at offset 0 (references already evidence-aligned, LISTEN_TIME_FIX) instead of
    the harness's auto offset fitted against the predictions (+-1 s)."""
    return os.environ.get("LISTEN_SCORE_OFFSET", "auto") == "fixed"


def ref_tab(it, standard_pitch=False):
    """Reference tab of an item. Screen items: label times are the playhead times + per-video constant offset (NOT the
    refined times: test references are never touched by the refinement), pitches in audio tuning unless
    standard_pitch (standard-neck pitches with string/fret, for the playing model)."""
    if it["kind"] == "guitarset":
        notes = it.get("ref_notes") or it["notes"]
    else:
        notes = [{"t": n.get("t_label", n["t"]), "pitch": (n["tab_pitch"] if standard_pitch else n["pitch"]),
                  "string": n.get("string"), "fret": n.get("fret"), "dur": None} for n in it["notes"]]
    return te.make_tab(notes, video_id=it["id"], source=it["kind"], full_spans=it["spans"], sparse=False)


def f1_of(per, tol="50ms"):
    kp = sum((p[f"precision_{tol}"] or {}).get("k", 0) for p in per)
    np_ = sum((p[f"precision_{tol}"] or {}).get("n", 0) for p in per)
    kr = sum(p[f"recall_{tol}"]["k"] for p in per)
    nr = sum(p[f"recall_{tol}"]["n"] for p in per)
    P = kp / np_ if np_ else 0.0
    R = kr / nr if nr else 0.0
    return (2 * P * R / (P + R) if P + R else 0.0), P, R


def dev_items(with_gz=False):
    """GuitarSet player 04, on-screen dev (Three Kings), and (with_gz) the GuitarZero2Hero dev lessons."""
    gs = [d for d in gs_items() if d["player"] in GS_SPLIT["dev"]]
    sc = screen_items()
    roles = screen_roles(sc)
    tk = [d for d in sc if roles.get(d["id"]) == "dev" and d["channel"] != "gz2h"]
    if not with_gz:
        return gs, tk
    return gs, tk, [d for d in sc if roles.get(d["id"]) == "dev" and d["channel"] == "gz2h"]


DEV_ON = (0.5, 0.7, 0.85, 0.9, 0.95)  # epoch selection: best F1 over these onset thresholds (frame 0.3)


def dev_eval(model, dev, gs_dev, sc_dev, thr=(DEV_ON, 0.3), gs_limit=12, gz_dev=None) -> dict:
    """Dev F1 per source at the best of a few onset thresholds, so epoch choice is not tied to calibration."""
    from tutortab.listen_model import decode
    ons = thr[0] if isinstance(thr[0], (tuple, list)) else (thr[0],)
    out = {}
    for name, items in (("guitarset", gs_dev[:gs_limit]), ("screen", sc_dev), ("gz2h", gz_dev or [])):
        if not items:
            continue
        probs, mx = {}, 0.0
        for it in items:
            on, fr, ws = predict_item(model, it, dev)
            mx = max(mx, float(on.max()))
            probs[it["id"]] = (on.astype(np.float32), fr.astype(np.float32), ws)
        best = None
        for t in ons:
            notes = {k: notes_in_windows(decode(on, fr, t, thr[1]), ws) for k, (on, fr, ws) in probs.items()}
            f1, P, R = f1_of(detect_scores(items, notes))
            if best is None or f1 > best[0]:
                best = (f1, P, R, t)
        f1, P, R, t = best
        out[name] = {"f1": round(f1, 4), "p": round(P, 4), "r": round(R, 4), "onset_thr": t, "max_on": round(mx, 3)}
    out["score"] = round(float(np.mean([v["f1"] for v in out.values()])), 4)
    return out


# --------------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    from tutortab.listen_model import ListenNet, listen_loss, save
    torch.manual_seed(a.seed)
    dev = device()
    run = CK / f"{a.cond}-s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    apply_hp(a.cond)
    model = ListenNet(**CONDS[a.cond].get("model", {})).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "history": [], "elapsed_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"resumed {run.name} at epoch {state['epoch']}")
    if (run / "done.json").exists():
        log(f"{run.name} already done")
        return
    hp = hp_of(a.cond)
    if getattr(a, "max_epochs", None):
        hp["max_epochs"] = a.max_epochs
    r2 = bool(CONDS[a.cond].get("plateau"))
    if r2:
        gs_dev, sc_dev, gz_dev = dev_items(with_gz=True)
    else:
        (gs_dev, sc_dev), gz_dev = dev_items(), None
    state.setdefault("lr_scale", 1.0)
    state.setdefault("last_cut", 0)
    log(f"{run.name}: gz dev {[d['id'] for d in gz_dev or []]}")
    log(f"{run.name}: params {sum(p.numel() for p in model.parameters() if p.requires_grad)}, dev GS {len(gs_dev)} "
        f"screen {[d['id'] for d in sc_dev]}")
    smp = CropSampler(a.cond, a.seed)
    log(f"train GS {len(smp.gs)} files, screen {[d['id'] for d in smp.sc]}")
    if smp.syn is not None:
        log(f"synthetic bank {smp.syn.dir}: {len(smp.syn)} clips, p {smp.p_syn}, filter {smp.syn.filt}")
    if smp.teach:
        log(f"teacher windows: {len(smp.teach)} videos, {sum(b - a for d in smp.teach for a, b in d['windows']) / 60:.1f} min, "
            f"{sum(len(d['notes']) for d in smp.teach)} notes")
    (run / "train_ids.json").write_text(json.dumps({"items": ITEMS.name, "screen": [d["id"] for d in smp.sc],
                                                    "synth": ({"bank": str(smp.syn.dir), "clips": len(smp.syn), "p": smp.p_syn}
                                                              if smp.syn is not None else None),
                                                    "teacher": [d["id"] for d in smp.teach], "hp": hp}))
    batches = Batches(a.cond, a.seed, state["epoch"], a.workers)
    budget = a.minutes * 60
    sched_total = HP["max_epochs"] * HP["steps_per_epoch"]
    try:
        while state["epoch"] < hp["max_epochs"]:
            t0 = time.time()
            model.train()
            agg = {"loss": 0.0, "onset": 0.0, "frame": 0.0}
            for k in range(HP["steps_per_epoch"]):
                step = state["epoch"] * HP["steps_per_epoch"] + k
                if r2:
                    lr = HP["lr"] * state["lr_scale"]
                else:
                    lr = HP["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, step / sched_total)))
                for g in opt.param_groups:
                    g["lr"] = lr
                b = batches.next(dev)
                on, fr = model(b["wav"])
                L = listen_loss(on, fr, b, HP["pos_weight"], HP["w_frame"])
                opt.zero_grad()
                L["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                for kk in agg:
                    agg[kk] += float(L[kk]) / HP["steps_per_epoch"]
            ev = dev_eval(model, dev, gs_dev, sc_dev, gz_dev=gz_dev)
            state["epoch"] += 1
            state["elapsed_s"] += time.time() - t0
            state["history"].append({"epoch": state["epoch"], **{k: round(v, 5) for k, v in agg.items()}, "dev": ev,
                                     "s": round(time.time() - t0, 1)})
            if ev["score"] > state["best"]:
                state["best"], state["best_epoch"] = ev["score"], state["epoch"]
                save(model, run / "best.pt", cond=a.cond, seed=a.seed, epoch=state["epoch"], dev=ev, hp=hp)
            elif r2 and state["epoch"] - state["best_epoch"] >= hp["plateau"] and state["epoch"] - state["last_cut"] >= hp["plateau"]:
                state["lr_scale"] *= 0.5
                state["last_cut"] = state["epoch"]
                log(f"{run.name}: no dev gain for {hp['plateau']} epochs, lr x{state['lr_scale']}")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, run / "last.pt")
            log(f"{run.name} ep {state['epoch']} loss {agg['loss']:.4f} (on {agg['onset']:.4f} fr {agg['frame']:.4f}) "
                f"dev {ev} best {state['best']}@{state['best_epoch']} {time.time() - t0:.0f}s total {state['elapsed_s'] / 60:.1f} min")
            if state["epoch"] - state["best_epoch"] >= hp["patience"] or state["elapsed_s"] >= budget:
                break
        (run / "done.json").write_text(json.dumps({"best": state["best"], "best_epoch": state["best_epoch"],
                                                   "epochs": state["epoch"], "elapsed_min": round(state["elapsed_s"] / 60, 1),
                                                   "history": state["history"], "hp": hp,
                                                   "stopped": ("budget" if state["elapsed_s"] >= budget else
                                                               "max_epochs" if state["epoch"] >= hp["max_epochs"] else "early_stop")},
                                                  indent=1))
    finally:
        batches.close()


# --------------------------------------------------------------------------- tune / test
GRID_ON = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98)
GRID_FR = (0.2, 0.35, 0.5)


def probs_path(run_name, split, vid):
    return CACHE / ld.tagged("probs") / run_name / split / f"{vid}.npz"


def cached_probs(model_fn, run_name, split, it, dev):
    f = probs_path(run_name, split, it["id"])
    if f.exists():
        z = np.load(f)
        return z["on"].astype(np.float32), z["fr"].astype(np.float32), z["ws"].tolist()
    on, fr, ws = predict_item(model_fn(), it, dev)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, on=on.astype(np.float16), fr=fr.astype(np.float16), ws=np.array(ws))
    return on.astype(np.float32), fr.astype(np.float32), ws


def _model_loader(run, dev):
    holder = {}

    def get():
        if "m" not in holder:
            from tutortab.listen_model import load
            holder["m"] = load(run / "best.pt", dev)[0]
        return holder["m"]
    return get


GRID_ON2 = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.985, 0.99)  # band-mix: top extended
FRAME_THR2 = 0.2           # round 1 picked 0.2 in every run
E2E_EXCLUDE_DEV = ("-PWu3Ristmc",)   # GZ2H dev lesson the string CNN trained on (gta-model cnn_contamination)
E2E_TOL = 0.01             # operating point: the highest onset threshold within 1 point of the best dev e2e recall


def cmd_tune(a):
    if CONDS[a.cond].get("plateau"):
        return cmd_tune_r2(a)
    from tutortab.listen_model import decode
    dev = device()
    run = CK / f"{a.cond}-s{a.seed}"
    get = _model_loader(run, dev)
    gs_dev, sc_dev = dev_items()
    probs = {}
    for it in gs_dev + sc_dev:
        probs[it["id"]] = cached_probs(get, run.name, "dev", it, dev)
    res = {}
    for ton in GRID_ON:
        for tfr in GRID_FR:
            out = {}
            for name, items in (("guitarset", gs_dev), ("screen", sc_dev)):
                notes = {it["id"]: notes_in_windows(decode(probs[it["id"]][0], probs[it["id"]][1], ton, tfr), probs[it["id"]][2])
                         for it in items}
                f1, P, R = f1_of(detect_scores(items, notes))
                out[name] = round(f1, 4)
            out["score"] = round(float(np.mean([out["guitarset"], out["screen"]])), 4)
            res[f"{ton}/{tfr}"] = out
    best = max(res, key=lambda k: res[k]["score"])
    ton, tfr = map(float, best.split("/"))
    (run / "thresholds.json").write_text(json.dumps({"onset_thr": ton, "frame_thr": tfr, "dev": res[best], "grid": res,
                                                     "dev_ids": {"guitarset": [d["id"] for d in gs_dev],
                                                                 "screen": [d["id"] for d in sc_dev]}}, indent=1))
    log(f"{run.name}: thresholds onset {ton} frame {tfr} dev {res[best]}")


def cmd_tune_r2(a):
    """Round 2: precision/recall curve over the onset threshold on every dev channel, and the operating point chosen
    by end-to-end recall with the exported playing model (mean over the lesson dev channels: Three Kings dev and
    GuitarZero2Hero dev), not by detection F1. Writes thresholds.json with both points."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import listen_e2e as E
    from tutortab.listen_model import decode
    dev = device()
    run = CK / f"{a.cond}-s{a.seed}"
    get = _model_loader(run, dev)
    gs_dev, tk_dev, gz_dev = dev_items(with_gz=True)
    groups = {"guitarset": gs_dev, "three_kings": tk_dev, "gz2h": gz_dev}
    probs = {it["id"]: cached_probs(get, run.name, "dev", it, dev) for g in groups.values() for it in g}
    pool = E.Pool()
    e2e_groups = {"guitarset": gs_dev[:12], "three_kings": tk_dev,
                  "gz2h": [d for d in gz_dev if d["id"] not in E2E_EXCLUDE_DEV]}
    curve, e2e = {g: {} for g in groups}, {g: {} for g in groups}
    for ton in sorted(GRID_ON2):
        notes = {k: notes_in_windows(decode(on, fr, ton, FRAME_THR2), ws) for k, (on, fr, ws) in probs.items()}
        for g, items in groups.items():
            f1, P, R = f1_of(detect_scores(items, notes))
            curve[g][str(ton)] = {"recall": round(R, 4), "precision": round(P, 4), "f1": round(f1, 4)}
        for g, items in e2e_groups.items():
            per = [E.e2e_file(pool, it, notes[it["id"]], ref_tab) for it in items]
            kr, nr = sum(p["e2e_recall"]["k"] for p in per), sum(p["e2e_recall"]["n"] for p in per)
            kp, np_ = sum(p["e2e_precision"]["k"] for p in per), sum(p["e2e_precision"]["n"] for p in per)
            e2e[g][str(ton)] = {"recall": round(kr / max(nr, 1), 4), "precision": round(kp / max(np_, 1), 4),
                                "k": kr, "n": nr}
        det_s = {g: curve[g][str(ton)] for g in groups}
        e2e_s = {g: e2e[g][str(ton)]["recall"] for g in e2e_groups}
        log(f"{run.name} onset {ton}: det {det_s} e2e R {e2e_s}")
    lesson = ("three_kings", "gz2h")
    mean_r = {t: float(np.mean([e2e[g][t]["recall"] for g in lesson])) for t in map(str, GRID_ON2)}
    best = max(mean_r.values())
    op = max((t for t in mean_r if mean_r[t] >= best - E2E_TOL), key=float)
    mean_f1 = {t: float(np.mean([curve[g][t]["f1"] for g in groups])) for t in map(str, GRID_ON2)}
    op_f1 = max(mean_f1, key=mean_f1.get)
    out = {"onset_thr": float(op), "frame_thr": FRAME_THR2, "onset_thr_f1": float(op_f1),
           "rule": (f"operating point = highest onset threshold whose mean dev end-to-end recall over {list(lesson)} "
                    f"(playing model {pool.name}) is within {E2E_TOL} of the best; onset_thr_f1 = best mean dev "
                    "detection F1 over all three dev channels (round-1 rule, for comparison)"),
           "mean_lesson_e2e_recall": {t: round(v, 4) for t, v in mean_r.items()},
           "mean_detection_f1": {t: round(v, 4) for t, v in mean_f1.items()},
           "detection_curve_dev": curve, "e2e_curve_dev": e2e,
           "dev_ids": {g: [d["id"] for d in v] for g, v in groups.items()},
           "e2e_dev_ids": {g: [d["id"] for d in v] for g, v in e2e_groups.items()}}
    (run / "thresholds.json").write_text(json.dumps(out, indent=1))
    log(f"{run.name}: operating point onset {op} (e2e lesson recall {mean_r[op]:.4f}; F1 point {op_f1})")


def test_items():
    gs = [d for d in gs_items() if d["player"] in GS_SPLIT["test"]]
    sc = screen_items()
    roles = screen_roles(sc)
    return gs, [d for d in sc if roles.get(d["id"]) == "test"]


def notes_path(run_name, vid):
    return CACHE / ld.tagged("notes") / run_name / f"{vid}.csv"


def cmd_test(a):
    """Detect notes on every test file once with the dev-tuned thresholds; writes Basic-Pitch-format CSVs."""
    from tutortab.listen_model import decode, write_notes_csv
    dev = device()
    run = CK / f"{a.cond}-s{a.seed}"
    thr = json.loads((run / "thresholds.json").read_text())
    get = _model_loader(run, dev)
    gs, sc = test_items()
    for it in gs + sc:
        f = notes_path(run.name, it["id"])
        if f.exists():
            continue
        on, fr, ws = cached_probs(get, run.name, "test", it, dev)
        notes = decode(on, fr, thr["onset_thr"], thr["frame_thr"])
        write_notes_csv(notes, f)
        if "onset_thr_f1" in thr:
            write_notes_csv(decode(on, fr, thr["onset_thr_f1"], thr["frame_thr"]), notes_path(run.name + "@f1", it["id"]))
    log(f"{run.name}: test notes for {len(gs)} GuitarSet + {len(sc)} on-screen files")


def main():
    if os.environ.get("OMP_NUM_THREADS"):
        import torch
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--force", action="store_true"); p.add_argument("--gz-only", action="store_true")
    p.add_argument("--keep-existing", action="store_true", help="never rebuild an existing item (frozen item set)")
    sub.add_parser("weak_prep")
    for name in ("train", "tune", "test"):
        p = sub.add_parser(name)
        p.add_argument("--cond", required=True, choices=list(CONDS))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--minutes", type=float, default=50)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    {"prep": cmd_prep, "train": cmd_train, "tune": cmd_tune, "test": cmd_test, "weak_prep": cmd_weak_prep}[a.cmd](a)


if __name__ == "__main__":
    main()
