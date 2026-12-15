"""Playing model, round 2: retrain on the split v2.1 lesson data (data engine) -> results/playing-model-r2.json.

    python scripts/playing_model_r2.py ids                 # freeze train/dev/test ids (gta-data commit DATA_COMMIT)
    python scripts/playing_model_r2.py data --shard 0/3    # per-video cache: timed runs, tuning, both CNNs' probs
    python scripts/playing_model_r2.py gs-cnn21            # clean-CNN probabilities for the GuitarSet notes
    python scripts/playing_model_r2.py summary             # which ids are used per side (asserts disjoint sides)
    python scripts/playing_model_r2.py hmm                 # learned hand-position costs per curve point (+ dev tuning)
    python scripts/playing_model_r2.py train --tag p100 --variant d21 --seed 0     # one BiGRU run (resumable)
    python scripts/playing_model_r2.py dev                 # every choice, on dev only
    python scripts/playing_model_r2.py test                # test once, with the dev-chosen settings
    python scripts/playing_model_r2.py export              # models/playing_model/ (round 1 kept in playing_model_r1/)

Data (read only, from sibling worktrees; nothing here is committed except ids and counts):
- ids: gta-data registry + split_v2.json (version 2.1) at commit DATA_COMMIT, accepted videos only. The split is
  song- and channel-disjoint; held-out channels (test only): Shin Izumi, TABS FOR ALL, IWAKI, Erik Eklund.
- labels: gta-video/data/screen_labels (GZ2H reader: GuitarZero2Hero, Swiftlessons overlay, Jose Orozco) and
  gta-printed/data/screen_labels (printed reader; current files, not *.v1). Timed notes only: screen timing
  (playhead, cursor, red_highlight) and audio-aligned timing (audio_match, audio_interp, align, interp);
  `screen_window` (untimed) and GZ2H `tab_seq` panels are not used. GZ2H: conf >= 0.6, one pass per panel,
  duplicate panels dropped (fingering.gz2h_timed_runs). Tied notes and muted notes dropped. Unbroken runs
  (gaps <= 2 s) of >= 8 notes.
- tuning / capo: frets are as written; pitches here are written pitches on a standard neck. The sounding shift
  (for the string CNN's audio window) is the GZ2H tuning event's tab_shift, else the printed reader's
  pitch_offset. Printed playhead times get one per-video offset against Basic Pitch (+-0.3 s) when a Basic Pitch
  file exists; audio-aligned and GZ2H times are already snapped to Basic Pitch onsets and are left alone.
- GuitarSet players 00-03 train, 04 dev, 05 test (unchanged from round 1).
- string CNN: `cnn` = gta-features/models/string_cnn.pt (round 1; its silver lessons include v2.1 test and dev
  videos), `cnn21` = the same recipe retrained on the silver labels of v2.1 train-side lessons only.
"""
import argparse
import csv
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_playing_model as T  # noqa: E402
from tutortab import fingering as fg  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab import tab_io  # noqa: E402

GH = ROOT.parent
GTA_DATA = GH / "gta-data"
DATA_COMMIT = "40a91e0"
LABEL_COMMIT = "c8e2235"   # registry label_usable / shift_check (data engine), and the corrected retrain's train ids
IDS_C_FILE = ROOT / "data/eval/playing_model_r2c_ids.json"
SNAP = ROOT / "outputs/cache/pm_r2"
IDS_FILE = ROOT / "data/eval/playing_model_r2_ids.json"
VCACHE = SNAP / "videos"
GS_CNN21 = SNAP / "gs_cnn21"
GZ_SL = GH / "gta-video/data/screen_labels"
PR_SL = GH / "gta-printed/data/screen_labels"
AUDIO = GH / "gta-features/data/audio"
BP_DIRS = (GTA_DATA / "data/notes", GH / "gta-printed/data/notes")
CNN_OLD = GH / "gta-features/models/string_cnn.pt"
CNN_NEW = SNAP / "cnn_v21/models/string_cnn-v21train.pt"
OUT = ROOT / "results/playing-model-r2.json"
DEV_OUT = SNAP / "dev.json"
HELDOUT = ("Erik Eklund", "IWAKI", "Shin Izumi", "TABS FOR ALL")
SCREEN_TS = {"playhead", "cursor", "red_highlight"}
PRINTED_TS = ("playhead", "audio_match", "audio_interp")
GZ_TS = ("cursor", "red_highlight", "align", "interp")
MIN_RUN, RUN_GAP = 8, 2.0
POINTS = {"p25": 0.25, "p50": 0.5, "p100": 1.0, "gs": 0.0}
LAM_GRID = (0.1, 0.15, 0.25, 0.35, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0)
CNNW_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
T.VARIANTS["d21"] = dict(cnn=True, noise=None, bp=False, key="cnn21")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- 1. ids (frozen)
def _git_show(commit, path):
    return subprocess.run(["git", "-C", str(GTA_DATA), "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout


_USABLE = None


def usable_map() -> dict:
    """{video_id: label_usable ('1', '0' or '' = unchecked)} from the registry at LABEL_COMMIT."""
    global _USABLE
    if _USABLE is None:
        _USABLE = {r["video_id"]: r.get("label_usable", "") for r in csv.DictReader(
            _git_show(LABEL_COMMIT, "data/registry/videos.csv").splitlines())}
    return _USABLE


def cmd_ids_corrected(a):
    """Train ids for the corrected retrain: accepted, label_usable != 0, split v2.1 train side, at LABEL_COMMIT."""
    reg = [r for r in csv.DictReader(_git_show(LABEL_COMMIT, "data/registry/videos.csv").splitlines())
           if r.get("accepted") == "1" and r.get("label_usable") != "0"]   # usable or unchecked; "0" dropped
    sp = json.loads(_git_show(LABEL_COMMIT, "data/eval/split_v2.json"))
    assert sp["version"] == "2.1"
    side = check_disjoint({k: sp[k] for k in ("train", "dev", "test")})
    fz = side_of()
    tr = sorted((r for r in reg if side[r["video_id"]] == "train"), key=lambda r: r["video_id"])
    assert not [r for r in tr if fz.get(r["video_id"], "train") != "train"]
    full = subprocess.run(["git", "-C", str(GTA_DATA), "rev-parse", LABEL_COMMIT], capture_output=True, text=True,
                          check=True).stdout.strip()
    IDS_C_FILE.write_text(json.dumps({
        "about": "Corrected retrain of round 2: split v2.1 train-side videos that are accepted and not label_usable = 0 "
                 "(usable, or unchecked by the shift check) in the gta-data registry at the commit below. Dev and test "
                 "stay the frozen 40a91e0 lists.",
        "gta_data_commit": full, "train": [{k: r[k] for k in ("video_id", "channel", "style", "layout", "reader",
                                                              "shift_check")} for r in tr], "count": len(tr)}, indent=1))
    log(f"corrected train ids at {full[:7]}: {len(tr)}")


def corrected_ids() -> set:
    return {r["video_id"] for r in json.loads(IDS_C_FILE.read_text())["train"]} if IDS_C_FILE.exists() else set()


def frozen_ids() -> dict:
    return json.loads(IDS_FILE.read_text())


def check_disjoint(sides: dict) -> dict:
    """{side: [ids]} -> {id: side}; raises if an id is on two sides (or twice on one)."""
    out = {}
    for s, ids in sides.items():
        for v in ids:
            if v in out:
                raise AssertionError(f"{v} on two sides ({out[v]}, {s})")
            out[v] = s
    return out


def side_of() -> dict:
    j = frozen_ids()
    return check_disjoint({s: [r["video_id"] for r in j["accepted"][s]] for s in ("train", "dev", "test")})


def cmd_ids(a):
    """Registry + split at DATA_COMMIT (git show; later registry growth does not change these lists)."""
    reg = subprocess.run(["git", "-C", str(GTA_DATA), "show", f"{DATA_COMMIT}:data/registry/videos.csv"],
                         capture_output=True, text=True, check=True).stdout
    sp = json.loads(subprocess.run(["git", "-C", str(GTA_DATA), "show", f"{DATA_COMMIT}:data/eval/split_v2.json"],
                                   capture_output=True, text=True, check=True).stdout)
    assert sp["version"] == "2.1", sp["version"]
    side = {}
    for s in ("test", "dev", "train"):
        for v in sp[s]:
            assert v not in side, f"{v} on two sides of split_v2.json"
            side[v] = s
    rows = [r for r in csv.DictReader(reg.splitlines()) if r.get("accepted") == "1"]
    acc = {"train": [], "dev": [], "test": []}
    for r in sorted(rows, key=lambda r: r["video_id"]):
        acc[side[r["video_id"]]].append({k: r[k] for k in ("video_id", "channel", "style", "layout", "reader")})
    full = subprocess.run(["git", "-C", str(GTA_DATA), "rev-parse", DATA_COMMIT], capture_output=True, text=True,
                          check=True).stdout.strip()
    j = {"about": "Accepted videos of the gta-data registry at the commit below, by split v2.1 side. Frozen for the "
                  "playing model round 2 (scripts/playing_model_r2.py); `used` lists the ids with timed runs.",
         "gta_data_commit": full, "split_version": sp["version"], "heldout_channels": list(HELDOUT),
         "guitarset": {"train": T.SPLIT["train"], "dev": T.SPLIT["dev"], "test": T.SPLIT["test"]},
         "accepted": acc, "counts": {s: len(v) for s, v in acc.items()}}
    IDS_FILE.write_text(json.dumps(j, indent=1))
    log(f"ids at {full[:7]}: {j['counts']}")


# --------------------------------------------------------------------------- 2. per-video data
def _rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def tab_shift_at(rows, t):
    for r in rows:
        if r.get("kind") == "tuning" and r["t"] - 1e-6 <= t <= (r.get("t_end") or 1e9) + 1e-6:
            return int(r.get("tab_shift") or 0)
    return 0


def bp_file(vid):
    return next((d / f"{vid}.csv" for d in BP_DIRS if (d / f"{vid}.csv").exists()), None)


def parse(vid: str, info: dict) -> dict:
    """Timed runs of one video (written pitch, string, fret, timing source `ts`, sounding `shift`)."""
    rec = {"file": vid, "channel": info["channel"], "style": info["style"] or "unknown", "layout": info["layout"],
           "reader": info["reader"], "player": "screen", "mode": info["channel"], "offset_s": 0.0}
    if info["reader"] == "gz2h":
        f = GZ_SL / f"{vid}.jsonl"
        if not f.exists():
            return dict(rec, true=[], spans=[], missing="labels")
        rows = _rows(f)
        rr, st = fg.gz2h_timed_runs(rows, sources=GZ_TS, max_gap=RUN_GAP, min_len=MIN_RUN)
        for r in rr:
            for n in r:
                n["shift"] = tab_shift_at(rows, n["t"])
                n.pop("panel", None), n.pop("pass", None)
        rec["stats"] = st
    else:
        f = PR_SL / f"{vid}.jsonl"
        if not f.exists():
            return dict(rec, true=[], spans=[], missing="labels")
        rows = _rows(f)
        mp = PR_SL / f"{vid}.meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        shift = int(meta.get("pitch_offset") or 0)
        notes = fg.screen_notes(rows, timing=PRINTED_TS)
        for n in notes:
            n["shift"] = shift
        scr = [n for n in notes if n["ts"] in SCREEN_TS]
        bpf = bp_file(vid)
        if len(scr) >= 30 and bpf is not None:
            bp = tab_io.notes_from_basic_pitch_csv(bpf)
            est = te.estimate_offset([dict(n, pitch=n["pitch"] + shift) for n in scr], bp, max_offset=0.3, tol=0.05)
            rec["offset_s"] = est["offset_s"]
            for n in scr:
                n["t"] = round(n["t"] + est["offset_s"], 4)
            notes.sort(key=lambda n: (n["t"], n["pitch"]))
        rr = fg.runs(notes, RUN_GAP, MIN_RUN)
        rec["stats"] = {"tab_notes": sum(r.get("kind") == "tab_note" for r in rows), "timed_attacks": len(notes),
                        "notes_in_runs": sum(len(r) for r in rr), "runs": len(rr), "pitch_offset": shift}
    true = [{k: n.get(k) for k in ("t", "pitch", "string", "fret", "dur", "ts", "shift", "technique")}
            for r in rr for n in r]
    rec["true"] = true
    rec["spans"] = [[round(r[0]["t"] - 0.1, 4), round(r[-1]["t"] + 0.1, 4)] for r in rr]
    rec["duration_s"] = rec["spans"][-1][1] if rr else 0.0
    rec["ts_counts"] = dict(Counter(n["ts"] for n in true))
    return rec


class DualCNN:
    """Both string CNNs on the same CQT features (features computed once per note)."""

    def __init__(self, paths: dict):
        import torch
        import train_string_model as tsm
        self.tsm, self.torch, self.models = tsm, torch, {}
        for k, p in paths.items():
            ck = torch.load(p, map_location="cpu")
            m = tsm.make_model(ck["n_bins"])
            m.load_state_dict(ck["state_dict"])
            self.models[k] = m.eval()

    def probs(self, notes, audio) -> dict:
        """notes: {t, pitch (written), shift}; -> {key: list of 6 probs or None per note}."""
        tsm, torch = self.tsm, self.torch
        n_clip = int(tsm.CLIP_S * tsm.SR)
        out = {k: [None] * len(notes) for k in self.models}
        idx, X, M, K = [], [], [], []
        for i, n in enumerate(notes):
            o = te.positions_for(n["pitch"], "standard", 0, 22)
            if not o:
                continue
            if len(o) == 1:
                for k in out:
                    out[k][i] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
                continue
            s0 = int((n["t"] - tsm.PRE_S) * tsm.SR)
            clip = audio[max(0, s0): max(0, s0) + n_clip]
            if len(clip) < n_clip:
                clip = np.pad(clip, (0, n_clip - len(clip)))
            valid = {s for s, _ in o}
            idx.append(i); X.append(tsm.features(clip.astype(np.float32))); M.append(n["pitch"] + (n.get("shift") or 0))
            K.append([s in valid for s in range(1, 7)])
        if idx:
            X, M, K = np.stack(X), np.array(M), np.array(K)
            with torch.no_grad():
                for k, m in self.models.items():
                    ps = []
                    for b in range(0, len(idx), 256):
                        lg = m(torch.tensor(X[b:b + 256]), torch.tensor(M[b:b + 256], dtype=torch.long),
                               torch.tensor(K[b:b + 256], dtype=torch.bool))
                        ps.append(torch.softmax(lg, 1).numpy())
                    for i, pr in zip(idx, np.concatenate(ps)):
                        out[k][i] = [round(float(x), 5) for x in pr]
        return out


def cmd_data(a):
    import torch
    torch.set_num_threads(a.threads)
    k, m = (int(x) for x in a.shard.split("/"))
    VCACHE.mkdir(parents=True, exist_ok=True)
    j = frozen_ids()
    infos = [dict(r, side=s) for s in ("train", "dev", "test") for r in j["accepted"][s]]
    have = {r["video_id"] for r in infos}
    if IDS_C_FILE.exists():
        infos += [dict(r, side="train") for r in json.loads(IDS_C_FILE.read_text())["train"] if r["video_id"] not in have]
    if a.ids:
        infos = [r for r in infos if r["video_id"] in set(a.ids.split(","))]
    infos = [r for i, r in enumerate(sorted(infos, key=lambda r: r["video_id"])) if i % m == k]
    cnn = DualCNN({"cnn": CNN_OLD, "cnn21": CNN_NEW})
    for info in infos:
        vid = info["video_id"]
        out = VCACHE / f"{vid}.json"
        if out.exists() and not a.force:
            continue
        t0 = time.time()
        rec = parse(vid, info)
        rec["side"] = info["side"]
        audio = next((p for p in (AUDIO / f"{vid}.m4a", AUDIO / f"{vid}.webm") if p.exists()), None)
        rec["audio"] = audio is not None
        if rec["true"] and audio is not None:
            au = cnn.tsm.load_audio(audio)
            pr = cnn.probs(rec["true"], au)
            for key, ps in pr.items():
                for n, p in zip(rec["true"], ps):
                    n[key] = p
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.rename(out)
        log(f"{vid} {info['side']} {info['channel']}: {len(rec['true'])} notes, {len(rec['spans'])} runs, "
            f"audio {rec['audio']} ({time.time() - t0:.0f}s)")


def cmd_gs_cnn21(a):
    """`cnn21` for GuitarSet true notes, in the order of the round-1 cache (sorted by t, pitch)."""
    import torch
    torch.set_num_threads(a.threads)
    GS_CNN21.mkdir(parents=True, exist_ok=True)
    cnn = DualCNN({"cnn21": CNN_NEW})
    gs = GH / "gta-features/data/guitarset/audio_mono-mic"
    for d in sorted(T.load_data().values(), key=lambda d: d["file"]):
        out = GS_CNN21 / f"{d['file']}.json"
        if out.exists():
            continue
        au = cnn.tsm.load_audio(gs / f"{d['file']}_mic.wav")
        ps = cnn.probs([dict(n, shift=0) for n in d["true"]], au)["cnn21"]
        out.write_text(json.dumps({"tp": [[n["t"], n["pitch"]] for n in d["true"]], "cnn21": ps}))
    log("gs-cnn21 done")


# --------------------------------------------------------------------------- loading
_V = None
_WANT = None   # sides to keep in memory (None = all); dev/test runs set it to stay small


def videos() -> dict:
    global _V
    if _V is None:
        _V = {}
        sd = side_of()
        for f in sorted(VCACHE.glob("*.json")):
            if not tab_io.is_video_file(f):   # ids may start with "_" (old bug: they were skipped)
                continue
            d = json.loads(f.read_text())
            if d["file"] not in sd:
                if d["file"] in corrected_ids():
                    d["corrected_only"] = True    # train video added for the corrected retrain only
                else:
                    continue
            else:
                assert d["side"] == sd[d["file"]], d["file"]
            if _WANT and d["side"] not in _WANT:
                continue
            d["true"].sort(key=lambda n: (n["t"], n["pitch"]))
            _V[d["file"]] = d
    return _V


_GS = False


def guitarset(players) -> list[dict]:
    global _GS
    if not _GS:
        for d in T.load_data().values():
            f = GS_CNN21 / f"{d['file']}.json"
            if f.exists():
                j = json.loads(f.read_text())
                assert [[n["t"], n["pitch"]] for n in d["true"]] == j["tp"], d["file"]
                for n, p in zip(d["true"], j["cnn21"]):
                    n["cnn21"] = p
            d.setdefault("channel", "GuitarSet")
            d["side_gs"] = "train" if d["player"] in T.SPLIT["train"] else "dev" if d["player"] in T.SPLIT["dev"] else "test"
        _GS = True
    return [d for d in T.load_data().values() if d["player"] in players]


def lessons(side, audio_only=False) -> list[dict]:
    return [d for d in videos().values() if d["side"] == side and d["true"] and (d.get("audio") or not audio_only)
            and not d.get("corrected_only")]


def curve_order() -> list[dict]:
    """Train lesson videos in a fixed order (sha256 of 'pm-r2-curve:<id>'); curve subsets are prefixes (nested)."""
    return sorted(lessons("train"), key=lambda d: hashlib.sha256(("pm-r2-curve:" + d["file"]).encode()).hexdigest())


def train_files(point: str, balance: str | None = None, corrected: bool = False) -> list[dict]:
    units = curve_order()
    if corrected:   # label_usable != 0 train videos at LABEL_COMMIT (incl. videos added since 40a91e0)
        ids = corrected_ids()
        units = sorted((d for d in videos().values() if d["file"] in ids and d["true"]),
                       key=lambda d: hashlib.sha256(("pm-r2-curve:" + d["file"]).encode()).hexdigest())
    pick = units[: round(POINTS[point] * len(units))]
    gs = guitarset(T.SPLIT["train"])
    fs = gs + pick
    for d in fs:
        d["_weight"] = 1.0
    if balance:
        by = defaultdict(int)
        for d in fs:
            by[d.get("channel", "GuitarSet")] += len(d["true"])
        for d in fs:
            nc = by[d.get("channel", "GuitarSet")]
            # sampling weight per note: cap -> each channel contributes at most CAP notes' worth; sqrt -> ~sqrt(n_c)
            d["_weight"] = min(1.0, BAL_CAP / nc) if balance == "cap" else 1.0 / np.sqrt(nc) * 100.0
    return fs


BAL_CAP = 10000


def dev_sets() -> dict:
    return {"guitarset": guitarset(T.SPLIT["dev"]), "lessons": lessons("dev", audio_only=True)}


def test_sets() -> dict:
    return {"guitarset": guitarset(T.SPLIT["test"]), "lessons": lessons("test", audio_only=True)}


def cmd_summary(a):
    sd = side_of()
    out = {}
    v = videos()
    for s in ("train", "dev", "test"):
        acc = [r["video_id"] for r in frozen_ids()["accepted"][s]]
        used = [x for x in acc if x in v and v[x]["true"]]
        why = {x: ("not cached" if x not in v else v[x].get("missing") or "no timed run >= 8 notes") for x in acc
               if x not in used}
        noaudio = [x for x in used if not v[x].get("audio")]
        out[s] = {"accepted": len(acc), "used": len(used), "used_ids": used, "excluded": why,
                  "used_without_audio": noaudio, "notes": sum(len(v[x]["true"]) for x in used),
                  "channels": dict(Counter(v[x]["channel"] for x in used)),
                  "notes_by_channel": dict(Counter({c: sum(len(v[x]["true"]) for x in used if v[x]["channel"] == c)
                                                    for c in {v[x]["channel"] for x in used}}).most_common()),
                  "styles": dict(Counter(v[x]["style"] for x in used)),
                  "timing_sources": dict(sum((Counter(v[x]["ts_counts"]) for x in used), Counter()))}
    check_disjoint({s: out[s]["used_ids"] for s in out})
    assert all(sd[x] == s for s in out for x in out[s]["used_ids"])
    gs = {s: {"players": T.SPLIT[s], "files": len(guitarset(T.SPLIT[s])),
              "notes": sum(len(d["true"]) for d in guitarset(T.SPLIT[s]))} for s in ("train", "dev", "test")}
    res = load_out()
    res["data"] = {"lessons": out, "guitarset": gs, "gta_data_commit": frozen_ids()["gta_data_commit"],
                   "ids_file": str(IDS_FILE.relative_to(ROOT))}
    save_out(res)
    for s in out:
        log(f"{s}: {out[s]['used']}/{out[s]['accepted']} videos, {out[s]['notes']} notes, {len(out[s]['channels'])} channels; "
            f"no audio {len(out[s]['used_without_audio'])}")


def r1_seen() -> dict:
    """Lesson videos the round-1 export learned from or was tuned on (superset: train pool, early-stopping and
    selection dev videos), and the lessons whose silver labels trained the round-1 string CNN."""
    cur = json.loads((ROOT / "results/playing-model-curve.json").read_text())
    reg = json.loads((ROOT / "results/playing-model-screen.json").read_text())["training_regimes"]
    seen_train = set(cur["points"]["p100"]["videos"]) | set(reg["screen_train_videos"]) | set(reg["gz2h_train_videos"])
    seen_dev = set(reg["screen_dev_videos"]) | set(reg["gz2h_dev_videos"]) | \
        {v for s in cur["selection"]["dev_sources"].values() if isinstance(s.get("videos"), list) for v in s["videos"]}
    return {"playing_model_train": seen_train, "playing_model_dev": seen_dev, "cnn_r1_silver": silver_ids()}


def silver_ids() -> set:
    return {json.loads(l)["video_id"] for l in (GH / "gta-features/data/silver/fewshot.jsonl").read_text().splitlines()
            if l.strip()}


def cmd_contamination(a):
    s = r1_seen()
    used = {x: d["side"] for x, d in videos().items() if d["true"]}
    sp = json.loads((SNAP / "split_v2_40a91e0.json").read_text())
    full_side = check_disjoint({k: sp[k] for k in ("train", "dev", "test")})
    new_cnn = {v for v in silver_ids() if full_side.get(v) == "train"}   # what --only-ids kept
    out = {}
    for k, ids in s.items():
        out[k] = {"ids": len(ids),
                  **{f"in_v21_{side}_used": sorted(v for v in ids if used.get(v) == side) for side in ("test", "dev")}}
    out["cnn_v21_silver_lessons"] = {"ids": len(new_cnn), "in_v21_test_or_dev_used": sorted(
        v for v in new_cnn if used.get(v) in ("test", "dev"))}
    assert not out["cnn_v21_silver_lessons"]["in_v21_test_or_dev_used"]
    r1_any = s["playing_model_train"] | s["playing_model_dev"]
    out["round1_unseen_test_ids"] = sorted(v for v, side in used.items() if side == "test" and v not in r1_any
                                           and v not in s["cnn_r1_silver"])
    out["note"] = ("round 1 = models/playing_model_r1 (nn_d[pool]+cnn+hmm) with the round-1 string CNN. Its numbers on "
                   "all v2.1 test videos are not a clean baseline: it trained on some of them, and its CNN trained on "
                   "the silver labels of others. round1_unseen_test_ids = test videos neither saw.")
    res = load_out()
    res["contamination"] = out
    save_out(res)
    log(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in out.items()}, default=str)[:3000])


def load_out() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_out(res):
    OUT.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- 3. HMM costs and training
def hmm_name(point, key=""):
    return f"r2_{point}{key}"


def cmd_hmm(a):
    """Learned costs per curve point (hard EM on that point's train notes). w_trans and w_extra (CNN weight of
    hmm+cnn21) are tuned on dev at p100 and reused for every point."""
    devs = dev_sets()
    for pt in POINTS:
        if T.hmm_path(hmm_name(pt)).exists() and not a.force:
            continue
        fs = train_files(pt)
        t0 = time.time()
        # frets 23-24 occur in screen tabs; the hand model covers 0..22, so those notes are left out of the fit
        L = fg.fit_hand_costs([[n for n in d["true"] if n["fret"] <= fg.MAX_FRET] for d in fs])
        L.name = f"learned[{hmm_name(pt)}]"
        L.meta.update(point=pt, train_files=len(fs), train_notes=sum(len(d["true"]) for d in fs),
                      notes_fret_gt_22_left_out=sum(n["fret"] > fg.MAX_FRET for d in fs for n in d["true"]))
        T.hmm_path(hmm_name(pt)).write_text(json.dumps(L.to_json()))
        log(f"hmm {pt}: {len(fs)} files, {L.meta['train_notes']} notes ({time.time() - t0:.0f}s)")
    L = T.load_costs(hmm_name("p100"))
    tune = {}
    for w in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
        L.w_trans = w
        tune[w] = dev_score(lambda d, ns: fg.decode(ns, L), devs)
    wt = max(tune, key=lambda w: tune[w]["score"])
    Lc = fg.HandCosts.from_json(L.to_json()); Lc.w_trans = wt
    tune_c = {}
    for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        Lc.w_extra = w
        tune_c[w] = dev_score(lambda d, ns: fg.decode(ns, Lc, extra=T.neg_cnn(ns, "cnn21")), devs)
    we = max(tune_c, key=lambda w: tune_c[w]["score"])
    for pt in POINTS:
        c = T.load_costs(hmm_name(pt))
        c.w_trans, c.w_extra = wt, we
        T.hmm_path(hmm_name(pt)).write_text(json.dumps(c.to_json()))
    dv = json.loads(DEV_OUT.read_text()) if DEV_OUT.exists() else {}
    dv["hmm_tuning"] = {"w_trans_dev": {str(k): v for k, v in tune.items()}, "w_trans": wt,
                        "w_extra_cnn21_dev": {str(k): v for k, v in tune_c.items()}, "w_extra": we}
    DEV_OUT.write_text(json.dumps(dv, indent=1))
    log(f"hmm tuning: w_trans {wt} w_extra {we}")


def ck_tag(point, balance=None):
    return f"r2_{point}" + (f"_bal{balance}" if balance else "")


def cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    fs = train_files(a.point, a.balance, corrected=a.corrected)
    dvf = dev_sets()["guitarset"] + dev_sets()["lessons"]
    r = T.train_nn(a.variant, a.seed, None, None, ("r2c_" + a.point) if a.corrected else ck_tag(a.point, a.balance),
                   device="cpu", quiet=False,
                   train_files=fs, dev_files=dvf)
    log(f"train {ck_tag(a.point, a.balance)} {a.variant} s{a.seed}: best {r['best']} epochs {r['epochs_run']} "
        f"({r['train_files']} files, {r['train_notes']} notes)")


# --------------------------------------------------------------------------- decoding and scoring
def pos_counts(dec, files) -> tuple[int, int]:
    k = n = 0
    for d in files:
        ns = [{x: m.get(x) for x in ("t", "pitch", "dur", "cnn", "cnn21")} for m in d["true"]]
        out = dec(d, ns)
        for m, p in zip(d["true"], out):
            n += 1
            k += p is not None and (m["string"], m["fret"]) == tuple(p)
    return k, n


def dev_score(dec, devs) -> dict:
    """Selection score: mean of GuitarSet player 04 and pooled lesson-dev exact accuracy (each weight 1/2)."""
    per = {}
    for s, fs in devs.items():
        k, n = pos_counts(dec, fs)
        per[s] = {"k": k, "n": n, "p": round(k / max(1, n), 4)}
    return {"score": round((per["guitarset"]["p"] + per["lessons"]["p"]) / 2, 4), **per}


_LP = {}


def lp_cached(tag, variant, seeds, d, ns):
    """Seed-ensemble (or single-seed) BiGRU log-probabilities for a record, cached in memory."""
    k = (tag, variant, tuple(seeds), d["file"])
    if k not in _LP:
        ms = [T.nn_model(tag, variant, s) for s in seeds]
        _LP[k] = T.nn_logp(ms, ns, T.VARIANTS[variant]["cnn"], T.VARIANTS[variant].get("key", "cnn"))
    return _LP[k]


def full_decoder(tag, variant, seeds, hmm: fg.HandCosts | None, lam, cnn_w, cnn_key="cnn21", hmm_on=True):
    """lam * -log p_nn + cnn_w * -log p_cnn as extra costs in the hand HMM (cnn_w = 0: no direct CNN term).
    hmm_on=False: no hand model; per event the best distinct-string assignment under the NN (+ CNN) scores."""
    def dec(d, ns):
        extra = np.zeros((len(ns), 7))
        if variant:
            lp = lp_cached(tag, variant, seeds, d, ns)
            extra += lam * np.where(np.isfinite(lp), -lp, 1e9)
        if cnn_w:
            extra += cnn_w * T.neg_cnn(ns, cnn_key)
        if not hmm_on:
            return fg.decode_events_only(ns, -extra)
        c = fg.HandCosts.from_json(hmm.to_json())
        c.w_extra = 1.0
        return fg.decode(ns, c, extra=extra)
    return dec


def seeds_of(tag, variant):
    return [s for s in T.SEEDS if (T.CK / tag / f"{variant}-s{s}" / "best.pt").exists()]


def tune_full(tag, variant, seeds, hmm, devs, cnn_key="cnn21", lam_grid=LAM_GRID, w_grid=CNNW_GRID):
    grid = {}
    for lam in (lam_grid if variant else (0.0,)):
        for w in w_grid:
            grid[f"{lam}|{w}"] = dev_score(full_decoder(tag, variant, seeds, hmm, lam, w, cnn_key), devs)
    best = max(grid, key=lambda k: grid[k]["score"])
    lam, w = (float(x) for x in best.split("|"))
    return {"lambda": lam, "cnn_weight": w, "dev": grid[best], "grid": {k: v["score"] for k, v in grid.items()}}


R1_DIR = ROOT / "models/playing_model_r1"


def r1_decoder():
    """The round-1 export (models/playing_model_r1: nn_d[pool]+cnn+hmm with the round-1 CNN), its own settings."""
    from tutortab import fingering_nn as fnn
    cfg = json.loads((R1_DIR / "config.json").read_text())
    ms = [fnn.load(R1_DIR / c)[0] for c in cfg["checkpoints"]]
    hmm = fg.HandCosts.from_json(json.loads((R1_DIR / cfg["hmm"]).read_text()))
    cache = {}

    def dec(d, ns):
        if d["file"] not in cache:
            cache[d["file"]] = T.nn_logp(ms, ns, True, "cnn")
        lp = cache[d["file"]]
        c = fg.HandCosts.from_json(hmm.to_json())
        c.w_extra = 1.0
        extra = cfg["lambda"] * np.where(np.isfinite(lp), -lp, 1e9) + cfg["cnn_weight"] * T.neg_cnn(ns, "cnn")
        return fg.decode(ns, c, extra=extra)
    return dec, cfg


def baseline_decoders() -> dict:
    bl = T.baseline_decoders()
    hs = fg.HandCosts.hand_set()
    L = T.load_costs(hmm_name("p100"))

    def argmax(key):
        def dec(d, ns):
            return bl["string_cnn"]([dict(n, cnn=n.get(key)) for n in ns])
        return dec
    return {"lowest_fret": lambda d, ns: bl["lowest_fret"](ns),
            "hmm_hand_set": lambda d, ns: fg.decode(ns, hs),
            "hmm_learned[v2.1 train]": lambda d, ns: fg.decode(ns, L),
            "string_cnn_r1(argmax)": argmax("cnn"), "string_cnn_v21(argmax)": argmax("cnn21"),
            "hmm_learned[v2.1 train]+cnn_v21": lambda d, ns: fg.decode(ns, L, extra=T.neg_cnn(ns, "cnn21"))}


def score_records(dec, files) -> dict:
    """Per-file compact harness scores (given the true notes, offset 0) + per-note rows for breakdowns."""
    from run_tab_baseline import compact
    per, notes = [], []
    for d in files:
        ns = [{x: m.get(x) for x in ("t", "pitch", "dur", "cnn", "cnn21")} for m in d["true"]]
        out = dec(d, ns)
        pred = [dict(t=n["t"], pitch=n["pitch"], dur=n.get("dur"), string=(p[0] if p else None),
                     fret=(p[1] if p else None)) for n, p in zip(ns, out)]
        ref = T.ref_tab(d)
        c = compact(te.evaluate(ref, te.make_tab(pred, video_id=d["file"], source="pred", full_spans=None, sparse=False),
                                offset=0.0))
        c.update(file=d["file"], channel=d.get("channel", "GuitarSet"), style=d.get("style"), mode=d.get("mode"))
        c["pos_exact"] = c["position"]["exact"]
        per.append(c)
        for m, p in zip(d["true"], out):
            notes.append({"file": d["file"], "ok": p is not None and (m["string"], m["fret"]) == tuple(p),
                          "ts": m.get("ts", "guitarset"), "fret": m["fret"]})
    return {"per_file": per, "notes": notes}


def _ref(d):
    if "spans" in d:
        return te.make_tab(d["true"], video_id=d["file"], source="screen_labels", full_spans=d["spans"], sparse=False)
    return te.make_tab(d["true"], video_id=d["file"], source="guitarset", full_spans=[[0.0, d["duration_s"]]], sparse=False)


T.ref_tab = _ref


def boot(per, key="pos_exact"):
    return T.bootstrap(per, key) if per else None


def test_groups(per) -> dict:
    """GuitarSet 05; each held-out channel; other test channels pooled; all lessons pooled; per style."""
    out = {"guitarset_05": boot([p for p in per if p["channel"] == "GuitarSet"])}
    les = [p for p in per if p["channel"] != "GuitarSet"]
    for ch in HELDOUT:
        out[f"heldout:{ch}"] = boot([p for p in les if p["channel"] == ch])
    out["heldout_4_pooled"] = boot([p for p in les if p["channel"] in HELDOUT])
    out["other_test_channels_pooled"] = boot([p for p in les if p["channel"] not in HELDOUT])
    out["all_lessons"] = boot(les)
    out.update({k: v for k, v in usable_groups(per).items() if k != "videos"})
    for st in sorted({p["style"] for p in les}):
        out[f"style:{st}"] = boot([p for p in les if p["style"] == st])
    for g in out.values():
        if g:
            g["videos"] = None
    for k in out:
        if out[k]:
            out[k]["videos"] = _count_videos(k, per)
    return out


def _count_videos(k, per):
    les = [p for p in per if p["channel"] != "GuitarSet"]
    if k == "guitarset_05":
        return sum(p["channel"] == "GuitarSet" for p in per)
    if k.startswith("heldout:"):
        return sum(p["channel"] == k[8:] for p in les)
    if k == "heldout_4_pooled":
        return sum(p["channel"] in HELDOUT for p in les)
    if k == "other_test_channels_pooled":
        return sum(p["channel"] not in HELDOUT for p in les)
    if k == "all_lessons":
        return len(les)
    if k.startswith("style:"):
        return sum(p["style"] == k[6:] for p in les)


def usable_groups(per) -> dict:
    u = usable_map()
    les = [p for p in per if p["channel"] != "GuitarSet"]
    return {"lessons_label_usable": boot([p for p in les if u.get(p["file"]) == "1"]),
            "lessons_label_not_usable": boot([p for p in les if u.get(p["file"]) == "0"]),
            "lessons_label_unchecked": boot([p for p in les if u.get(p["file"], "") == ""]),
            "videos": {k: sum(u.get(p["file"], "") == k for p in les) for k in ("1", "0", "")}}


def dev_groups(per) -> dict:
    out = {"guitarset_04": boot([p for p in per if p["channel"] == "GuitarSet"]),
           "lessons": boot([p for p in per if p["channel"] != "GuitarSet"]), **usable_groups(per)}
    for ch in sorted({p["channel"] for p in per if p["channel"] != "GuitarSet"}):
        out[f"channel:{ch}"] = boot([p for p in per if p["channel"] == ch])
    return out


def playability(per) -> dict:
    from run_tab_baseline import pool_compact
    les = [p for p in per if p["channel"] != "GuitarSet"]
    gs = [p for p in per if p["channel"] == "GuitarSet"]
    return {"lessons": pool_compact(les).get("playability_pred") if les else None,
            "guitarset": pool_compact(gs).get("playability_pred") if gs else None}


def by_timing(notes) -> dict:
    g = defaultdict(lambda: [0, 0])
    for n in notes:
        b = "guitarset" if n["ts"] == "guitarset" else "screen_timed" if n["ts"] in SCREEN_TS else "audio_aligned"
        g[b][0] += n["ok"]; g[b][1] += 1
    return {b: te.prop(k, n) for b, (k, n) in g.items()}


# --------------------------------------------------------------------------- 4. dev: every choice
def cmd_dev(a):
    global _WANT
    _WANT = {"dev"}
    devs = dev_sets()
    dv = json.loads(DEV_OUT.read_text()) if DEV_OUT.exists() else {}
    rows = dv.setdefault("rows", {})
    done = set(rows) if not a.force else set()

    def put(name, dec, cfg):
        if name in done:
            return
        sc = score_records(dec, devs["guitarset"] + devs["lessons"])
        seen = set().union(*r1_seen().values())
        rows[name] = {"cfg": cfg, "dev_score": dev_score(dec, devs)["score"], "groups": dev_groups(sc["per_file"]),
                      "by_timing": by_timing(sc["notes"]),
                      "by_timing_usable": by_timing([n for n in sc["notes"] if usable_map().get(n["file"]) == "1"]),
                      "lessons_round1_unseen": boot([p for p in sc["per_file"] if p["channel"] != "GuitarSet"
                                                     and p["file"] not in seen])}
        DEV_OUT.write_text(json.dumps(dv, indent=1))
        log(f"dev {name}: {rows[name]['dev_score']} GS04 {rows[name]['groups']['guitarset_04']['p']} "
            f"lessons {rows[name]['groups']['lessons']['p']}")

    for name, dec in baseline_decoders().items():
        put(f"baseline/{name}", dec, {})
    if R1_DIR.exists():
        d1, c1 = r1_decoder()
        put("round1_export", d1, c1)
    tuned = dv.setdefault("tuned", {})
    for pt in POINTS:
        hmm = T.load_costs(hmm_name(pt))
        for variant in ("d21", "c"):
            for bal in (None, "cap", "sqrt", "corrected"):
                tag = f"r2c_{pt}" if bal == "corrected" else ck_tag(pt, bal)   # corrected: label-usable retrain
                seeds = seeds_of(tag, variant)
                if not seeds or (variant == "c" and pt != "p100") or (bal and pt != "p100"):
                    continue
                key = f"{tag}/{variant}/s{''.join(map(str, seeds))}"
                if key not in tuned or a.force:
                    wg = CNNW_GRID if variant == "d21" else (0.0,)   # notes-only: no audio at all
                    tuned[key] = tune_full(tag, variant, seeds, hmm, devs, w_grid=wg)
                    DEV_OUT.write_text(json.dumps(dv, indent=1))
                    log(f"tuned {key}: lambda {tuned[key]['lambda']} cnn_w {tuned[key]['cnn_weight']} "
                        f"dev {tuned[key]['dev']['score']}")
                t = tuned[key]
                put(key, full_decoder(tag, variant, seeds, hmm, t["lambda"], t["cnn_weight"]),
                    {"tag": tag, "variant": variant, "seeds": seeds, "lambda": t["lambda"], "cnn_weight": t["cnn_weight"]})
                if pt == "p100" and not bal:
                    # ablations on the same models, each re-tuned on dev
                    if variant == "d21":
                        k2 = key + "/no_direct_cnn"
                        if k2 not in tuned:
                            tuned[k2] = tune_full(tag, variant, seeds, hmm, devs, w_grid=(0.0,))
                        put(k2, full_decoder(tag, variant, seeds, hmm, tuned[k2]["lambda"], 0.0),
                            {"lambda": tuned[k2]["lambda"], "cnn_weight": 0.0})
                    for w in ((0.0, t["cnn_weight"]) if variant == "d21" else (0.0,)):
                        put(key + f"/no_hmm/cnn_w{w}", full_decoder(tag, variant, seeds, None, 1.0, w, hmm_on=False),
                            {"hmm": False, "cnn_weight": w})
                if len(seeds) > 1:
                    for s in seeds:
                        put(f"{tag}/{variant}/s{s}", full_decoder(tag, variant, [s], hmm, t["lambda"], t["cnn_weight"]),
                            {"tag": tag, "variant": variant, "seeds": [s], "lambda": t["lambda"],
                             "cnn_weight": t["cnn_weight"], "note": "ensemble's lambda / cnn_weight"})
    DEV_OUT.write_text(json.dumps(dv, indent=1))


# --------------------------------------------------------------------------- 5. test once
def cmd_test(a):
    global _WANT
    _WANT = {"test"}
    dv = json.loads(DEV_OUT.read_text())
    ts = test_sets()
    files = ts["guitarset"] + ts["lessons"]
    res = load_out()
    names = a.rows.split(",") if a.rows else list(dv["rows"])
    out = res.get("test", {}) if a.keep else {}
    decs = baseline_decoders()
    unseen = set(res["contamination"]["round1_unseen_test_ids"])
    for name in names:
        cfg = dv["rows"][name]["cfg"]
        if name.startswith("baseline/"):
            dec = decs[name.split("/", 1)[1]]
        elif name == "round1_export":
            dec = r1_decoder()[0]
        else:
            tag, variant = name.split("/")[0], name.split("/")[1]
            pt = tag.split("_")[1]
            hmm = T.load_costs(hmm_name(pt))
            seeds = [int(c) for c in name.split("/")[2][1:]]
            if "/no_hmm/" in name:
                dec = full_decoder(tag, variant, seeds, None, 1.0, cfg["cnn_weight"], hmm_on=False)
            else:
                dec = full_decoder(tag, variant, seeds, hmm, cfg["lambda"], cfg["cnn_weight"])
        t0 = time.time()
        sc = score_records(dec, files)
        out[name] = {"cfg": cfg, "groups": test_groups(sc["per_file"]), "playability": playability(sc["per_file"]),
                     "by_timing": by_timing(sc["notes"]),
                     "by_timing_lessons": by_timing([n for n in sc["notes"] if n["ts"] != "guitarset"]),
                     "by_timing_usable": by_timing([n for n in sc["notes"] if usable_map().get(n["file"]) == "1"]),
                     "round1_unseen_lessons": boot([p for p in sc["per_file"] if p["file"] in unseen]),
                     "fret_gt_22_notes": te.prop(sum(n["ok"] for n in sc["notes"] if n["fret"] > fg.MAX_FRET),
                                                 sum(n["fret"] > fg.MAX_FRET for n in sc["notes"])),
                     "per_video": {p["file"]: [p["pos_exact"]["k"], p["pos_exact"]["n"]] for p in sc["per_file"]
                                   if p["channel"] != "GuitarSet"}}
        res["test"] = out
        save_out(res)
        g = out[name]["groups"]
        log(f"test {name}: GS05 {g['guitarset_05']['p']} lessons {g['all_lessons']['p']} heldout "
            f"{g['heldout_4_pooled']['p']} other {g['other_test_channels_pooled']['p']} ({time.time() - t0:.0f}s)")
    from run_tab_baseline import compact, pool_compact
    per = [dict(compact(te.evaluate(T.ref_tab(d), T.ref_tab(d), offset=0.0)), channel=d.get("channel", "GuitarSet"))
           for d in files]
    res["human_playability_test"] = {
        "lessons": pool_compact([p for p in per if p["channel"] != "GuitarSet"]).get("playability_ref"),
        "guitarset": pool_compact([p for p in per if p["channel"] == "GuitarSet"]).get("playability_ref")}
    save_out(res)


# --------------------------------------------------------------------------- 6. export
def cmd_export(a):
    import shutil
    dv = json.loads(DEV_OUT.read_text())
    name = a.name
    cfg = dv["rows"][name]["cfg"]
    tag, variant, seeds = cfg["tag"], cfg["variant"], cfg["seeds"]
    dst = ROOT / "models/playing_model"
    assert R1_DIR.exists(), "copy round 1 to models/playing_model_r1 first"
    for f in dst.glob("*.pt"):   # hmm_learned.json (GuitarSet decoder for the `hmm_learned` predictor) stays
        f.unlink()
    cks = []
    for s in seeds:
        n = f"{variant}-r2-s{s}.pt"
        shutil.copy(T.CK / tag / f"{variant}-s{s}" / "best.pt", dst / n)
        cks.append(n)
    pt = tag.split("_")[1]
    shutil.copy(T.hmm_path(hmm_name(pt)), dst / "hmm.json")
    shutil.copy(CNN_NEW, dst / "string_cnn.pt")
    conf = {"name": name, "variant": "d", "use_cnn": True, "lambda": cfg["lambda"], "cnn_weight": cfg["cnn_weight"],
            "checkpoints": cks, "hmm": "hmm.json", "cnn_model": "string_cnn.pt",
            "cnn_note": "string CNN retrained on the silver labels of split v2.1 train-side lessons only (same recipe "
                        "as gta-features/models/string_cnn.pt); untracked like the .pt checkpoints. tab_predict."
                        "PlayingModel loads it from this folder (cnn_model); the BiGRU was trained on its probabilities.",
            "trained_on": (f"GuitarSet players 00-03 + split v2.1 train lesson videos with label_usable != 0 at gta-data "
                           f"{LABEL_COMMIT} ({len(corrected_ids())} ids in data/eval/playing_model_r2c_ids.json; "
                           f"readers' corrected shifts)") if tag.startswith("r2c_") else
                          (f"GuitarSet players 00-03 + split v2.1 train lesson videos ({len(curve_order())} videos; "
                           f"ids in data/eval/playing_model_r2_ids.json, gta-data {frozen_ids()['gta_data_commit'][:7]})"),
            "chosen_on": "split v2.1 dev: mean of GuitarSet player 04 and pooled lesson-dev exact accuracy",
            "dev": dv["rows"][name]["dev_score"], "created": time.strftime("%Y-%m-%d"), "round": 2}
    (dst / "config.json").write_text(json.dumps(conf, indent=1))
    log(f"exported {name} -> {dst}")


# --------------------------------------------------------------------------- 7. tables for the report
def _g(blk, key):
    g = blk.get(key) if blk else None
    return None if not g else {k: g[k] for k in ("k", "n", "p", "ci95_files", "videos") if k in g}


def cmd_tables(a):
    """Compact dev/test tables: rows, learning curve (ensemble + seed mean/sd), ablations."""
    dv = json.loads(DEV_OUT.read_text())
    res = load_out()
    tst = res.get("test", {})
    rows = {}
    for name, r in dv["rows"].items():
        t = tst.get(name, {})
        tg = t.get("groups", {})
        rows[name] = {"cfg": r["cfg"], "dev_score": r["dev_score"],
                      "dev": {k: _g(r["groups"], k) for k in ("guitarset_04", "lessons", "lessons_label_usable",
                                                               "lessons_label_not_usable", "lessons_label_unchecked")},
                      "dev_by_timing": r.get("by_timing"), "dev_by_timing_usable": r.get("by_timing_usable"),
                      "dev_lessons_round1_unseen": r.get("lessons_round1_unseen"),
                      "test": {k: _g(tg, k) for k in tg} if tg else None,
                      "test_by_timing_lessons": t.get("by_timing_lessons"), "test_by_timing_usable": t.get("by_timing_usable"),
                      "test_round1_unseen_lessons": t.get("round1_unseen_lessons"),
                      "test_fret_gt_22": t.get("fret_gt_22_notes"), "test_playability": t.get("playability")}
    def seedstats(prefix, part, key):
        xs = []
        for s in "012":
            r = rows.get(f"{prefix}/s{s}")
            if not r:
                continue
            blk = (r["dev"] if part == "dev" else r["test"]) or {}
            if blk.get(key):
                xs.append(blk[key]["p"])
        return {"mean": round(statistics.mean(xs), 4), "sd": round(statistics.pstdev(xs), 4), "min": min(xs),
                "max": max(xs), "seeds": len(xs)} if xs else None
    curve = {}
    for pt, tag in (("guitarset_only", "r2_gs"), ("p25", "r2_p25"), ("p50", "r2_p50"), ("p100", "r2_p100")):
        pre = f"{tag}/d21"
        ens = rows.get(f"{pre}/s012")
        if not ens:
            continue
        fs = train_files("p100" if pt == "guitarset_only" else pt) if pt != "guitarset_only" else train_files("gs")
        curve[pt] = {"train_lesson_videos": sum(d.get("channel") != "GuitarSet" for d in fs),
                     "train_lesson_notes": sum(len(d["true"]) for d in fs if d.get("channel") != "GuitarSet"),
                     "ensemble": {"dev_score": ens["dev_score"], "dev": ens["dev"], "test": ens["test"],
                                  "cfg": ens["cfg"]},
                     "seeds": {f"{part}:{k}": seedstats(pre, part, k) for part in ("dev", "test")
                               for k in (("guitarset_04", "lessons") if part == "dev" else
                                         ("guitarset_05", "all_lessons", "heldout_4_pooled",
                                          "other_test_channels_pooled", *[f"heldout:{c}" for c in HELDOUT]))}}
    res["tables"] = {"rows": rows, "learning_curve": curve,
                     "note": "dev_score = mean of GuitarSet 04 and pooled lesson-dev exact accuracy (given true notes). "
                             "Intervals: ci95_files = 2.5/97.5 percentiles of 2000 bootstrap resamples of videos."}
    save_out(res)
    log("tables written")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ids")
    p = sub.add_parser("data"); p.add_argument("--shard", default="0/1"); p.add_argument("--threads", type=int, default=3)
    p.add_argument("--force", action="store_true"); p.add_argument("--ids", default=None)
    p = sub.add_parser("gs-cnn21"); p.add_argument("--threads", type=int, default=3)
    sub.add_parser("summary")
    p = sub.add_parser("hmm"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("train"); p.add_argument("--point", default="p100"); p.add_argument("--variant", default="d21")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--balance", default=None)
    p.add_argument("--corrected", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p = sub.add_parser("dev"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("test"); p.add_argument("--rows", default=None); p.add_argument("--keep", action="store_true")
    p = sub.add_parser("export"); p.add_argument("--name", required=True)
    sub.add_parser("contamination"); sub.add_parser("ids-corrected"); sub.add_parser("tables")
    a = ap.parse_args()
    {"ids": cmd_ids, "data": cmd_data, "gs-cnn21": cmd_gs_cnn21, "summary": cmd_summary, "hmm": cmd_hmm,
     "train": cmd_train, "dev": cmd_dev, "test": cmd_test, "export": cmd_export,
     "contamination": cmd_contamination, "ids-corrected": cmd_ids_corrected, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    main()
