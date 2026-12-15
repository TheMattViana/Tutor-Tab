"""Playing model, round 3: retrain on the grown data-engine train set (619 usable videos) -> results/playing-model-r3.json.

    python scripts/playing_model_r3.py ids                  # freeze the r3 train list (gta-data f5c1f80); dev/test = round 2
    python scripts/playing_model_r3.py check                # song / channel overlap of train with dev and test
    python scripts/playing_model_r3.py data --shard 0/3     # per-video records + CQT features (train, dev, test, GuitarSet)
    python scripts/playing_model_r3.py cnn-train --fold all # screen-label string CNN (folds 0,1,2 for cross-fitting, all)
    python scripts/playing_model_r3.py cnn-infer            # `cnn3` probabilities (train: out-of-fold; others: fold all)
    python scripts/playing_model_r3.py hmm                  # hand-position costs refit per train set, tuned on dev
    python scripts/playing_model_r3.py train --set p100 --variant d3 --seed 0
    python scripts/playing_model_r3.py dev --rows ...       # every choice, on dev only
    python scripts/playing_model_r3.py lead                 # dev-only breakdown of lead errors
    python scripts/playing_model_r3.py test --row NAME      # test once, the dev-chosen model
    python scripts/playing_model_r3.py export --row NAME

Data (read only; nothing but ids and counts is committed):
- train ids: gta-data registry at DATA_COMMIT (git show; the live file keeps changing), split_v2.json (v2.2) at the
  same commit: train side, accepted == 1, label_usable != 0, with timed runs. Labels are the reader files on disk
  (gta-video / gta-printed screen_labels, as in round 2); their sha256 at parse time is recorded in the records.
- dev and test: exactly the round-2 records (outputs/cache/pm_r2/videos, the same notes, same CNN probabilities).
- the recipe is round 2c (scripts/playing_model_r2.py): parse, timing sources, runs, shift, BiGRU d21 (cnn21 input),
  hand-position HMM, lambda * -log p_nn + cnn_weight * -log p_cnn decoded jointly.
- new string CNN `cnn3`: same architecture as the round-1/2 CNN, trained on the screen-tab labels of r3 train videos
  only. Train-video probabilities are out-of-fold (3 folds by song group), so the BiGRU does not learn to over-trust
  a CNN that has seen the note; dev, test and GuitarSet use the model trained on all folds.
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
import playing_model_r2 as P2  # noqa: E402
import train_playing_model as T  # noqa: E402
from tutortab import fingering as fg  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402

GH = ROOT.parent
GTA_DATA = GH / "gta-data"
DATA_COMMIT = "f5c1f80"
IDS_FILE = ROOT / "data/eval/playing_model_r3_ids.json"
SNAP = ROOT / "outputs/cache/pm_r3"
VCACHE = SNAP / "videos"
FEATS = SNAP / "feats"
PROBS = SNAP / "probs"
CNN_DIR = SNAP / "cnn"
OUT = ROOT / "results/playing-model-r3.json"
DEV_OUT = SNAP / "dev.json"
HELDOUT = P2.HELDOUT
SCREEN_TS = P2.SCREEN_TS
CURVE_SALT = "pm-r3-curve:"
SETS = ("p100", "n224", "n400", "nostatic", "cap")
HMM_SETS = ("p100", "n224", "n400", "nostatic")
NOTE_KEYS = ("t", "pitch", "dur", "cnn", "cnn21", "cnn3")
T.VARIANTS["d21"] = dict(cnn=True, noise=None, bp=False, key="cnn21")
T.VARIANTS["d3"] = dict(cnn=True, noise=None, bp=False, key="cnn3")
T.VARIANTS["d21k"] = dict(cnn=True, noise=None, bp=False, key="cnn21", cont=True)   # + position-continuity features
T.VARIANTS["d3k"] = dict(cnn=True, noise=None, bp=False, key="cnn3", cont=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _git_show(commit, path):
    return subprocess.run(["git", "-C", str(GTA_DATA), "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout


# --------------------------------------------------------------------------- 1. ids
def round2_eval_ids() -> dict:
    """Round-2 dev / test ids exactly as scored in round 2 (records with notes and audio)."""
    out = {"dev": [], "test": []}
    for f in sorted(P2.VCACHE.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("side") in out and d["true"] and d.get("audio"):
            out[d["side"]].append(d["file"])
    return out


def cmd_ids(a):
    reg = list(csv.DictReader(_git_show(DATA_COMMIT, "data/registry/videos.csv").splitlines()))
    sp = json.loads(_git_show(DATA_COMMIT, "data/eval/split_v2.json"))
    side = P2.check_disjoint({k: sp[k] for k in ("train", "dev", "test")})
    acc = [r for r in reg if r.get("accepted") == "1"]
    tr = sorted((r for r in acc if side.get(r["video_id"]) == "train" and r.get("label_usable") != "0"),
                key=lambda r: r["video_id"])
    ev = round2_eval_ids()
    r2 = P2.frozen_ids()
    # dev/test stay round 2: every one of them is still dev/test in the snapshot split (videos never move)
    for s in ("dev", "test"):
        assert all(side.get(v) == s for v in ev[s]), s
    full = subprocess.run(["git", "-C", str(GTA_DATA), "rev-parse", DATA_COMMIT], capture_output=True, text=True,
                          check=True).stdout.strip()
    j = {"about": "Playing model round 3. train: split v2.2 train-side videos of the gta-data registry at the commit "
                  "below with accepted == 1 and label_usable != 0 (usable or unchecked). dev / test: exactly the "
                  "round-2 scored records (outputs/cache/pm_r2/videos; data/eval/playing_model_r2_ids.json at "
                  f"{r2['gta_data_commit'][:7]}), so numbers compare with round 2. `used` (after `data`) lists the "
                  "train ids with timed runs.",
         "gta_data_commit": full, "split_version": sp["version"], "heldout_channels": list(HELDOUT),
         "guitarset": {"train": T.SPLIT["train"], "dev": T.SPLIT["dev"], "test": T.SPLIT["test"]},
         "train": [{k: r[k] for k in ("video_id", "channel", "style", "layout", "reader", "shift_check", "label_usable")}
                   for r in tr],
         "dev": ev["dev"], "test": ev["test"],
         "counts": {"train_candidates": len(tr), "train_accepted_side": sum(side.get(r["video_id"]) == "train" for r in acc),
                    "dev": len(ev["dev"]), "test": len(ev["test"])}}
    IDS_FILE.write_text(json.dumps(j, indent=1))
    log(f"r3 ids at {full[:7]}: {j['counts']}")


def gta_data_split_v2():
    """gta-data's src/tutortab/split_v2.py, loaded under another package name (both repos call theirs tutortab)."""
    import importlib
    import importlib.util
    if "gtadata_tt" not in sys.modules:
        pk = GTA_DATA / "src/tutortab"
        spec = importlib.util.spec_from_file_location("gtadata_tt", pk / "__init__.py", submodule_search_locations=[str(pk)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gtadata_tt"] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module("gtadata_tt.split_v2")


def ids() -> dict:
    return json.loads(IDS_FILE.read_text())


def cmd_check(a):
    """Train vs dev/test: song keys (split_v2 song_link_keys + song_key on titles at DATA_COMMIT) and channels."""
    sv = gta_data_split_v2()
    reg = {r["video_id"]: r for r in csv.DictReader(_git_show(DATA_COMMIT, "data/registry/videos.csv").splitlines())}
    j = ids()
    used = set(j.get("used", [r["video_id"] for r in j["train"]]))
    sides = {"train": sorted(used), "dev": j["dev"], "test": j["test"]}
    keys = {}
    for s, vs in sides.items():
        for v in vs:
            k = sv.song_link_keys(reg[v]["title"])
            keys[v] = {f"{kind}:{x}" for kind in ("pair", "v2", "one") for x in k[kind]}
    out = {}
    for s in ("dev", "test"):
        idx = defaultdict(set)
        for v in sides[s]:
            for k in keys[v]:
                idx[k].add(v)
        hits = sorted({(v, k) for v in sides["train"] for k in keys[v] if k in idx})
        out[f"song_keys_train_vs_{s}"] = {"shared_keys": len({k for _, k in hits}),
                                          "train_videos": len({v for v, _ in hits}),
                                          "examples": [[v, k, sorted(idx[k])[:3]] for v, k in hits[:20]]}
        chs = {reg[v]["channel"] for v in sides[s]}
        shared = sorted(chs & {reg[v]["channel"] for v in sides["train"]})
        out[f"channels_shared_train_{s}"] = {"n": len(shared), "channels": shared}
    tr_ch = Counter(reg[v]["channel"] for v in sides["train"])
    out["heldout_channels_in_train"] = {c: tr_ch.get(c, 0) for c in HELDOUT}
    sp = json.loads(_git_show(DATA_COMMIT, "data/eval/split_v2.json"))
    add = sp.get("additions_v22", {})
    out["v22_added_channels"] = {c: {"side": v["side"], "train_videos_used": tr_ch.get(c, 0),
                                     "dev_or_test_videos": sum(reg[x]["channel"] == c for x in sides["dev"] + sides["test"])}
                                 for c, v in add.items()}
    out["note"] = ("Split v2 is song-disjoint across sides; whole-channel disjointness holds only for the four held-out "
                   "test channels and the v2.2 whole-channel additions. Other channels have videos on train and on "
                   "dev/test by design (different songs).")
    res = load_out()
    res["contamination"] = out
    save_out(res)
    log(json.dumps({k: (v if k.startswith("heldout") else {kk: vv for kk, vv in v.items() if kk != "examples"}
                        if isinstance(v, dict) else v) for k, v in out.items() if k != "v22_added_channels"}, default=str))


# --------------------------------------------------------------------------- 2. records + features
def label_path(vid, reader):
    return (P2.GZ_SL if reader == "gz2h" else P2.PR_SL) / f"{vid}.jsonl"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else ""


class Feat:
    """CQT features of the string CNN (train_string_model.features) and the cnn21 probabilities on them."""

    def __init__(self, with_cnn21=True):
        import torch
        import train_string_model as tsm
        self.tsm, self.torch = tsm, torch
        self.m = None
        if with_cnn21:
            ck = torch.load(P2.CNN_NEW, map_location="cpu")
            self.m = tsm.make_model(ck["n_bins"])
            self.m.load_state_dict(ck["state_dict"])
            self.m.eval()

    def run(self, notes, audio):
        """notes {t, pitch (written), shift} -> (idx of multi-position notes, X float16, midi, mask, cnn21 list)."""
        tsm, torch = self.tsm, self.torch
        n_clip = int(tsm.CLIP_S * tsm.SR)
        cnn21 = [None] * len(notes)
        idx, X, M, K = [], [], [], []
        for i, n in enumerate(notes):
            o = te.positions_for(n["pitch"], "standard", 0, 22)
            if not o:
                continue
            if len(o) == 1:
                cnn21[i] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
                continue
            s0 = int((n["t"] - tsm.PRE_S) * tsm.SR)
            clip = audio[max(0, s0): max(0, s0) + n_clip]
            if len(clip) < n_clip:
                clip = np.pad(clip, (0, n_clip - len(clip)))
            valid = {s for s, _ in o}
            idx.append(i); X.append(tsm.features(clip.astype(np.float32)).astype(np.float16))
            M.append(n["pitch"] + (n.get("shift") or 0)); K.append([s in valid for s in range(1, 7)])
        X = np.stack(X) if X else np.zeros((0, 180, 44), np.float16)
        M, K = np.array(M, dtype=np.int64), np.array(K, dtype=bool).reshape(-1, 6)
        if self.m is not None and len(idx):
            with torch.no_grad():
                ps = []
                for b in range(0, len(idx), 256):
                    lg = self.m(torch.tensor(X[b:b + 256].astype(np.float32)), torch.tensor(M[b:b + 256]),
                                torch.tensor(K[b:b + 256]))
                    ps.append(torch.softmax(lg, 1).numpy())
            for i, pr in zip(idx, np.concatenate(ps)):
                cnn21[i] = [round(float(x), 5) for x in pr]
        return np.array(idx, dtype=np.int64), X, M, K, cnn21


def save_feats(name, idx, X, M, K, y=None):
    FEATS.mkdir(parents=True, exist_ok=True)
    tmp = FEATS / f"{name}.tmp.npz"
    np.savez(tmp, idx=idx, X=X, midi=M, mask=K, y=(y if y is not None else np.full(len(idx), -1, np.int64)))
    tmp.replace(FEATS / f"{name}.npz")


def audio_of(vid):
    return next((p for p in (P2.AUDIO / f"{vid}.m4a", P2.AUDIO / f"{vid}.webm") if p.exists()), None)


def jobs() -> list[tuple]:
    j = ids()
    out = [("train", r["video_id"], r) for r in j["train"]]
    out += [(s, v, None) for s in ("dev", "test") for v in j[s]]
    out += [("gs", f, None) for f in sorted(T.load_data())]
    return sorted(out, key=lambda x: x[1])


def cmd_data(a):
    import torch
    torch.set_num_threads(a.threads)
    k, m = (int(x) for x in a.shard.split("/"))
    VCACHE.mkdir(parents=True, exist_ok=True)
    fe = Feat()
    gs_dir = GH / "gta-features/data/guitarset/audio_mono-mic"
    for i, (side, vid, info) in enumerate(jobs()):
        if i % m != k:
            continue
        out = VCACHE / f"{vid}.json"
        if out.exists() and (FEATS / f"{vid}.npz").exists() and not a.force:
            continue
        t0 = time.time()
        if side == "gs":
            d = T.load_data()[vid]
            notes = [dict(n, shift=0) for n in d["true"]]
            au = fe.tsm.load_audio(gs_dir / f"{vid}_mic.wav")
            idx, X, M, K, _ = fe.run(notes, au)
            y = np.array([d["true"][i]["string"] - 1 for i in idx], dtype=np.int64)
            save_feats(vid, idx, X, M, K, y)
            out.write_text(json.dumps({"file": vid, "side": "gs", "n": len(notes), "tp": [[n["t"], n["pitch"]] for n in d["true"]]}))
            continue
        if side == "train":
            rec = P2.parse(vid, info)
            rec["side"] = "train"
            rec["label_sha256"] = sha(label_path(vid, info["reader"]))
            rec["label_usable"] = info["label_usable"]
            au_p = audio_of(vid)
            rec["audio"] = au_p is not None
            rec["true"].sort(key=lambda n: (n["t"], n["pitch"]))
            if rec["true"] and au_p is not None:
                au = fe.tsm.load_audio(au_p)
                idx, X, M, K, c21 = fe.run(rec["true"], au)
                for n, p in zip(rec["true"], c21):
                    n["cnn21"] = p
            else:
                idx, X, M, K = np.zeros(0, np.int64), np.zeros((0, 180, 44), np.float16), np.zeros(0, np.int64), np.zeros((0, 6), bool)
        else:   # dev / test: the round-2 record, unchanged notes and probabilities
            rec = json.loads((P2.VCACHE / f"{vid}.json").read_text())
            assert rec["side"] == side
            rec["true"].sort(key=lambda n: (n["t"], n["pitch"]))
            au = fe.tsm.load_audio(audio_of(vid))
            idx, X, M, K, _ = fe.run(rec["true"], au)
        y = np.array([rec["true"][i]["string"] - 1 for i in idx], dtype=np.int64)
        save_feats(vid, idx, X, M, K, y)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.rename(out)
        log(f"{vid} {side} {rec.get('channel')}: {len(rec['true'])} notes, {len(idx)} multi-position ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- loading
_V = None


def videos(sides=("train", "dev", "test")) -> dict:
    """r3 records (lesson videos) with cnn3 probabilities merged in when computed."""
    global _V
    if _V is None:
        _V = {}
    want = set(sides)
    j = ids()
    side = {r["video_id"]: "train" for r in j["train"]}
    side.update({v: "dev" for v in j["dev"]}); side.update({v: "test" for v in j["test"]})
    for vid, s in side.items():
        if s not in want or vid in _V:
            continue
        f = VCACHE / f"{vid}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        assert d["side"] == s, vid
        d["true"].sort(key=lambda n: (n["t"], n["pitch"]))
        pf = PROBS / f"{vid}.json"
        if pf.exists():
            pr = json.loads(pf.read_text())
            assert pr["n"] == len(d["true"])
            for n, p in zip(d["true"], pr["cnn3"]):
                n["cnn3"] = p
        for n in d["true"]:   # keep memory small: drop fields the models never read
            n.pop("cnn", None) if s == "train" else None
        d["static"] = not any(n["ts"] in SCREEN_TS for n in d["true"])
        _V[vid] = d
    return {k: v for k, v in _V.items() if v["side"] in want}


_GS3 = False


def guitarset(players) -> list[dict]:
    """GuitarSet records (cnn21 from round 2, cnn3 from this round)."""
    global _GS3
    fs = P2.guitarset(players)
    if not _GS3:
        for d in T.load_data().values():
            pf = PROBS / f"{d['file']}.json"
            if pf.exists():
                pr = json.loads(pf.read_text())
                assert pr["tp"] == [[n["t"], n["pitch"]] for n in d["true"]], d["file"]
                for n, p in zip(d["true"], pr["cnn3"]):
                    n["cnn3"] = p
        _GS3 = True
    return fs


def lessons(side) -> list[dict]:
    return [d for d in videos((side,)).values() if d["true"] and d.get("audio")]


def curve_order() -> list[dict]:
    return sorted(lessons("train"), key=lambda d: hashlib.sha256((CURVE_SALT + d["file"]).encode()).hexdigest())


BAL_SHARE = 0.05   # per-channel cap: a channel contributes at most this share of the lesson train notes per epoch


def train_files(name: str) -> list[dict]:
    units = curve_order()
    if name == "nostatic":
        units = [d for d in units if not d["static"]]
    elif name[0] == "n" and name[1:].isdigit():
        units = units[: int(name[1:])]            # nested prefixes of a fixed hash order
    fs = guitarset(T.SPLIT["train"]) + units
    for d in fs:
        d["_weight"] = 1.0
    if name == "cap":
        tot = sum(len(d["true"]) for d in units)
        cap = BAL_SHARE * tot
        by = Counter()
        for d in fs:
            by[d.get("channel", "GuitarSet")] += len(d["true"])
        for d in fs:
            d["_weight"] = min(1.0, cap / by[d.get("channel", "GuitarSet")])
    return fs


def dev_sets() -> dict:
    return {"guitarset": guitarset(T.SPLIT["dev"]), "lessons": lessons("dev")}


def test_sets() -> dict:
    return {"guitarset": guitarset(T.SPLIT["test"]), "lessons": lessons("test")}


def load_out() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_out(res):
    OUT.write_text(json.dumps(res, indent=1))


def cmd_summary(a):
    tr = lessons("train")
    j = ids()
    have = {d["file"] for d in tr}
    cand = [r["video_id"] for r in j["train"]]
    v = videos(("train",))
    why = {x: ("not cached" if x not in v else v[x].get("missing") or ("no audio" if not v[x].get("audio") else
                                                                      "no timed run >= 8 notes")) for x in cand if x not in have}
    j["used"] = sorted(have)
    j["counts"]["train_used"] = len(have)
    IDS_FILE.write_text(json.dumps(j, indent=1))

    def by(key, fs):
        c, n = Counter(), Counter()
        for d in fs:
            c[d.get(key) or "unknown"] += 1
            n[d.get(key) or "unknown"] += len(d["true"])
        return {k: {"videos": c[k], "notes": n[k]} for k, _ in n.most_common()}
    out = {"train": {"candidates": len(cand), "used": len(tr), "excluded": why, "notes": sum(len(d["true"]) for d in tr),
                     "by_style": by("style", tr), "by_channel": by("channel", tr),
                     "static_only_audio_aligned": {"videos": sum(d["static"] for d in tr),
                                                   "notes": sum(len(d["true"]) for d in tr if d["static"])},
                     "timing_sources": dict(sum((Counter(d["ts_counts"]) for d in tr), Counter())),
                     "in_round2c_train": len(have & P2.corrected_ids())}}
    for s in ("dev", "test"):
        fs = lessons(s)
        assert sorted(d["file"] for d in fs) == sorted(j[s]), s
        out[s] = {"videos": len(fs), "notes": sum(len(d["true"]) for d in fs), "by_style": by("style", fs),
                  "by_channel": by("channel", fs)}
    P2.check_disjoint({s: [d["file"] for d in lessons(s)] for s in ("train", "dev", "test")})
    out["guitarset"] = {s: {"players": T.SPLIT[s], "files": len(guitarset(T.SPLIT[s])),
                            "notes": sum(len(d["true"]) for d in guitarset(T.SPLIT[s]))} for s in ("train", "dev", "test")}
    res = load_out()
    res["data"] = out
    save_out(res)
    log(f"train {len(tr)}/{len(cand)} videos, {out['train']['notes']} notes; static {out['train']['static_only_audio_aligned']}")


# --------------------------------------------------------------------------- 3. string CNN on screen labels
FOLDS = 3
CNN_PER_VIDEO = 160   # sampled training notes per train video (seeded); dev sample for epoch selection
CNN_DEV_N = 6000
CNN_EPOCHS = 12


def song_group(d) -> str:
    """Song group for the CNN folds: split_v2 v2 song key of the title (same song -> same fold)."""
    return _titles().get(d["file"], d["file"])


_TIT = None


def _titles():
    global _TIT
    if _TIT is None:
        sv = gta_data_split_v2()
        reg = csv.DictReader(_git_show(DATA_COMMIT, "data/registry/videos.csv").splitlines())
        _TIT = {r["video_id"]: (sv.song_key(r["title"]) or r["video_id"]) for r in reg}
    return _TIT


def fold_of(d) -> int:
    return int(hashlib.sha256(("pm-r3-cnnfold:" + song_group(d)).encode()).hexdigest(), 16) % FOLDS


def _sample(name, n, rng):
    z = np.load(FEATS / f"{name}.npz")
    y, K = z["y"], z["mask"]
    ok = np.flatnonzero((y >= 0) & K[np.arange(len(y)), np.clip(y, 0, 5)]) if len(y) else np.zeros(0, int)
    if not len(ok):
        return None
    pick = np.sort(rng.choice(ok, size=min(n, len(ok)), replace=False))
    return z["X"][pick], z["midi"][pick], K[pick], y[pick]


def cmd_cnn_train(a):
    import torch
    import train_string_model as tsm
    torch.set_num_threads(a.threads)
    fold = a.fold
    out = CNN_DIR / f"cnn3-{fold}.pt"
    if out.exists() and not a.force:
        return
    CNN_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    j = ids()   # file names only (records are not loaded: memory)
    tr = [{"file": v} for v in j["used"] if fold == "all" or fold_of({"file": v}) != int(fold)]
    parts = [p for d in tr if (p := _sample(d["file"], CNN_PER_VIDEO, rng)) is not None]
    X = np.concatenate([p[0] for p in parts]); M = np.concatenate([p[1] for p in parts])
    K = np.concatenate([p[2] for p in parts]); Y = np.concatenate([p[3] for p in parts])
    del parts
    dv = [p for v in j["dev"] if (p := _sample(v, CNN_DEV_N // 40, rng)) is not None]
    Xd = np.concatenate([p[0] for p in dv]); Md = np.concatenate([p[1] for p in dv])
    Kd = np.concatenate([p[2] for p in dv]); Yd = np.concatenate([p[3] for p in dv])
    del dv
    log(f"cnn3 fold {fold}: {len(tr)} videos, {len(Y)} train notes, {len(Yd)} dev notes")
    torch.manual_seed(0)
    model = tsm.make_model(X.shape[1])
    counts = np.bincount(Y, minlength=6) + 1
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (6 * counts), dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CNN_EPOCHS)
    tt = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt)  # noqa: E731

    def acc():
        model.eval()
        p = []
        with torch.no_grad():
            for i in range(0, len(Yd), 512):
                p.append(model(tt(Xd[i:i + 512].astype(np.float32)), tt(Md[i:i + 512], torch.long),
                               tt(Kd[i:i + 512], torch.bool)).argmax(1).numpy())
        return float((np.concatenate(p) == Yd).mean())
    best, best_state, hist = -1, None, []
    prng = np.random.default_rng(1)
    for ep in range(CNN_EPOCHS):
        model.train()
        perm = prng.permutation(len(Y))
        tot = 0.0
        t0 = time.time()
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            xb = X[b].astype(np.float32)
            xb = xb * np.float32(prng.uniform(0.85, 1.15))   # cheap feature-level gain jitter
            opt.zero_grad()
            loss = loss_fn(model(tt(xb), tt(M[b], torch.long), tt(K[b], torch.bool)), tt(Y[b], torch.long))
            loss.backward(); opt.step(); tot += float(loss) * len(b)
        sched.step()
        va = acc()
        hist.append({"epoch": ep + 1, "loss": round(tot / len(perm), 4), "dev_acc": round(va, 4)})
        log(f"cnn3 fold {fold} ep {ep + 1}: {hist[-1]} ({time.time() - t0:.0f}s)")
        if va > best:
            best, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": best_state, "n_bins": int(X.shape[1]), "fold": fold, "history": hist,
                "train_videos": [d["file"] for d in tr], "train_notes": int(len(Y)), "dev_notes": int(len(Yd)),
                "config": {"per_video": CNN_PER_VIDEO, "epochs": CNN_EPOCHS, "batch": 128, "lr": 1e-3,
                           "augment": "gain x U(0.85, 1.15) on log-CQT features", "folds": FOLDS}}, out)
    log(f"cnn3 fold {fold}: best dev {best:.4f}")


def _cnn(fold):
    import torch
    import train_string_model as tsm
    ck = torch.load(CNN_DIR / f"cnn3-{fold}.pt", map_location="cpu", weights_only=False)
    m = tsm.make_model(ck["n_bins"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def cmd_cnn_infer(a):
    import torch
    torch.set_num_threads(a.threads)
    PROBS.mkdir(parents=True, exist_ok=True)
    models = {f: _cnn(f) for f in ["all"] + [str(i) for i in range(FOLDS)]}
    k, m = (int(x) for x in a.shard.split("/"))
    items = [(d["file"], d["side"], d) for s in ("train", "dev", "test") for d in lessons(s)]
    items += [(d["file"], "gs", d) for d in T.load_data().values()]
    for i, (vid, side, d) in enumerate(sorted(items, key=lambda x: x[0])):
        if i % m != k or (PROBS / f"{vid}.json").exists() and not a.force:
            continue
        f = str(fold_of(d)) if side == "train" else "all"
        z = np.load(FEATS / f"{vid}.npz")
        out = [None] * len(d["true"])
        for j, n in enumerate(d["true"]):
            o = te.positions_for(n["pitch"], "standard", 0, 22)
            if len(o) == 1:
                out[j] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
        if len(z["idx"]):
            with torch.no_grad():
                ps = []
                for b in range(0, len(z["idx"]), 512):
                    lg = models[f](torch.tensor(z["X"][b:b + 512].astype(np.float32)), torch.tensor(z["midi"][b:b + 512]),
                                   torch.tensor(z["mask"][b:b + 512]))
                    ps.append(torch.softmax(lg, 1).numpy())
            for j, pr in zip(z["idx"], np.concatenate(ps)):
                out[j] = [round(float(x), 5) for x in pr]
        rec = {"n": len(d["true"]), "fold": f, "cnn3": out}
        if side == "gs":
            rec["tp"] = [[n["t"], n["pitch"]] for n in d["true"]]
        (PROBS / f"{vid}.json").write_text(json.dumps(rec))
    log(f"cnn-infer shard {a.shard} done")


def cmd_cnn_eval(a):
    """Per-note string accuracy of each CNN's argmax on multi-position notes (dev; train out-of-fold)."""
    res = load_out()
    out = {}
    for key in ("cnn21", "cnn3"):
        for s in ("train", "dev"):
            k = n = 0
            for d in lessons(s):
                for x in d["true"]:
                    o = te.positions_for(x["pitch"], "standard", 0, 22)
                    p = x.get(key)
                    if len(o) < 2 or p is None:
                        continue
                    n += 1
                    k += int(np.argmax(p)) + 1 == x["string"]
            out[f"{key}:{s}"] = te.prop(k, n)
        k = n = 0
        for d in guitarset(T.SPLIT["dev"]):
            for x in d["true"]:
                o = te.positions_for(x["pitch"], "standard", 0, 22)
                p = x.get(key)
                if len(o) < 2 or p is None:
                    continue
                n += 1
                k += int(np.argmax(p)) + 1 == x["string"]
        out[f"{key}:guitarset_04"] = te.prop(k, n)
    out["note"] = "argmax string on notes with >= 2 positions; cnn3 train = out-of-fold (3 song-grouped folds)"
    res["cnn3"] = out
    save_out(res)
    log(json.dumps(out))


# --------------------------------------------------------------------------- 4. HMM
def hmm_name(name):
    return f"r3_{name}"


W_TRANS_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
W_EXTRA_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def cmd_hmm(a):
    """Hand costs refit (hard EM) on each train set; w_trans and w_extra (CNN weight of hmm+cnn) tuned on dev at p100."""
    for name in a.sets.split(","):
        if T.hmm_path(hmm_name(name)).exists() and not a.force:
            continue
        fs = train_files(name)
        t0 = time.time()
        L = fg.fit_hand_costs([[n for n in d["true"] if n["fret"] <= fg.MAX_FRET] for d in fs])
        L.name = f"learned[{hmm_name(name)}]"
        L.meta.update(set=name, train_files=len(fs), train_notes=sum(len(d["true"]) for d in fs),
                      notes_fret_gt_22_left_out=sum(n["fret"] > fg.MAX_FRET for d in fs for n in d["true"]))
        T.hmm_path(hmm_name(name)).write_text(json.dumps(L.to_json()))
        log(f"hmm {name}: {len(fs)} files, {L.meta['train_notes']} notes ({time.time() - t0:.0f}s)")
    if not a.tune:
        return
    devs = dev_sets()
    L = T.load_costs(hmm_name("p100"))
    dv = load_dev()
    tune = {}
    for w in W_TRANS_GRID:
        L.w_trans = w
        tune[w] = dev_score(lambda d, ns: fg.decode(ns, L), devs)
    wt = max(tune, key=lambda w: tune[w]["score"])
    Lc = fg.HandCosts.from_json(L.to_json()); Lc.w_trans = wt
    tune_c = {}
    for w in W_EXTRA_GRID:
        Lc.w_extra = w
        tune_c[w] = dev_score(lambda d, ns: fg.decode(ns, Lc, extra=T.neg_cnn(ns, a.key)), devs)
    we = max(tune_c, key=lambda w: tune_c[w]["score"])
    for name in a.sets.split(","):
        c = T.load_costs(hmm_name(name))
        c.w_trans, c.w_extra = wt, we
        T.hmm_path(hmm_name(name)).write_text(json.dumps(c.to_json()))
    dv["hmm_tuning"] = {"w_trans_dev": {str(k): v for k, v in tune.items()}, "w_trans": wt, "cnn_key": a.key,
                        "w_extra_dev": {str(k): v for k, v in tune_c.items()}, "w_extra": we,
                        "interior": {"w_trans": W_TRANS_GRID[0] < wt < W_TRANS_GRID[-1],
                                     "w_extra": W_EXTRA_GRID[0] < we < W_EXTRA_GRID[-1]}}
    save_dev(dv)
    log(f"hmm tuning: w_trans {wt} w_extra {we} ({dv['hmm_tuning']['interior']})")


# --------------------------------------------------------------------------- 5. BiGRU
def tag_of(name):
    return f"r3_{name}"


def cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    if a.hp:
        T.HP.update(json.loads(a.hp))
    key = T.VARIANTS[a.variant].get("key")
    if key == "cnn3":   # wait for cnn-infer (lanes run in parallel); never train on missing CNN inputs
        j = ids()
        need = list(j["used"]) + list(j["dev"]) + sorted(T.load_data())
        while not all((PROBS / f"{v}.json").exists() for v in need):
            log("waiting for cnn3 probabilities")
            time.sleep(120)
        time.sleep(30)
    fs = train_files(a.set)
    if key == "cnn3":
        miss = sum(n.get("cnn3") is None for d in fs + dev_sets()["lessons"] + dev_sets()["guitarset"] for n in d["true"]
                   if te.positions_for(n["pitch"], "standard", 0, 22))
        assert miss == 0, f"{miss} notes without cnn3"
    dvf = dev_sets()["guitarset"] + dev_sets()["lessons"]
    r = T.train_nn(a.variant, a.seed, None, None, tag_of(a.set) + (a.suffix or ""), device="cpu", quiet=False,
                   train_files=fs, dev_files=dvf)
    log(f"train {tag_of(a.set)}{a.suffix or ''} {a.variant} s{a.seed}: best {r['best']} epochs {r['epochs_run']} "
        f"({r['train_files']} files, {r['train_notes']} notes)")


# --------------------------------------------------------------------------- decoding and scoring
def _ns(d):
    return [{x: m.get(x) for x in NOTE_KEYS} for m in d["true"]]


def pos_counts(dec, files):
    k = n = 0
    for d in files:
        out = dec(d, _ns(d))
        for m, p in zip(d["true"], out):
            n += 1
            k += p is not None and (m["string"], m["fret"]) == tuple(p)
    return k, n


def dev_score(dec, devs) -> dict:
    """Round-2 selection score: mean of GuitarSet player 04 and pooled lesson-dev exact accuracy."""
    per = {}
    for s, fs in devs.items():
        k, n = pos_counts(dec, fs)
        per[s] = {"k": k, "n": n, "p": round(k / max(1, n), 4)}
    return {"score": round((per["guitarset"]["p"] + per["lessons"]["p"]) / 2, 4), **per}


def full_decoder(tag, variant, seeds, hmm, lam, cnn_w, cnn_key, w_trans=None):
    """lam * -log p_nn + cnn_w * -log p_cnn as extra costs in the hand HMM (w_trans: transition weight override)."""
    def dec(d, ns):
        extra = np.zeros((len(ns), 7))
        if variant:
            lp = P2.lp_cached(tag, variant, seeds, d, ns)
            extra += lam * np.where(np.isfinite(lp), -lp, 1e9)
        if cnn_w:
            extra += cnn_w * T.neg_cnn(ns, cnn_key)
        c = fg.HandCosts.from_json(hmm.to_json())
        c.w_extra = 1.0
        if w_trans is not None:
            c.w_trans = w_trans
        return fg.decode(ns, c, extra=extra)
    return dec


LAM_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CNNW_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def tune_full(tag, variant, seeds, hmm, devs, cnn_key, lam_grid=LAM_GRID, w_grid=CNNW_GRID, wt_grid=W_TRANS_GRID,
              quick=False, w_trans0=None):
    """Coordinate search on dev: (lambda, cnn_weight) at the HMM's w_trans, then w_trans at the best pair, then
    (lambda, cnn_weight) again at the new w_trans if it moved. Grids are extended once if a choice sits on an edge."""
    grid = {}

    def ev(lam, w, wt):
        k = f"{lam}|{w}|{wt}"
        if k not in grid:
            grid[k] = dev_score(full_decoder(tag, variant, seeds, hmm, lam, w, cnn_key, wt), devs)["score"]
        return grid[k]

    def best_pair(wt, lg, wg):
        return max(((lam, w) for lam in lg for w in wg), key=lambda p: (ev(p[0], p[1], wt), -abs(p[0] - 2), -p[1]))
    wt = hmm.w_trans if w_trans0 is None else w_trans0
    lg, wg = list(lam_grid), list(w_grid)
    lam, w = best_pair(wt, lg, wg)
    for _ in range(2):    # extend an edge choice once per round
        ext = False
        if lam == lg[-1]:
            lg.append(lg[-1] * 2); ext = True
        if lam == lg[0]:
            lg.insert(0, lg[0] / 2); ext = True
        if w == wg[-1]:
            wg.append(wg[-1] * 2); ext = True
        if not ext:
            break
        lam, w = best_pair(wt, lg, wg)
    wts = list(wt_grid)
    if not quick:
        wt2 = max(wts, key=lambda x: (ev(lam, w, x), -abs(x - wt)))
        for _ in range(2):
            if wt2 == wts[-1]:
                wts.append(wts[-1] * 2)
            elif wt2 == wts[0]:
                wts.insert(0, wts[0] / 2)
            else:
                break
            wt2 = max(wts, key=lambda x: (ev(lam, w, x), -abs(x - wt)))
        if wt2 != wt:
            wt = wt2
            lam, w = best_pair(wt, lg, wg)
    sc = dev_score(full_decoder(tag, variant, seeds, hmm, lam, w, cnn_key, wt), devs)
    return {"lambda": lam, "cnn_weight": w, "w_trans": wt, "dev": sc, "grid": grid,
            "interior": {"lambda": lg[0] < lam < lg[-1],
                         "cnn_weight": "at natural bound 0" if w == 0.0 else wg[0] < w < wg[-1],
                         "w_trans": None if quick else wts[0] < wt < wts[-1]},
            "grids": {"lambda": lg, "cnn_weight": wg, "w_trans": None if quick else wts}}


def load_dev() -> dict:
    return json.loads(DEV_OUT.read_text()) if DEV_OUT.exists() else {}


def save_dev(dv):
    """Merge-on-write under a file lock: several dev processes may add rows at the same time."""
    import fcntl
    with open(DEV_OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur = load_dev()
        for k, v in dv.items():
            if isinstance(v, dict) and isinstance(cur.get(k), dict) and k in ("rows", "tuned", "lead_breakdown"):
                cur[k].update(v)
            else:
                cur[k] = v
        tmp = DEV_OUT.with_suffix(f".tmp{__import__('os').getpid()}")
        tmp.write_text(json.dumps(cur, indent=1))
        tmp.replace(DEV_OUT)


def score_records(dec, files) -> dict:
    """Per-file harness scores (true notes, offset 0) + per-note rows for breakdowns."""
    from run_tab_baseline import compact
    per, notes = [], []
    for d in files:
        ns = _ns(d)
        out = dec(d, ns)
        pred = [dict(t=n["t"], pitch=n["pitch"], dur=n.get("dur"), string=(p[0] if p else None),
                     fret=(p[1] if p else None)) for n, p in zip(ns, out)]
        c = compact(te.evaluate(T.ref_tab(d), te.make_tab(pred, video_id=d["file"], source="pred", full_spans=None,
                                                          sparse=False), offset=0.0))
        c.update(file=d["file"], channel=d.get("channel", "GuitarSet"), style=d.get("style"), mode=d.get("mode"))
        c["pos_exact"] = c["position"]["exact"]
        per.append(c)
        for m, p in zip(d["true"], out):
            notes.append({"file": d["file"], "ok": p is not None and (m["string"], m["fret"]) == tuple(p),
                          "ts": m.get("ts", "guitarset"), "fret": m["fret"], "string": m["string"],
                          "pred": list(p) if p else None, "pitch": m["pitch"], "t": m["t"],
                          "technique": m.get("technique"), "style": d.get("style"), "channel": d.get("channel", "GuitarSet")})
    return {"per_file": per, "notes": notes}


def dev_groups(per) -> dict:
    out = {"guitarset_04": P2.boot([p for p in per if p["channel"] == "GuitarSet"]),
           "lessons": P2.boot([p for p in per if p["channel"] != "GuitarSet"])}
    les = [p for p in per if p["channel"] != "GuitarSet"]
    for st in sorted({p["style"] for p in les}):
        out[f"style:{st}"] = P2.boot([p for p in les if p["style"] == st])
    for ch in sorted({p["channel"] for p in les}):
        out[f"channel:{ch}"] = P2.boot([p for p in les if p["channel"] == ch])
    return out


def row_decoder(cfg):
    if cfg.get("baseline"):
        return baseline_decoders()[cfg["baseline"]]
    if cfg.get("r2c"):
        hmm = T.load_costs(P2.hmm_name("p100"))
        return P2.full_decoder("r2c_p100", "d21", [0, 1, 2], hmm, cfg["lambda"], cfg["cnn_weight"])
    hmm = T.load_costs(cfg["hmm"])
    return full_decoder(cfg["tag"], cfg["variant"], cfg["seeds"], hmm, cfg["lambda"], cfg["cnn_weight"], cfg["cnn_key"],
                        cfg.get("w_trans"))


def baseline_decoders() -> dict:
    bl = T.baseline_decoders()
    L = T.load_costs(hmm_name("p100"))
    return {"lowest_fret": lambda d, ns: bl["lowest_fret"](ns),
            "hmm_learned[r3]": lambda d, ns: fg.decode(ns, L),
            "hmm_learned[r3]+cnn3": lambda d, ns: fg.decode(ns, L, extra=T.neg_cnn(ns, "cnn3")),
            "hmm_learned[r3]+cnn21": lambda d, ns: fg.decode(ns, L, extra=T.neg_cnn(ns, "cnn21"))}


def put_row(dv, name, cfg, devs, force=False):
    rows = dv.setdefault("rows", {})
    if name in rows and not force:
        return rows[name]
    dec = row_decoder(cfg)
    sc = score_records(dec, devs["guitarset"] + devs["lessons"])
    k_gs = sum(n["ok"] for n in sc["notes"] if n["channel"] == "GuitarSet")
    n_gs = sum(n["channel"] == "GuitarSet" for n in sc["notes"])
    k_l = sum(n["ok"] for n in sc["notes"] if n["channel"] != "GuitarSet")
    n_l = len(sc["notes"]) - n_gs
    rows[name] = {"cfg": cfg, "dev_score": round((round(k_gs / n_gs, 4) + round(k_l / n_l, 4)) / 2, 4),
                  "groups": dev_groups(sc["per_file"]), "by_timing": P2.by_timing(sc["notes"])}
    save_dev(dv)
    g = rows[name]["groups"]
    log(f"dev {name}: {rows[name]['dev_score']} GS04 {g['guitarset_04']['p']} lessons {g['lessons']['p']}")
    return rows[name]


def seeds_of(tag, variant):
    return [s for s in T.SEEDS if (T.CK / tag / f"{variant}-s{s}" / "best.pt").exists()]


def cmd_dev(a):
    """Tune (on dev) and score each requested model row: NAME = <set>[suffix]/<variant>; rows for the ensemble
    of available seeds (fully tuned) and for each seed at the ensemble's settings."""
    devs = dev_sets()
    dv = load_dev()
    tuned = dv.setdefault("tuned", {})
    if a.baselines:
        for b in baseline_decoders():
            put_row(dv, f"baseline/{b}", {"baseline": b}, devs)
        r2 = P2.load_out()["tables"]["rows"]["r2c_p100/d21/s012"]["cfg"]
        put_row(dv, "r2c_p100/d21/s012", {"r2c": True, "lambda": r2["lambda"], "cnn_weight": r2["cnn_weight"],
                                          "note": "round-2 export, its own settings and HMM"}, devs)
    for spec in (a.rows.split(",") if a.rows else []):
        tagname, variant = spec.split("/")
        tag = tag_of(tagname)
        hset = next((s for s in HMM_SETS if tagname.startswith(s)), "p100")   # cap / lead variants: p100 HMM
        hmm_n = hmm_name(hset)
        hmm = T.load_costs(hmm_n)
        seeds = seeds_of(tag, variant)
        if not seeds:
            log(f"no checkpoints for {spec}")
            continue
        key = T.VARIANTS[variant]["key"]
        name = f"{tag}/{variant}/s{''.join(map(str, seeds))}"
        if name not in tuned or a.force:
            t0 = time.time()
            tuned[name] = tune_full(tag, variant, seeds, hmm, devs, key, quick=a.quick, w_trans0=a.w_trans)
            save_dev(dv)
            t = tuned[name]
            log(f"tuned {name}: lambda {t['lambda']} cnn_w {t['cnn_weight']} w_trans {t['w_trans']} dev "
                f"{t['dev']['score']} interior {t['interior']} ({time.time() - t0:.0f}s)")
        t = tuned[name]
        cfg = {"tag": tag, "variant": variant, "seeds": seeds, "lambda": t["lambda"], "cnn_weight": t["cnn_weight"],
               "w_trans": t["w_trans"], "cnn_key": key, "hmm": hmm_n}
        put_row(dv, name, cfg, devs, force=a.force)
        if len(seeds) > 1:
            for s in seeds:
                put_row(dv, f"{tag}/{variant}/s{s}", dict(cfg, seeds=[s], note="ensemble's settings"), devs, force=a.force)


# --------------------------------------------------------------------------- 6. lead breakdown (dev only)
def classify_error(n) -> str:
    """One exclusive label per wrong note. The pitch is given, so every error is the same pitch on another string:
    one string away is a 4-5 fret move (same pitch, nearby hand position), two or more strings away is a jump of
    9+ frets (another position). Bent / slid notes are counted first, then high-fret notes (true or chosen >= 12)."""
    if not n["pred"]:
        return "no_prediction"
    ps, pf = n["pred"]
    if n["technique"] in ("bend", "slide"):
        return "bend_or_slide_note"
    if max(n["fret"], pf) >= 12:
        return "high_fret_choice"
    if abs(ps - n["string"]) == 1:
        return "adjacent_string_same_pitch"
    return "position_jump_2plus_strings"


def lead_breakdown(sc) -> dict:
    """Error categories per style (exclusive) plus overlapping views: errors that continue an error run, errors at a
    true position shift (true fret moves >= 5 from the previous fretted note), technique, string distance."""
    seq = defaultdict(list)
    for n in sc["notes"]:
        if n["channel"] != "GuitarSet":
            seq[n["file"]].append(n)
    tot, errs, cats, views = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for f, ns in seq.items():
        ns.sort(key=lambda n: (n["t"], n["pitch"]))
        prev_ok, prev_fret = None, None
        for n in ns:
            st = n["style"] or "unknown"
            tot[st] += 1
            shift = prev_fret is not None and n["fret"] > 0 and abs(n["fret"] - prev_fret) >= 5
            fb = "0-4" if n["fret"] < 5 else "5-11" if n["fret"] < 12 else "12+"
            for k, v in (("true_fret", fb), ("technique", n["technique"] or "plain"),
                         ("at_true_position_shift", str(bool(shift)))):
                acc[st][f"{k}:{v}"][0] += n["ok"]; acc[st][f"{k}:{v}"][1] += 1
            if not n["ok"]:
                errs[st] += 1
                cats[st][classify_error(n)] += 1
                if prev_ok is False:
                    views[st]["continues_an_error_run"] += 1
                if shift:
                    views[st]["at_true_position_shift"] += 1
                if n["pred"]:
                    views[st][f"string_distance:{abs(n['pred'][0] - n['string'])}"] += 1
            prev_ok = n["ok"]
            if n["fret"] > 0:
                prev_fret = n["fret"]
    return {"notes_by_style": dict(tot), "errors_by_style": dict(errs),
            "error_categories_by_style": {k: dict(v) for k, v in cats.items()},
            "error_views_by_style": {k: dict(v) for k, v in views.items()},
            "accuracy_by_style": {st: {k: te.prop(*v) for k, v in sorted(d.items())} for st, d in acc.items()}}


def cmd_lead(a):
    dv = load_dev()
    cfg = dv["rows"][a.row]["cfg"]
    devs = dev_sets()
    sc = score_records(row_decoder(cfg), devs["lessons"])
    out = lead_breakdown(sc)
    out["row"] = a.row
    dv.setdefault("lead_breakdown", {})[a.row] = out
    save_dev(dv)
    log(json.dumps(out)[:3000])


# --------------------------------------------------------------------------- 7. test once
def cmd_test(a):
    dv = load_dev()
    res = load_out()
    ts = test_sets()
    files = ts["guitarset"] + ts["lessons"]
    out = res.setdefault("test", {})
    for name in a.rows.split(","):
        if name in out and not a.force:
            continue
        cfg = dv["rows"][name]["cfg"]
        t0 = time.time()
        sc = score_records(row_decoder(cfg), files)
        g = P2.test_groups(sc["per_file"])
        out[name] = {"cfg": cfg, "groups": {k: v for k, v in g.items()}, "playability": P2.playability(sc["per_file"]),
                     "by_timing_lessons": P2.by_timing([n for n in sc["notes"] if n["ts"] != "guitarset"]),
                     "fret_gt_22_notes": te.prop(sum(n["ok"] for n in sc["notes"] if n["fret"] > fg.MAX_FRET),
                                                 sum(n["fret"] > fg.MAX_FRET for n in sc["notes"])),
                     "per_video": {p["file"]: [p["pos_exact"]["k"], p["pos_exact"]["n"]] for p in sc["per_file"]
                                   if p["channel"] != "GuitarSet"}}
        res["test"] = out
        save_out(res)
        log(f"test {name}: GS05 {g['guitarset_05']['p']} lessons {g['all_lessons']['p']} {g['all_lessons'].get('ci95_files')} "
            f"heldout {g['heldout_4_pooled']['p']} ({time.time() - t0:.0f}s)")


def paired_delta(res, a_name, b_name, B=2000, seed=0) -> dict:
    """Video-bootstrap interval of (a - b) on pooled test lessons, same videos (per_video counts)."""
    pa, pb = res["test"][a_name]["per_video"], res["test"][b_name]["per_video"]
    vids = sorted(set(pa) & set(pb))
    ka = np.array([pa[v][0] for v in vids], float); kb = np.array([pb[v][0] for v in vids], float)
    n = np.array([pa[v][1] for v in vids], float)
    assert all(pa[v][1] == pb[v][1] for v in vids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vids), size=(B, len(vids)))
    d = (ka[idx].sum(1) - kb[idx].sum(1)) / n[idx].sum(1)
    return {"delta": round(float((ka.sum() - kb.sum()) / n.sum()), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)], "videos": len(vids)}


# --------------------------------------------------------------------------- 8. export
def cmd_export(a):
    import shutil
    dv = load_dev()
    cfg = dv["rows"][a.row]["cfg"]
    dst = ROOT / "models/playing_model"
    old = ROOT / "models/playing_model_r2"
    if not old.exists():
        shutil.copytree(dst, old)
    for f in dst.glob("*.pt"):
        f.unlink()
    cks = []
    for s in cfg["seeds"]:
        n = f"{cfg['variant']}-r3-s{s}.pt"
        shutil.copy(T.CK / cfg["tag"] / f"{cfg['variant']}-s{s}" / "best.pt", dst / n)
        cks.append(n)
    hmm = T.load_costs(cfg["hmm"])
    hmm.w_trans = cfg["w_trans"]
    (dst / "hmm.json").write_text(json.dumps(hmm.to_json()))
    cnn_src = CNN_DIR / "cnn3-all.pt" if cfg["cnn_key"] == "cnn3" else P2.CNN_NEW
    shutil.copy(cnn_src, dst / "string_cnn.pt")
    j = ids()
    conf = {"name": a.row, "variant": "d", "use_cnn": True, "lambda": cfg["lambda"], "cnn_weight": cfg["cnn_weight"],
            "checkpoints": cks, "hmm": "hmm.json", "cnn_model": "string_cnn.pt",
            "cnn_note": ("string CNN trained on the screen-tab labels of the round-3 train videos only (cnn3-all); "
                         "the BiGRU was trained on out-of-fold probabilities of the same recipe") if cfg["cnn_key"] == "cnn3"
            else "string CNN retrained on silver labels of split v2.1 train-side lessons (round 2 cnn21)",
            "trained_on": (f"GuitarSet players 00-03 + {len(j.get('used', []))} split v2.2 train lesson videos "
                           f"(accepted, label_usable != 0, gta-data {j['gta_data_commit'][:7]}; data/eval/playing_model_r3_ids.json)"),
            "chosen_on": "split v2.1 dev (round-2 records): mean of GuitarSet player 04 and pooled lesson-dev exact accuracy",
            "dev": dv["rows"][a.row]["dev_score"], "created": time.strftime("%Y-%m-%d"), "round": 3,
            "w_trans": cfg["w_trans"], "note_hmm": "hmm.json carries the tuned w_trans; the decoder sets w_extra = 1"}
    (dst / "config.json").write_text(json.dumps(conf, indent=1))
    log(f"exported {a.row} -> {dst} (round 2 kept in {old})")


def _gp(g):
    return None if not g else {k: g[k] for k in ("k", "n", "p", "ci95_files", "videos") if k in g}


def seed_stats(rows, prefix, seeds=(0, 1, 2)) -> dict | None:
    xs = {s: rows[f"{prefix}/s{s}"]["dev_score"] for s in seeds if f"{prefix}/s{s}" in rows}
    if not xs:
        return None
    v = list(xs.values())
    return {"per_seed": xs, "mean": round(statistics.mean(v), 4), "sd": round(statistics.pstdev(v), 4),
            "range": round(max(v) - min(v), 4)}


COMPARISONS = (
    ("cnn3 (screen-label CNN) vs cnn21 input", "r3_p100/d21", "r3_p100/d3"),
    ("without static (audio-aligned-only) videos, cnn21", "r3_p100/d21", "r3_nostatic/d21"),
    ("per-channel cap (5% of lesson notes), cnn3", "r3_p100/d3", "r3_cap/d3"),
    ("lead change 1: context crop 512 (batch 6), cnn3", "r3_p100/d3", "r3_p100_ctx512/d3"),
    ("lead change 2: position-continuity features, cnn3", "r3_p100/d3", "r3_p100/d3k"),
)


def cmd_tables(a):
    """Compact dev tables (+ the round-2 dev rows on the same dev set) into results/playing-model-r3.json."""
    dv = load_dev()
    res = load_out()
    r2 = json.loads(P2.DEV_OUT.read_text())["rows"]
    rows = {}
    for name, r in dv.get("rows", {}).items():
        g = r["groups"]
        rows[name] = {"cfg": r["cfg"], "dev_score": r["dev_score"], "guitarset_04": _gp(g.get("guitarset_04")),
                      "lessons": _gp(g.get("lessons")),
                      "styles": {k[6:]: _gp(v) for k, v in g.items() if k.startswith("style:")},
                      "channels": {k[8:]: _gp(v) for k, v in g.items() if k.startswith("channel:")},
                      "by_timing": r.get("by_timing")}
    for name in list(rows):
        if name.endswith("/s012"):
            rows[name]["seed_stats"] = seed_stats(rows, name[:-5])
    curve = {"round2 (dev score, round-2 tuning; cnn21 input)": {
        k: {"train_lesson_videos": n, "dev_score": r2[f"{k}/d21/s012"]["dev_score"],
            "seed_mean": round(statistics.mean(r2[f"{k}/d21/s{s}"]["dev_score"] for s in range(3)), 4),
            "seed_sd": round(statistics.pstdev([r2[f"{k}/d21/s{s}"]["dev_score"] for s in range(3)]), 4)}
        for k, n in (("r2_gs", 0), ("r2_p25", 47), ("r2_p50", 94), ("r2_p100", 188), ("r2c_p100", 224))}}
    r3c = {}
    for setname in ("n224", "n400", "p100"):
        nm = f"r3_{setname}/d21/s012"
        if nm in rows:
            fs = train_files(setname)
            r3c[nm] = {"train_lesson_videos": sum(d.get("channel") != "GuitarSet" for d in fs),
                       "train_lesson_notes": sum(len(d["true"]) for d in fs if d.get("channel") != "GuitarSet"),
                       "dev_score": rows[nm]["dev_score"], "guitarset_04": rows[nm]["guitarset_04"],
                       "lessons": rows[nm]["lessons"], "seed_stats": rows[nm].get("seed_stats"),
                       "cfg": {k: rows[nm]["cfg"][k] for k in ("lambda", "cnn_weight", "w_trans")}}
    curve["round3 (cnn21 input, HMM refit per subset, re-tuned)"] = r3c
    comps = {}
    for label, base, var in COMPARISONS:
        a_, b_ = rows.get(base + "/s012"), rows.get(var + "/s012")
        if not (a_ and b_ and a_.get("seed_stats") and b_.get("seed_stats")):
            continue
        sa, sb = a_["seed_stats"], b_["seed_stats"]
        d = round(sb["mean"] - sa["mean"], 4)
        spread = max(sa["sd"], sb["sd"])
        comps[label] = {"base": base, "variant": var, "ensemble_dev": [a_["dev_score"], b_["dev_score"]],
                        "seed_mean_dev": [sa["mean"], sb["mean"]], "seed_mean_delta": d, "seed_sd": [sa["sd"], sb["sd"]],
                        "lessons": [a_["lessons"]["p"], b_["lessons"]["p"]],
                        "guitarset_04": [a_["guitarset_04"]["p"], b_["guitarset_04"]["p"]],
                        "lead": [a_["styles"].get("lead", {}).get("p"), b_["styles"].get("lead", {}).get("p")],
                        "kept": d > spread,
                        "rule": "kept only if the 3-seed mean dev score improves by more than the larger per-seed sd"}
    res["dev_comparisons"] = comps
    res["dev"] = {"selection_score": "mean of GuitarSet player 04 and pooled lesson-dev exact string+fret accuracy "
                                     "(true notes given); same 41 dev lessons and 60 GuitarSet-04 files as round 2",
                  "rows": rows, "tuning": dv.get("tuned"), "hmm_tuning": dv.get("hmm_tuning"),
                  "learning_curve": curve, "lead_breakdown": dv.get("lead_breakdown"),
                  "round2_rows_same_dev": {k: r2[k]["dev_score"] for k in r2}}
    save_out(res)
    log("tables written")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ids"); sub.add_parser("check"); sub.add_parser("summary")
    p = sub.add_parser("data"); p.add_argument("--shard", default="0/1"); p.add_argument("--threads", type=int, default=3)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("cnn-train"); p.add_argument("--fold", default="all"); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("cnn-infer"); p.add_argument("--shard", default="0/1"); p.add_argument("--threads", type=int, default=3)
    p.add_argument("--force", action="store_true")
    sub.add_parser("cnn-eval")
    p = sub.add_parser("hmm"); p.add_argument("--sets", default=",".join(HMM_SETS)); p.add_argument("--force", action="store_true")
    p.add_argument("--tune", action="store_true"); p.add_argument("--key", default="cnn3")
    p = sub.add_parser("train"); p.add_argument("--set", default="p100"); p.add_argument("--variant", default="d3")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hp", default=None, help="JSON overrides of train_playing_model.HP"); p.add_argument("--suffix", default="")
    p = sub.add_parser("dev"); p.add_argument("--rows", default=""); p.add_argument("--force", action="store_true")
    p.add_argument("--baselines", action="store_true"); p.add_argument("--quick", action="store_true")
    p.add_argument("--w-trans", type=float, default=None, help="--quick: w_trans to tune lambda / cnn_weight at")
    p = sub.add_parser("lead"); p.add_argument("--row", required=True)
    p = sub.add_parser("test"); p.add_argument("--rows", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("export"); p.add_argument("--row", required=True)
    sub.add_parser("tables")
    a = ap.parse_args()
    {"ids": cmd_ids, "check": cmd_check, "summary": cmd_summary, "data": cmd_data, "cnn-train": cmd_cnn_train,
     "cnn-infer": cmd_cnn_infer, "cnn-eval": cmd_cnn_eval, "hmm": cmd_hmm, "train": cmd_train, "dev": cmd_dev,
     "lead": cmd_lead, "test": cmd_test, "export": cmd_export, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    main()
