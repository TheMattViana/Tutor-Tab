"""Playing model, round 4 (dev only): audited labels and a string CNN with real electric notes -> results/playing-model-r4.json.

    python scripts/playing_model_r4.py freeze                  # train/dev ids, grades, v3 offsets from gta-data c594735
    python scripts/playing_model_r4.py data --shard 0/2        # records (v3 timing) + CQT features: lessons, electric
    python scripts/playing_model_r4.py cnn-train --cond a --seed 0 --fold all
    python scripts/playing_model_r4.py cnn-eval                # argmax string accuracy of every CNN on dev
    python scripts/playing_model_r4.py infer --key cnn3 | --key cnn4 --cond b
    python scripts/playing_model_r4.py hmm --set ab
    python scripts/playing_model_r4.py train --set ab --seed 0
    python scripts/playing_model_r4.py dev --rows ...          # tune (dev) and score rows
    python scripts/playing_model_r4.py export --row NAME       # -> models/playing_model_r4/

Label version (frozen): gta-data registry data/registry/videos.csv and data/eval/split_v2.json (v2.3) at REG_COMMIT,
read with `git show`; label_grade and time_offset_s (label_audit_v3) per video; time_drift_s_per_s from the reader's
meta.json when its time_offset_s equals the registry's. All copied into data/eval/playing_model_r4_ids.json.

Timing: notes are parsed as in round 3 (scripts/playing_model_r2.parse) but without round 3's per-video Basic Pitch
offset estimate; screen-timed notes (printed playhead, GZ2H cursor / red_highlight: the notes the label audit timed)
get audio time = reader time + time_offset_s + drift * reader time. Audio-matched notes keep their times (as in r3).

Lex Guitar Tabs is excluded everywhere (reader merges up to three parts). Dev = split v2.3 dev, grade A+B.
Selection score (fixed before any run): mean over grade-A+B dev lessons (macro over videos) of exact string+fret
accuracy, with GuitarSet 04 not more than 1 point below r3's. Tuning of lambda / cnn_weight / w_trans uses the same
score. The test side is never read.

Electric notes: Guitar-TECHS (DI and mic'd amp) and EGSet12, CC BY 4.0, train side of gta-electric's
data/electric/split.json with its offsets / drops (src/tutortab/electric_data.py, copied); dev pieces never trained on.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import playing_model_r3 as P3  # noqa: E402

P2, T, fg, te = P3.P2, P3.T, P3.fg, P3.te
GH = ROOT.parent
REG_COMMIT = "c594735"
IDS4 = ROOT / "data/eval/playing_model_r4_ids.json"
SNAP = ROOT / "outputs/cache/pm_r4"
VC, FE, PR, CN = SNAP / "videos", SNAP / "feats", SNAP / "probs", SNAP / "cnn"
OUT = ROOT / "results/playing-model-r4.json"
LEX = "Lex Guitar Tabs"
SCREEN_TS = {"playhead", "cursor", "red_highlight"}
FOLDS, CNN_PER_VIDEO, CNN_DEV_N, CNN_EPOCHS = 3, 160, 6000, 12
CONDS = {"a": ("AB", False), "b": ("AB", True), "c": ("ABC", False), "d": ("ABC", True)}
ELEC_SEQ_CATS = ("music", "techniques")      # electric sequences for the BiGRU (step 4): GT music + techniques, EGSet12
R3 = dict(tag="r3_p100", variant="d3", seeds=[0, 1, 2], hmm="r3_p100", lam=2.0, cnn_w=1.0, w_trans=2.0, key="cnn3")
P3.NOTE_KEYS = ("t", "pitch", "dur", "cnn", "cnn21", "cnn3", "cnn4")
T.VARIANTS["d4"] = dict(cnn=True, noise=None, bp=False, key="cnn4")
T.VARIANTS["d4_noise"] = dict(cnn=True, noise="synthetic", bp=False, key="cnn4")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_out():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_out(upd: dict):
    """Merge-on-write under a lock (several processes add results)."""
    import fcntl
    with open(SNAP / "out.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur = load_out()
        for k, v in upd.items():
            if isinstance(v, dict) and isinstance(cur.get(k), dict):
                cur[k].update(v)
            else:
                cur[k] = v
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=1))
        tmp.replace(OUT)


# --------------------------------------------------------------------------- 1. ids (frozen label version)
def meta_of(vid, reader):
    f = (P2.GZ_SL if reader == "gz2h" else P2.PR_SL) / f"{vid}.meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def cmd_freeze(a):
    reg = list(csv.DictReader(P3._git_show(REG_COMMIT, "data/registry/videos.csv").splitlines()))
    sp = json.loads(P3._git_show(REG_COMMIT, "data/eval/split_v2.json"))
    assert sp["version"] == "2.3", sp["version"]
    out, skip = [], Counter()
    for r in reg:
        vid = r["video_id"]
        side = sp["videos"].get(vid, {}).get("side")
        if side not in ("train", "dev") or r["split"] != side:
            continue
        if r["accepted"] != "1" or r["label_usable"] == "0" or r["label_grade"] not in ("A", "B", "C"):
            skip[f"{side}:not_usable_or_ungraded"] += 1
            continue
        if r["channel"] == LEX:
            skip[f"{side}:lex_{r['label_grade']}"] += 1
            continue
        if r["channel"] in P3.HELDOUT:
            skip[f"{side}:heldout_channel"] += 1
            continue
        if side == "dev" and r["label_grade"] == "C":
            skip["dev:grade_C"] += 1
            continue
        lab = P3.label_path(vid, r["reader"])
        if not lab.exists() or P3.audio_of(vid) is None:
            skip[f"{side}:no_labels_or_audio"] += 1
            continue
        off = float(r["time_offset_s"] or 0.0)
        md = meta_of(vid, r["reader"])
        match = md.get("time_offset_s") is not None and abs(float(md["time_offset_s"]) - off) < 1e-3
        out.append({"video_id": vid, "side": side, "grade": r["label_grade"], "channel": r["channel"],
                    "style": r["style"] or "unknown", "layout": r["layout"], "reader": r["reader"],
                    "song_key": sp["videos"][vid].get("song_key") or vid, "time_offset_s": off,
                    "drift": float(md.get("time_drift_s_per_s") or 0.0) if match else 0.0,
                    "meta_matches_registry": match, "meta_source": md.get("time_offset_source"),
                    "label_sha256": P3.sha(lab)})
    j = {"registry_commit": REG_COMMIT, "files_frozen": ["data/registry/videos.csv", "data/eval/split_v2.json"],
         "split_version": sp["version"], "videos": out, "skipped": dict(skip),
         "counts": dict(Counter(f"{v['side']}:{v['grade']}" for v in out))}
    IDS4.write_text(json.dumps(j, indent=1))
    log(json.dumps(j["counts"]), json.dumps(j["skipped"]),
        "meta mismatch", sum(not v["meta_matches_registry"] for v in out), "drift!=0", sum(v["drift"] != 0 for v in out))


def ids4() -> list[dict]:
    return json.loads(IDS4.read_text())["videos"]


def lesson_ids(side, grades="AB") -> list[dict]:
    return [v for v in ids4() if v["side"] == side and v["grade"] in grades]


# --------------------------------------------------------------------------- 2. records + features
def parse4(info) -> dict:
    orig = P2.bp_file
    P2.bp_file = lambda v: None           # no r3 Basic Pitch estimate: v3 offsets replace it
    try:
        rec = P2.parse(info["video_id"], info)
    finally:
        P2.bp_file = orig
    off, dr = info["time_offset_s"], info["drift"]
    k = 0
    for n in rec["true"]:
        if n["ts"] in SCREEN_TS:
            n["t"] = round(n["t"] + off + dr * n["t"], 4); k += 1
    rec["true"].sort(key=lambda n: (n["t"], n["pitch"]))
    rec.update(side=info["side"], grade=info["grade"], offset_v3=off, drift=dr, retimed=k, audio=True,
               label_sha256=info["label_sha256"], offset_s=None)
    if rec["true"]:
        rec["duration_s"] = max(rec.get("duration_s") or 0.0, rec["true"][-1]["t"] + 0.2)
    return rec


def efile(it) -> str:
    return "E_" + it["id"].replace("/", "__")


def electric_items() -> list[tuple]:
    from tutortab import electric_data as E
    out = []
    for it in E.guitar_techs_items() + E.egset12_items():
        f = E.apply_fix(it)
        if f is None:
            continue
        out.append((("edev" if E.role(f) == "dev" else "etrain"), efile(f), f))
    return out


def erecord(side, fid, it) -> dict:
    true = [{"t": n["t"], "pitch": n["pitch"], "string": n["string"], "fret": n["fret"], "dur": n.get("dur"),
             "ts": "electric", "shift": 0, "technique": None} for n in it["notes"]
            if 1 <= n["string"] <= 6 and 0 <= n["fret"] <= 24]
    true.sort(key=lambda n: (n["t"], n["pitch"]))
    return {"file": fid, "side": side, "channel": "electric:" + it["dataset"], "style": "electric", "mode": it["dataset"],
            "dataset": it["dataset"], "category": it.get("category"), "piece": it["piece"], "player": it["player"],
            "audio_src": it["audio_src"], "label_offset_s": it.get("label_offset_s"), "true": true, "audio": True,
            "duration_s": max(it["duration_s"], true[-1]["t"] + 0.2 if true else 0.0)}


def save_feats(name, idx, X, M, K, y):
    FE.mkdir(parents=True, exist_ok=True)
    tmp = FE / f"{name}.tmp.npz"
    np.savez(tmp, idx=idx, X=X, midi=M, mask=K, y=y)
    tmp.replace(FE / f"{name}.npz")


def cmd_data(a):
    import torch
    torch.set_num_threads(a.threads)
    k, m = (int(x) for x in a.shard.split("/"))
    VC.mkdir(parents=True, exist_ok=True)
    fe = P3.Feat(with_cnn21=False)
    order = {"dev": 0, "edev": 1, "etrain": 2, "A": 3, "B": 3, "C": 4}
    jobs = [("lesson", v["video_id"], v, order["dev"] if v["side"] == "dev" else order[v["grade"]]) for v in ids4()
            if a.grades == "ABC" or v["grade"] in a.grades or v["side"] == "dev"]
    jobs += [("elec", fid, (side, it), order[side]) for side, fid, it in electric_items()]
    jobs.sort(key=lambda x: (x[3], x[1]))
    for i, (kind, vid, info, _) in enumerate(jobs):
        if i % m != k:
            continue
        out = VC / f"{vid}.json"
        if out.exists() and (FE / f"{vid}.npz").exists():
            continue
        t0 = time.time()
        if kind == "lesson":
            rec = parse4(info)
            au = fe.tsm.load_audio(P3.audio_of(vid)) if rec["true"] else None
        else:
            rec = erecord(info[0], vid, info[1])
            au = fe.tsm.load_audio(Path(rec["audio_src"]))
        if rec["true"]:
            idx, X, M, K, _ = fe.run(rec["true"], au)
        else:
            idx, X, M, K = np.zeros(0, np.int64), np.zeros((0, 180, 44), np.float16), np.zeros(0, np.int64), np.zeros((0, 6), bool)
        y = np.array([rec["true"][j]["string"] - 1 for j in idx], dtype=np.int64)
        save_feats(vid, idx, X, M, K, y)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.rename(out)
        log(f"{vid} {rec['side']} {rec.get('channel')}: {len(rec['true'])} notes, {len(idx)} multi ({time.time() - t0:.0f}s)")
    log(f"data shard {a.shard} done")


def feat_path(name) -> Path:
    f = FE / f"{name}.npz"
    return f if f.exists() else P3.FEATS / f"{name}.npz"      # GuitarSet: round-3 features (exact times, unchanged)


# --------------------------------------------------------------------------- loading
_REC = {}


def record(fid) -> dict | None:
    if fid not in _REC:
        f = VC / f"{fid}.json"
        _REC[fid] = json.loads(f.read_text()) if f.exists() else None
    return _REC[fid]


def merge_probs(d, key):
    pf = PR / key / f"{d['file']}.json"
    if pf.exists():
        pr = json.loads(pf.read_text())
        assert pr["n"] == len(d["true"]), d["file"]
        for n, p in zip(d["true"], pr["probs"]):
            n[key] = p
    return d


def lessons4(side, grades="AB", keys=()) -> list[dict]:
    out = []
    for v in lesson_ids(side, grades):
        d = record(v["video_id"])
        if d and d["true"]:
            for k in keys:
                merge_probs(d, k)
            out.append(d)
    return out


def electric(side, keys=(), seq_only=False) -> list[dict]:
    out = []
    for f in sorted(VC.glob("E_*.json")):
        d = record(f.stem)
        if d["side"] != side or not d["true"]:
            continue
        if seq_only and not (d["dataset"] == "egset12" or d["category"] in ELEC_SEQ_CATS):
            continue
        for k in keys:
            merge_probs(d, k)
        out.append(d)
    return out


def gs(players, keys=()) -> list[dict]:
    fs = P3.guitarset(players)            # cnn3 = round 3's cnn3-all on the round-3 features
    for d in fs:
        for k in keys:
            if k != "cnn3":
                merge_probs(d, k)
    return fs


def fold_of_key(key: str) -> int:
    return int(hashlib.sha256(("pm-r4-cnnfold:" + key).encode()).hexdigest(), 16) % FOLDS


def fold_lesson(vid) -> int:
    sk = {v["video_id"]: v["song_key"] for v in ids4()}
    return fold_of_key(sk.get(vid, vid))


# --------------------------------------------------------------------------- 3. string CNN
def _sample(name, n, rng):
    z = np.load(feat_path(name))
    y, K = z["y"], z["mask"]
    ok = np.flatnonzero((y >= 0) & K[np.arange(len(y)), np.clip(y, 0, 5)]) if len(y) else np.zeros(0, int)
    if not len(ok):
        return None
    pick = np.sort(rng.choice(ok, size=min(n, len(ok)), replace=False))
    return z["X"][pick], z["midi"][pick], K[pick], y[pick]


def _cat(parts):
    return [np.concatenate([p[i] for p in parts]) for i in range(4)]


def cnn_name(cond, fold, seed):
    return f"cnn4{cond}-{fold}-s{seed}"


def cmd_cnn_train(a):
    import torch
    import train_string_model as tsm
    torch.set_num_threads(a.threads)
    grades, elec = CONDS[a.cond]
    name = cnn_name(a.cond, a.fold, a.seed)
    out = CN / f"{name}.pt"
    if out.exists():
        return
    CN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    sk = {v["video_id"]: v["song_key"] for v in ids4()}
    tr = [v["video_id"] for v in lesson_ids("train", grades)
          if a.fold == "all" or fold_of_key(sk[v["video_id"]]) != int(a.fold)]
    parts = [p for v in tr if (p := _sample(v, CNN_PER_VIDEO, rng)) is not None]
    n_real = sum(len(p[3]) for p in parts)
    n_elec = 0
    if elec:
        ep = []
        for d in electric("etrain"):
            if a.fold != "all" and fold_of_key(d["piece"]) == int(a.fold):
                continue
            p = _sample(d["file"], 10 ** 9, rng)
            if p is not None:
                ep.append(p)
        n_elec = sum(len(p[3]) for p in ep)
        parts += ep
    X, M, K, Y = _cat(parts)
    del parts
    drng = np.random.default_rng(0)       # one fixed dev sample for epoch selection (all runs)
    dv_ids = [v["video_id"] for v in lesson_ids("dev")]
    Xd, Md, Kd, Yd = _cat([p for v in dv_ids if (p := _sample(v, CNN_DEV_N // len(dv_ids), drng)) is not None])
    log(f"{name}: {len(tr)} videos, {n_real} real + {n_elec} electric train notes, {len(Yd)} dev notes")
    torch.manual_seed(a.seed)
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
    prng = np.random.default_rng(100 + a.seed)
    for ep in range(CNN_EPOCHS):
        model.train()
        perm = prng.permutation(len(Y))
        tot, t0 = 0.0, time.time()
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            xb = X[b].astype(np.float32) * np.float32(prng.uniform(0.85, 1.15))
            opt.zero_grad()
            loss = loss_fn(model(tt(xb), tt(M[b], torch.long), tt(K[b], torch.bool)), tt(Y[b], torch.long))
            loss.backward(); opt.step(); tot += float(loss) * len(b)
        sched.step()
        va = acc()
        hist.append({"epoch": ep + 1, "loss": round(tot / len(perm), 4), "dev_acc": round(va, 4)})
        log(f"{name} ep {ep + 1}: {hist[-1]} ({time.time() - t0:.0f}s)")
        if va > best:
            best, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": best_state, "n_bins": int(X.shape[1]), "fold": a.fold, "cond": a.cond, "seed": a.seed,
                "history": hist, "train_videos": tr, "train_notes_real": n_real, "train_notes_electric": n_elec,
                "config": {"per_video": CNN_PER_VIDEO, "epochs": CNN_EPOCHS, "batch": 128, "lr": 1e-3, "grades": grades,
                           "electric": elec, "augment": "gain x U(0.85, 1.15) on log-CQT features", "folds": FOLDS,
                           "labels": f"gta-data {REG_COMMIT} v3 offsets"}}, out)
    log(f"{name}: best dev {best:.4f}")


def load_cnn(path):
    import torch
    import train_string_model as tsm
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = tsm.make_model(ck["n_bins"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def cnn_probs(model, z) -> np.ndarray:
    import torch
    ps = []
    with torch.no_grad():
        for b in range(0, len(z["idx"]), 512):
            lg = model(torch.tensor(z["X"][b:b + 512].astype(np.float32)), torch.tensor(z["midi"][b:b + 512]),
                       torch.tensor(z["mask"][b:b + 512]))
            ps.append(torch.softmax(lg, 1).numpy())
    return np.concatenate(ps) if ps else np.zeros((0, 6))


def _acc_file(model, name):
    z = np.load(feat_path(name))
    y, K = z["y"], z["mask"]
    ok = (y >= 0) & K[np.arange(len(y)), np.clip(y, 0, 5)] if len(y) else np.zeros(0, bool)
    if not ok.any():
        return 0, 0
    p = cnn_probs(model, z).argmax(1)
    return int((p[ok] == y[ok]).sum()), int(ok.sum())


def cnn_eval_model(model) -> dict:
    res, per, by = {}, [], defaultdict(list)
    sty = {v["video_id"]: v["style"] for v in ids4()}
    K = N = 0
    for v in lesson_ids("dev"):
        k, n = _acc_file(model, v["video_id"])
        if n:
            per.append(k / n); by[sty[v["video_id"]]].append((k, n)); K += k; N += n
    res["dev_lessons_macro"] = round(float(np.mean(per)), 4)
    res["dev_lessons_pooled"] = round(K / N, 4)
    res["dev_lessons_notes"] = N
    for s, xs in sorted(by.items()):
        res[f"style:{s}"] = {"videos": len(xs), "macro": round(float(np.mean([k / n for k, n in xs])), 4),
                             "pooled": round(sum(k for k, _ in xs) / sum(n for _, n in xs), 4)}
    k = n = 0
    for f in sorted(T.load_data()):
        if f.startswith("04_"):
            a, b = _acc_file(model, f); k += a; n += b
    res["guitarset_04"] = round(k / n, 4)
    ke = ne = 0
    for d in electric("edev"):
        a, b = _acc_file(model, d["file"]); ke += a; ne += b
    res["electric_dev"] = round(ke / max(1, ne), 4)
    res["electric_dev_notes"] = ne
    return res


def cmd_cnn_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    have = load_out().get("cnn", {})
    todo = {"cnn3(r3)": P3.CNN_DIR / "cnn3-all.pt"}
    todo.update({f.stem: f for f in sorted(CN.glob("cnn4*-all-s*.pt"))})
    for k, f in todo.items():
        if k in have and not a.force:
            continue
        r = cnn_eval_model(load_cnn(f))
        save_out({"cnn": {k: r}})
        log(k, {x: y for x, y in r.items() if not x.startswith("style")})


# --------------------------------------------------------------------------- 4. probabilities
def cmd_infer(a):
    import torch
    torch.set_num_threads(a.threads)
    out = PR / a.key
    out.mkdir(parents=True, exist_ok=True)
    if a.key == "cnn3":                   # round 3's CNN on the v3-timed records (baseline); GuitarSet keeps r3 probs
        models = {"all": load_cnn(P3.CNN_DIR / "cnn3-all.pt")}
        items = [(v["video_id"], "all") for v in lesson_ids("dev")] + [(d["file"], "all") for d in electric("edev")]
    else:
        models = {f: load_cnn(CN / f"{cnn_name(a.cond, f, 0)}.pt") for f in ["all", "0", "1", "2"]}
        items = [(v["video_id"], str(fold_lesson(v["video_id"]))) for v in lesson_ids("train", a.grades)]
        items += [(d["file"], str(fold_of_key(d["piece"])) if CONDS[a.cond][1] else "all") for d in electric("etrain")]
        items += [(v["video_id"], "all") for v in lesson_ids("dev")] + [(d["file"], "all") for d in electric("edev")]
        items += [(f, "all") for f in sorted(T.load_data())]
    for fid, fold in items:
        if (out / f"{fid}.json").exists():
            continue
        d = T.load_data()[fid] if fid in T.load_data() else record(fid)
        z = np.load(feat_path(fid))
        pr = [None] * len(d["true"])
        for j, n in enumerate(d["true"]):
            o = te.positions_for(n["pitch"], "standard", 0, 22)
            if len(o) == 1:
                pr[j] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
        for j, p in zip(z["idx"], cnn_probs(models[fold], z)):
            pr[j] = [round(float(x), 5) for x in p]
        (out / f"{fid}.json").write_text(json.dumps({"n": len(d["true"]), "fold": fold, "probs": pr}))
        _REC.pop(fid, None)
    log(f"infer {a.key} done: {len(items)} files")


# --------------------------------------------------------------------------- 5. HMM, BiGRU
SETS = {"ab": ("AB", False), "abe": ("AB", True), "abc": ("ABC", False)}


def train_files(setname, key) -> list[dict]:
    grades, eseq = SETS[setname]
    fs = gs(T.SPLIT["train"], (key,)) + lessons4("train", grades, (key,))
    if eseq:
        fs += electric("etrain", (key,), seq_only=True)
    for d in fs:
        d["_weight"] = 1.0
    return fs


def cmd_hmm(a):
    name = f"r4_{a.set}"
    if T.hmm_path(name).exists():
        return
    fs = train_files(a.set, "cnn4")
    L = fg.fit_hand_costs([[n for n in d["true"] if n["fret"] <= fg.MAX_FRET] for d in fs])
    L.name = f"learned[{name}]"
    L.w_trans, L.w_extra = R3["w_trans"], 1.0
    L.meta.update(set=a.set, train_files=len(fs), train_notes=sum(len(d["true"]) for d in fs))
    T.hmm_path(name).write_text(json.dumps(L.to_json()))
    log(f"hmm {name}: {len(fs)} files, {L.meta['train_notes']} notes")


def dev_files(key):
    return {"guitarset": gs(T.SPLIT["dev"], (key,)), "lessons": lessons4("dev", "AB", (key,))}


def cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    fs = train_files(a.set, "cnn4")
    dv = dev_files("cnn4")
    miss = sum(n.get("cnn4") is None for d in fs + dv["guitarset"] + dv["lessons"] for n in d["true"]
               if te.positions_for(n["pitch"], "standard", 0, 22))
    assert miss == 0, f"{miss} notes without cnn4"
    var = getattr(a, "variant", "d4")
    r = T.train_nn(var, a.seed, None, None, f"r4_{a.set}", device="cpu", quiet=False, train_files=fs,
                   dev_files=dv["guitarset"] + dv["lessons"])
    log(f"train r4_{a.set} {var} s{a.seed}: best {r['best']} epochs {r['epochs_run']} ({r['train_files']} files, "
        f"{r['train_notes']} notes)")


# --------------------------------------------------------------------------- 6. dev scoring and selection
GS_FLOOR = None    # r3's GuitarSet 04 minus 0.01, set from the r3 row


def file_acc(dec, d):
    out = dec(d, P3._ns(d))
    k = sum(p is not None and (m["string"], m["fret"]) == tuple(p) for m, p in zip(d["true"], out))
    return k, len(d["true"])


def evaluate(dec, devs) -> dict:
    les = [(d, *file_acc(dec, d)) for d in devs["lessons"]]
    gk = gn = 0
    for d in devs["guitarset"]:
        k, n = file_acc(dec, d); gk += k; gn += n
    macro = float(np.mean([k / n for _, k, n in les]))
    res = {"macro": round(macro, 4), "pooled": round(sum(k for _, k, _ in les) / sum(n for _, _, n in les), 4),
           "videos": len(les), "guitarset_04": round(gk / gn, 4)}
    by = defaultdict(list)
    for d, k, n in les:
        by[d.get("style") or "unknown"].append(k / n)
    res["by_style"] = {s: {"videos": len(v), "macro": round(float(np.mean(v)), 4)} for s, v in sorted(by.items())}
    res["per_video"] = {d["file"]: round(k / n, 4) for d, k, n in les}
    if devs.get("electric"):
        ek = en = 0
        per = {}
        for d in devs["electric"]:
            k, n = file_acc(dec, d); ek += k; en += n; per[d["file"]] = round(k / n, 4)
        res["electric_dev"] = round(ek / en, 4)
        res["electric_per_file"] = per
    feas = GS_FLOOR is None or res["guitarset_04"] >= GS_FLOOR - 1e-9
    res["feasible"] = feas
    res["score"] = res["macro"] if feas else res["macro"] - 1.0
    return res


def tuning_score(dec, devs) -> dict:
    return evaluate(dec, {"guitarset": devs["guitarset"], "lessons": devs["lessons"]})


def r3_decoder(key="cnn3", **over):
    c = dict(R3, **over)
    return P3.full_decoder(c["tag"], c["variant"], c["seeds"], T.load_costs(c["hmm"]), c["lam"], c["cnn_w"], key,
                           c["w_trans"])


def cmd_dev(a):
    global GS_FLOOR
    import torch
    torch.set_num_threads(a.threads)
    P3.dev_score = tuning_score
    res = load_out()
    rows = res.get("rows", {})
    devs3 = {"guitarset": gs(T.SPLIT["dev"]), "lessons": lessons4("dev", "AB", ("cnn3",)),
             "electric": electric("edev", ("cnn3",))}
    if "r3" not in rows or a.force:
        rows["r3"] = dict(evaluate(r3_decoder(), devs3), cfg=R3)
        bl = T.baseline_decoders()
        L = T.load_costs("r3_p100")
        rows["baseline/lowest_fret"] = evaluate(lambda d, ns: bl["lowest_fret"](ns), devs3)
        rows["baseline/hmm[r3]+cnn3"] = evaluate(lambda d, ns: fg.decode(ns, L, extra=T.neg_cnn(ns, "cnn3")), devs3)
        save_out({"rows": {k: rows[k] for k in ("r3", "baseline/lowest_fret", "baseline/hmm[r3]+cnn3")}})
        log("r3", {k: rows["r3"][k] for k in ("macro", "pooled", "guitarset_04", "electric_dev")})
    GS_FLOOR = round(rows["r3"]["guitarset_04"] - 0.01, 4)
    for spec in [s for s in a.rows.split(",") if s]:
        if spec in rows and not a.force:
            continue
        P2._LP.clear()
        if spec.startswith("swap:"):          # r3 BiGRU + HMM with the new CNN's probabilities in place of cnn3
            key = spec.split(":")[1]
            devs = {"guitarset": gs(T.SPLIT["dev"], (key,)), "lessons": lessons4("dev", "AB", (key,)),
                    "electric": electric("edev", (key,))}
            for d in devs["guitarset"] + devs["lessons"] + devs["electric"]:
                for n in d["true"]:
                    n["_cnn3"] = n.get("cnn3")
                    n["cnn3"] = n.get(key)
            tu = P3.tune_full(R3["tag"], R3["variant"], R3["seeds"], T.load_costs(R3["hmm"]), devs, "cnn3")
            row = evaluate(r3_decoder(lam=tu["lambda"], cnn_w=tu["cnn_weight"], w_trans=tu["w_trans"]), devs)
            for d in devs["guitarset"] + devs["lessons"] + devs["electric"]:
                for n in d["true"]:
                    n["cnn3"] = n.pop("_cnn3")
            row["cfg"] = dict(R3, cnn_probs=key, lam=tu["lambda"], cnn_w=tu["cnn_weight"], w_trans=tu["w_trans"])
            row["tuning_interior"] = tu["interior"]
        else:                                 # r4_<set>/<var>: tuned 3-seed ensemble, then each seed at its settings
            tag, var = spec.split("/", 1)
            seeds = P3.seeds_of(tag, var)
            hmm = T.load_costs(tag)
            devs = {"guitarset": gs(T.SPLIT["dev"], ("cnn4",)), "lessons": lessons4("dev", "AB", ("cnn4",)),
                    "electric": electric("edev", ("cnn4",))}
            tu = P3.tune_full(tag, var, seeds, hmm, devs, "cnn4")
            dec = P3.full_decoder(tag, var, seeds, hmm, tu["lambda"], tu["cnn_weight"], "cnn4", tu["w_trans"])
            row = evaluate(dec, devs)
            row["cfg"] = dict(tag=tag, variant=var, seeds=seeds, hmm=tag, lam=tu["lambda"], cnn_w=tu["cnn_weight"],
                              w_trans=tu["w_trans"], key="cnn4")
            row["tuning_interior"] = tu["interior"]
            row["per_seed"] = {}
            for s in seeds:
                ds = P3.full_decoder(tag, var, [s], hmm, tu["lambda"], tu["cnn_weight"], "cnn4", tu["w_trans"])
                e = evaluate(ds, devs)
                row["per_seed"][s] = {k: e[k] for k in ("macro", "pooled", "guitarset_04", "electric_dev", "by_style")}
        rows[spec] = row
        save_out({"rows": {spec: row}})
        log(spec, {k: row[k] for k in ("macro", "pooled", "guitarset_04", "electric_dev", "feasible")}, row["cfg"])


# --------------------------------------------------------------------------- 7. export
def cmd_export(a):
    res = load_out()
    row = res["rows"][a.row]
    cfg = row["cfg"]
    dst = ROOT / (a.out_dir or "models/playing_model_r4")
    dst.mkdir(parents=True, exist_ok=True)
    cks = []
    var = cfg.get("variant", "d4")
    for s in cfg["seeds"]:
        n = f"{var}-r4-s{s}.pt"
        shutil.copy(T.CK / cfg["tag"] / f"{var}-s{s}" / "best.pt", dst / n)
        cks.append(n)
    hmm = T.load_costs(cfg["hmm"])
    hmm.w_trans = cfg["w_trans"]
    (dst / "hmm.json").write_text(json.dumps(hmm.to_json()))
    shutil.copy(CN / f"{cnn_name(a.cond, 'all', 0)}.pt", dst / "string_cnn.pt")
    j = json.loads(IDS4.read_text())
    grades = SETS[cfg["tag"].split("_", 1)[1]][0]
    ntr = len(lesson_ids("train", grades))
    conf = {"name": f"{a.row}", "variant": "d", "use_cnn": True, "lambda": cfg["lam"], "cnn_weight": cfg["cnn_w"],
            "checkpoints": cks, "hmm": "hmm.json", "cnn_model": "string_cnn.pt",
            "cnn_note": (f"string CNN cnn4{a.cond}-all-s0: real lesson notes of grade {CONDS[a.cond][0]} train videos (Lex "
                         "excluded, v3 offsets)" + (" + Guitar-TECHS / EGSet12 electric notes (train pieces, CC BY 4.0)"
                                                     if CONDS[a.cond][1] else "") +
                         "; the BiGRU was trained on out-of-fold probabilities of the same recipe"),
            "trained_on": (f"GuitarSet players 00-03 + {ntr} split v2.3 train lesson videos (grade {grades}, Lex excluded, "
                           f"gta-data {j['registry_commit']} label_audit_v3 offsets; data/eval/playing_model_r4_ids.json)"
                           + (" + electric sequences" if SETS[cfg["tag"].split("_", 1)[1]][1] else "")),
            "chosen_on": ("split v2.3 dev, grade A+B lessons without Lex (v3 offsets): macro mean exact string+fret "
                          "accuracy over videos, GuitarSet 04 not more than 1 point below r3"),
            "dev": row["macro"], "dev_guitarset_04": row["guitarset_04"], "created": time.strftime("%Y-%m-%d"),
            "round": 4, "w_trans": cfg["w_trans"],
            "note_hmm": "hmm.json carries the tuned w_trans; the decoder sets w_extra = 1"}
    (dst / "config.json").write_text(json.dumps(conf, indent=1))
    log(f"exported {a.row} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    p = sub.add_parser("data"); p.add_argument("--shard", default="0/1"); p.add_argument("--threads", type=int, default=3)
    p.add_argument("--grades", default="AB")
    p = sub.add_parser("cnn-train"); p.add_argument("--cond", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", default="all"); p.add_argument("--threads", type=int, default=3)
    p = sub.add_parser("cnn-eval"); p.add_argument("--threads", type=int, default=3); p.add_argument("--force", action="store_true")
    p = sub.add_parser("infer"); p.add_argument("--key", required=True); p.add_argument("--cond", default="b")
    p.add_argument("--grades", default="AB"); p.add_argument("--threads", type=int, default=3)
    p = sub.add_parser("hmm"); p.add_argument("--set", default="ab")
    p = sub.add_parser("train"); p.add_argument("--set", default="ab"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", default="d4"); p.add_argument("--threads", type=int, default=3)
    p = sub.add_parser("dev"); p.add_argument("--rows", default=""); p.add_argument("--force", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    p = sub.add_parser("export"); p.add_argument("--row", required=True); p.add_argument("--cond", default="b")
    p.add_argument("--out-dir", default="")
    a = ap.parse_args()
    SNAP.mkdir(parents=True, exist_ok=True)
    {"freeze": cmd_freeze, "data": cmd_data, "cnn-train": cmd_cnn_train, "cnn-eval": cmd_cnn_eval, "infer": cmd_infer,
     "hmm": cmd_hmm, "train": cmd_train, "dev": cmd_dev, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
