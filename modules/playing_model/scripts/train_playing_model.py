"""Playing model on GuitarSet: hand-set and learned hand-position decoders, neural sequence models (with and
without audio evidence, clean and noise-robust), evaluation with the tab harness -> results/playing-model.json.

    python scripts/playing_model_data.py                       # once: per-file cache (true notes, Basic Pitch, CNN)
    python scripts/train_playing_model.py noise-stats          # detector error rates on the train players
    python scripts/train_playing_model.py hmm                  # fit / tune the decoders (seconds)
    python scripts/train_playing_model.py nn --variant c --seed 0   # one neural run (resumable)
    python scripts/train_playing_model.py nn-all               # every variant x seed of the main split (skips done)
    python scripts/train_playing_model.py lopo                 # 6-fold leave-one-player-out of the final model
    python scripts/train_playing_model.py eval                 # score everything, write the results file
    python scripts/train_playing_model.py export               # write models/playing_model/ for the harness

Split (fixed, by player; ids are the first two characters of GuitarSet file names): train 00-03, dev 04,
test 05. Everything is tuned on dev; test is scored once by `eval`.
Neural variants: c (notes only), d (notes + string-CNN probabilities), c_noise (c trained on synthetic detector
noise), d_bp (d trained on a mix of true notes and real Basic Pitch notes of the train players).
State lives in outputs/cache/playing_model/ (gitignored) and models/playing_nn/ (checkpoints, gitignored).
"""
import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import fingering as fg  # noqa: E402
from tutortab import tab_eval as te  # noqa: E402
from tutortab.tab_predict import LowestFret, NearestPrevious  # noqa: E402

DATA = ROOT / "outputs/cache/playing_model/data"
STATE = ROOT / "outputs/cache/playing_model"
CK = ROOT / "models/playing_nn"
RESULTS = ROOT / "results/playing-model.json"
SPLIT = {"train": ["00", "01", "02", "03"], "dev": ["04"], "test": ["05"]}
PLAYERS = ["00", "01", "02", "03", "04", "05"]
VARIANTS = {"c": dict(cnn=False, noise=None, bp=False), "d": dict(cnn=True, noise=None, bp=False),
            "c_noise": dict(cnn=False, noise="synthetic", bp=False), "d_bp": dict(cnn=True, noise=None, bp=True),
            "d_ft": dict(cnn=True, noise=None, bp=False, key="cnn_ft")}
SEEDS = [0, 1, 2]
LOPO_SEEDS = [0]   # compute budget: 6 folds x 1 seed (seed spread comes from the main split and songcv)
HP = dict(hidden=128, layers=2, dropout=0.2, lr=2e-3, batch=16, crop=192, steps_per_epoch=150, epochs=30, patience=8)
DEVICE = "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_DATA = None


def load_data() -> dict:
    global _DATA
    if _DATA is None:
        _DATA = {}
        for f in sorted(DATA.glob("*.json")):
            d = json.loads(f.read_text())
            ft = STATE / "cnn_ft" / f.name    # fine-tuned CNN probabilities (finetune_string_cnn_gs.py), same order
            if ft.exists():
                pr = json.loads(ft.read_text())
                for kind in ("true", "bp"):
                    for n, p in zip(d[kind], pr[kind]):
                        n["cnn_ft"] = p
            d["true"].sort(key=lambda n: (n["t"], n["pitch"]))
            d["bp"].sort(key=lambda n: (n["t"], n["pitch"]))
            _DATA[d["file"]] = d
        if len(_DATA) != 360:
            log(f"WARNING: {len(_DATA)} of 360 GuitarSet files cached")
    return _DATA


def files_of(players) -> list[dict]:
    return [d for d in load_data().values() if d["player"] in players]


def ref_tab(d) -> dict:
    return te.make_tab(d["true"], video_id=d["file"], source="guitarset", full_spans=[[0.0, d["duration_s"]]],
                       sparse=False)


# --------------------------------------------------------------------------- Basic Pitch labels for training
def bp_labeled(d) -> list[dict]:
    """Basic Pitch notes of a file with the true position copied onto those matched one-to-one to a true note
    (same pitch, +-50 ms after the file's offset estimate); unmatched notes stay unlabeled."""
    if "_bp_lab" in d:
        return d["_bp_lab"]
    if not d.get("bp"):   # no Basic Pitch output (GZ2H lessons, tab_seq records)
        d["_bp_lab"] = []
        return []
    bp = d["bp"]
    if "spans" in d:   # on-screen videos: only inside the labeled runs (outside them nothing can be labeled)
        bp = [n for n in bp if any(a - 0.2 <= n["t"] <= b + 0.2 for a, b in d["spans"])]
    off = te.estimate_offset(d["true"], bp)["offset_s"] if bp else 0.0
    pairs = te.match_notes(d["true"], bp, 0.05, off)
    out = [dict(n, string=None, fret=None) for n in bp]
    for i, j in pairs:
        out[j]["string"], out[j]["fret"] = d["true"][i]["string"], d["true"][i]["fret"]
    d["_bp_lab"] = out
    return out


def noise_stats(players=SPLIT["train"]) -> dict:
    """Basic Pitch error rates against the true notes, pooled over the given players."""
    n_true = n_bp = matched = octv = 0
    jit = []
    for d in files_of(players):
        off = te.estimate_offset(d["true"], d["bp"])["offset_s"]
        pairs = te.match_notes(d["true"], d["bp"], 0.05, off)
        n_true += len(d["true"]); n_bp += len(d["bp"]); matched += len(pairs)
        jit += [d["bp"][j]["t"] - d["true"][i]["t"] - off for i, j in pairs]
        octv += te.octave_errors(d["true"], d["bp"], pairs, 0.05, off)["count"]
    sd = statistics.pstdev(jit)
    return {"players": list(players), "true_notes": n_true, "bp_notes": n_bp, "matched_50ms": matched,
            "drop": round(1 - matched / n_true, 4), "extra_per_true_note": round((n_bp - matched) / n_true, 4),
            "octave_per_true_note": round(octv / n_true, 4), "jitter_sd_s": round(sd, 4),
            "jitter_mad_s": round(statistics.median(abs(x - statistics.median(jit)) for x in jit), 4)}


def noise_rates() -> fg.NoiseRates:
    f = STATE / "noise_stats.json"
    s = json.loads(f.read_text()) if f.exists() else None
    if not s:
        return fg.NoiseRates()
    # octave errors are part of the drops in matching; split them out so drop + octave = 1 - recall
    return fg.NoiseRates(drop=max(0.0, s["drop"] - s["octave_per_true_note"]), extra=s["extra_per_true_note"],
                         octave=s["octave_per_true_note"], jitter_s=min(s["jitter_sd_s"], 0.025))


# --------------------------------------------------------------------------- decoders
def hmm_path(name):
    return STATE / f"hmm_{name}.json"


def load_costs(name) -> fg.HandCosts:
    return fg.HandCosts.from_json(json.loads(hmm_path(name).read_text()))


def neg_cnn(notes, key="cnn") -> np.ndarray:
    ex = np.zeros((len(notes), 7))
    for i, n in enumerate(notes):
        p = n.get(key)
        if p is not None:
            ex[i, 1:] = -np.log(np.asarray(p) + 1e-3)
    return ex


def pos_acc(files, dec, kind="true") -> tuple[int, int]:
    """Exact position over labeled notes, aligned by index (inputs are the labeled notes themselves)."""
    k = n = 0
    for d in files:
        ns = d["true"] if kind == "true" else bp_labeled(d)
        out = dec(ns)
        for a, b in zip(ns, out):
            if a.get("string") is None:
                continue
            n += 1
            k += b is not None and (a["string"], a["fret"]) == tuple(b)
    return k, n


def cmd_noise_stats(a):
    s = noise_stats()
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "noise_stats.json").write_text(json.dumps(s, indent=1))
    log(json.dumps(s))


def fit_hmms(train_players, tag="main", w_trans=None, w_extra=None, dev_players=None, key="cnn", train_filter=None):
    """Fit the learned decoder on train players; tune w_trans (and w_extra for +cnn) on dev unless given."""
    tr = [d for d in files_of(train_players) if train_filter is None or train_filter(d)]
    L = fg.fit_hand_costs([d["true"] for d in tr], log=None)
    tune = {}
    if w_trans is None:
        dev = files_of(dev_players)
        grid = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]
        sc = {}
        for w in grid:
            L.w_trans = w
            k, n = pos_acc(dev, lambda ns: fg.decode(ns, L))
            sc[w] = k / n
        w_trans = max(grid, key=lambda w: sc[w])
        tune["w_trans_dev"] = sc
    L.w_trans = w_trans
    Lc = fg.HandCosts.from_json(L.to_json())
    Lc.name = "learned+cnn"
    if w_extra is None:
        dev = files_of(dev_players)
        grid = [0.25, 0.5, 0.75, 1.0, 1.5]
        sc = {}
        for w in grid:
            Lc.w_extra = w
            k, n = pos_acc(dev, lambda ns: fg.decode(ns, Lc, extra=neg_cnn(ns, key)))
            sc[w] = k / n
        w_extra = max(grid, key=lambda w: sc[w])
        tune["w_extra_cnn_dev"] = sc
    Lc.w_extra = w_extra
    L.meta.update(tag=tag, train_players=list(train_players), tune=tune)
    Lc.meta.update(tag=tag, train_players=list(train_players), tune=tune)
    return L, Lc


def cmd_hmm(a):
    STATE.mkdir(parents=True, exist_ok=True)
    hs = fg.HandCosts.hand_set()
    hmm_path("hand_set").write_text(json.dumps(hs.to_json()))
    t0 = time.time()
    L, Lc = fit_hmms(SPLIT["train"], dev_players=SPLIT["dev"])
    log(f"fit+tune {time.time() - t0:.1f}s; tune {L.meta['tune']}")
    hmm_path("learned").write_text(json.dumps(L.to_json()))
    hmm_path("learned_cnn").write_text(json.dumps(Lc.to_json()))
    if "cnn_ft" in files_of(SPLIT["dev"])[0]["true"][0]:
        _, Lf = fit_hmms(SPLIT["train"], w_trans=L.w_trans, dev_players=SPLIT["dev"], key="cnn_ft")
        Lf.name = "learned+cnn_ft"
        hmm_path("learned_cnn_ft").write_text(json.dumps(Lf.to_json()))
        k, n = pos_acc(files_of(SPLIT["dev"]), lambda ns: fg.decode(ns, Lf, extra=neg_cnn(ns, "cnn_ft")))
        log(f"dev learned_cnn_ft: {k}/{n} = {k / n:.4f} (w_extra {Lf.w_extra}; {Lf.meta['tune']})")
    for name, c, ex in (("hand_set", hs, False), ("learned", L, False), ("learned_cnn", Lc, True)):
        k, n = pos_acc(files_of(SPLIT["dev"]), lambda ns: fg.decode(ns, c, extra=neg_cnn(ns) if ex else None))
        log(f"dev {name}: {k}/{n} = {k / n:.4f}")


# --------------------------------------------------------------------------- neural training
def _crop(ns, rng, crop):
    if len(ns) <= crop:
        return ns
    s = rng.randrange(0, len(ns) - crop + 1)
    return ns[s: s + crop]


def train_nn(variant: str, seed: int, train_players, dev_players, tag: str, epochs: int | None = None,
             fixed_epochs: bool = False, device: str = DEVICE, quiet=False, train_filter=None,
             train_files: list | None = None, dev_files: list | None = None) -> dict:
    """Train one neural model; checkpoint every epoch; resumable; returns the run summary.
    `fixed_epochs`: train exactly `epochs` epochs and keep the last (no dev selection; used for LOPO)."""
    import torch
    from tutortab import fingering_nn as fnn
    cfg = VARIANTS[variant]
    out = CK / tag / f"{variant}-s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    epochs = epochs or HP["epochs"]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = train_files if train_files is not None else \
        [d for d in files_of(train_players) if train_filter is None or train_filter(d)]
    dev = dev_files if dev_files is not None else (files_of(dev_players) if dev_players else [])
    nfeat = fg.N_FEAT_BASE + (6 if cfg["cnn"] else 0) + (fnn.N_CONT if cfg.get("cont") else 0)
    model = fnn.PlayingNet(nfeat, HP["hidden"], HP["layers"], HP["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * HP["steps_per_epoch"])
    hist, best, ep0 = [], None, 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, ep0 = ck["hist"], ck["best"], ck["epoch"]
        rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        log(f"{tag}/{variant}-s{seed}: resume at epoch {ep0}")
    noise = noise_rates() if cfg["noise"] == "synthetic" else None
    weights = [len(d["true"]) * d.get("_weight", 1) for d in tr]   # crops sampled by note count
    dev_kind = "bp" if cfg["bp"] else "true"
    dev_noisy = None
    if noise is not None and dev:   # fixed synthetic-noise dev inputs (seeded by file)
        dev_noisy = [(d, fg.add_detector_noise(d["true"], random.Random(f"dev-{d['file']}"), noise)) for d in dev]
    t_start = time.time()
    for ep in range(ep0, epochs):
        model.train()
        tl, tn = 0.0, 0
        for step in range(HP["steps_per_epoch"]):
            exs = []
            for _ in range(HP["batch"]):
                d = rng.choices(tr, weights)[0]
                src = bp_labeled(d) if (cfg["bp"] and d.get("bp") and rng.random() < 0.5) else d["true"]
                if not src:
                    src = d["true"]
                ns = augment_crop(src, rng, noise)
                exs.append(fnn.make_example(ns, cfg["cnn"], cfg.get("key", "cnn"), cfg.get("cont", False)))
            P, X, M, Y, lens = fnn.collate(exs, device)
            lg = model(P, X, M, lens)
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 6), Y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += float(loss) * int((Y >= 0).sum()); tn += int((Y >= 0).sum())
        rec = {"epoch": ep + 1, "train_loss": round(tl / max(1, tn), 4)}
        if dev:
            rec["dev_acc"] = round(dev_accuracy(model, dev, cfg["cnn"], dev_kind, dev_noisy, device,
                                                cfg.get("key", "cnn")), 4)
        hist.append(rec)
        improved = dev and (best is None or rec["dev_acc"] > best["dev_acc"])
        if improved:
            best = dict(rec)
            fnn.save(model, out / "best.pt", variant=variant, seed=seed, tag=tag, epoch=ep + 1, hp=HP)
        if fixed_epochs or not dev:
            fnn.save(model, out / "best.pt", variant=variant, seed=seed, tag=tag, epoch=ep + 1, hp=HP)
            best = dict(rec)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                    "best": best, "epoch": ep + 1, "rng": rng.getstate(), "torch_rng": torch.get_rng_state()},
                   last.with_suffix(".tmp"))
        last.with_suffix(".tmp").rename(last)
        if not quiet:
            log(f"{tag}/{variant}-s{seed} ep {ep + 1}: {rec}")
        if dev and not fixed_epochs and best and ep + 1 - best["epoch"] >= HP["patience"]:
            break
    summ = {"variant": variant, "seed": seed, "tag": tag, "train_players": list(train_players or []),
            "dev_players": list(dev_players or []), "train_files": len(tr), "train_notes": sum(len(d["true"]) for d in tr),
            "dev_files": [d["file"] for d in dev] if len(dev) < 20 else len(dev), "best": best, "epochs_run": len(hist), "history": hist,
            "train_seconds_this_session": round(time.time() - t_start, 1), "device": device, "hp": HP,
            "noise_rates": noise.__dict__ if noise else None}
    done.write_text(json.dumps(summ, indent=1))
    last.unlink(missing_ok=True)
    return summ


def augment_crop(src, rng, noise):
    from tutortab import fingering_nn as fnn
    return fnn.augment(_crop(src, rng, HP["crop"]), rng, noise=noise)


def dev_accuracy(model, dev, use_cnn, kind, dev_noisy, device, key="cnn") -> float:
    from tutortab import fingering_nn as fnn
    k = n = 0
    pairs = dev_noisy if dev_noisy is not None else [(d, d["true"] if kind == "true" else bp_labeled(d)) for d in dev]
    for d, ns in pairs:
        lp = fnn.log_probs(model, ns, use_cnn, device, key)
        out = fg.decode_events_only(ns, lp)
        for a, b in zip(ns, out):
            if a.get("string") is None:
                continue
            n += 1
            k += b is not None and (a["string"], a["fret"]) == tuple(b)
    return k / max(1, n)


def cmd_nn(a):
    import torch
    torch.set_num_threads(a.threads)
    s = train_nn(a.variant, a.seed, SPLIT["train"], SPLIT["dev"], "main", device=a.device)
    log(json.dumps({k: s[k] for k in ("variant", "seed", "best", "epochs_run")}))


def cmd_nn_all(a):
    for v in a.variants.split(","):
        for s in SEEDS:
            r = train_nn(v, s, SPLIT["train"], SPLIT["dev"], "main", device=a.device, quiet=True)
            log(f"main {v} s{s}: best {r['best']} after {r['epochs_run']} epochs")


# --------------------------------------------------------------------------- neural decoders
_MODELS = {}


def nn_model(tag, variant, seed):
    from tutortab import fingering_nn as fnn
    k = (tag, variant, seed)
    if k not in _MODELS:
        _MODELS[k] = fnn.load(CK / tag / f"{variant}-s{seed}" / "best.pt")[0]
    return _MODELS[k]


def nn_logp(models, ns, use_cnn, key="cnn"):
    from tutortab import fingering_nn as fnn
    lps = [fnn.log_probs(m, ns, use_cnn, key=key) for m in models]
    if len(lps) == 1:
        return lps[0]
    # ensemble: mean of probabilities
    with np.errstate(divide="ignore"):
        return np.log(np.mean([np.exp(x) for x in lps], axis=0))


def nn_decoder(models, use_cnn, hmm: fg.HandCosts | None = None, lam: float = 1.0, key="cnn"):
    def dec(ns):
        lp = nn_logp(models, ns, use_cnn, key)
        if hmm is None:
            return fg.decode_events_only(ns, np.where(np.isfinite(lp), lp, -1e9))
        c = fg.HandCosts.from_json(hmm.to_json())
        c.w_extra = lam
        return fg.decode(ns, c, extra=np.where(np.isfinite(lp), -lp, 1e9))
    return dec


def tune_lambda(models, use_cnn, hmm, dev, kind="true", grid=(0.1, 0.15, 0.25, 0.35, 0.5, 1.0, 2.0, 4.0), key="cnn") -> tuple[float, dict]:
    sc = {}
    for lam in grid:
        k, n = pos_acc(dev, nn_decoder(models, use_cnn, hmm, lam, key), kind)
        sc[lam] = round(k / n, 4)
    return max(grid, key=lambda l: sc[l]), sc


# --------------------------------------------------------------------------- scoring
def baseline_decoders():
    lf, np_ = LowestFret(), NearestPrevious()
    opts = lambda ns: [te.positions_for(n["pitch"], "standard", 0, 22) for n in ns]  # noqa: E731

    def cnn_argmax(ns):
        out = []
        for n, o in zip(ns, opts(ns)):
            if not o:
                out.append(None)
            elif len(o) == 1 or n.get("cnn") is None:
                out.append(o[0])
            else:
                s = max(range(6), key=lambda k: n["cnn"][k]) + 1
                out.append((s, n["pitch"] - te.OPEN_MIDI[s]))
        return out
    return {"lowest_fret": lambda ns: lf.choose(ns, opts(ns), None, 0, "standard"),
            "nearest_previous": lambda ns: np_.choose(ns, opts(ns), None, 0, "standard"),
            "string_cnn": cnn_argmax}


def score(dec, files, kind: str) -> dict:
    """Run a decoder on every file (kind: 'true' notes, 'bp' Basic Pitch notes, or 'noisy' synthetic noise) and
    score with tab_eval; returns per-file compact counts + per-note records for breakdowns."""
    from run_tab_baseline import compact
    per = []
    notes_rec = []
    rates = noise_rates()
    for d in files:
        if kind == "true":
            ns = [dict(n) for n in d["true"]]
        elif kind == "bp":
            ns = [dict(n) for n in d["bp"]]
        else:
            ns = fg.add_detector_noise(d["true"], random.Random(f"test-{d['file']}"), rates)
            for n in ns:
                if n.get("noise"):
                    n["cnn"] = n["cnn_ft"] = None
        # decoders see onset, pitch, duration and audio evidence only, never the labels
        ns = [{k: n.get(k) for k in ("t", "pitch", "dur", "cnn", "cnn_ft", "noise")} for n in ns]
        out = dec(ns)
        for n, p in zip(ns, out):
            n["string"], n["fret"] = (tuple(p) if p else (None, None))
        pred = te.make_tab([{k: n.get(k) for k in ("t", "pitch", "dur", "string", "fret")} for n in ns],
                           video_id=d["file"], source=kind, full_spans=None, sparse=False)
        ref = ref_tab(d)
        r = te.evaluate(ref, pred, offset=(0.0 if kind == "true" else "auto"))
        c = compact(r)
        c.update(file=d["file"], mode=d["mode"], style=d["style"], player=d["player"])
        if kind == "noisy":   # surviving labeled notes, aligned by identity
            lab = [n for n in ns if not n.get("noise")]
            c["noisy_labeled"] = len(lab)
        per.append(c)
        if kind == "true":
            for a, b in zip(d["true"], ns):
                notes_rec.append((d["file"], d["mode"], d["style"], d["player"], a["string"], a["fret"],
                                  b["string"], b["fret"], len(te.positions_for(a["pitch"], "standard", 0, 22))))
    return {"per_file": per, "notes": notes_rec}


def bootstrap(per, key, B=2000, seed=0) -> dict:
    ks = np.array([(p[key] or {}).get("k", 0) for p in per], dtype=float)
    ns = np.array([(p[key] or {}).get("n", 0) for p in per], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(B, len(per)))
    r = ks[idx].sum(1) / np.maximum(ns[idx].sum(1), 1)
    p = ks.sum() / max(ns.sum(), 1)
    return {"k": int(ks.sum()), "n": int(ns.sum()), "p": round(float(p), 4),
            "ci95_files": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]}


def summarize(sc: dict, kind: str) -> dict:
    from run_tab_baseline import pool_compact
    per = sc["per_file"]
    out = {}
    if kind == "true":
        out["position_exact"] = bootstrap(per, "pos_exact")
        for m in ("comp", "solo"):
            out[f"position_exact_{m}"] = bootstrap([p for p in per if p["mode"] == m], "pos_exact")
        pc = pool_compact(per)
        out["playability"] = pc.get("playability_pred")
    else:
        out["e2e_recall"] = bootstrap(per, "e2e_recall")
        out["e2e_precision"] = bootstrap(per, "e2e_precision")
        out["position_exact_matched"] = bootstrap(per, "pos_exact")
        for m in ("comp", "solo"):
            out[f"e2e_recall_{m}"] = bootstrap([p for p in per if p["mode"] == m], "e2e_recall")
        out["playability"] = pool_compact(per).get("playability_pred")
    return out


def breakdown(notes_rec) -> dict:
    """Exact-position accuracy (index-aligned true notes) by style, mode, true fret region, number of candidates,
    and the main confusion types."""
    def acc(rows):
        k = sum(r[4] == r[6] and r[5] == r[7] for r in rows)
        return {"k": k, "n": len(rows), "p": round(k / len(rows), 4) if rows else None}
    g = defaultdict(list)
    for r in notes_rec:
        g[("style", r[2])].append(r)
        g[("mode", r[1])].append(r)
        reg = "open" if r[5] == 0 else "1-4" if r[5] <= 4 else "5-8" if r[5] <= 8 else "9-12" if r[5] <= 12 else "13+"
        g[("true_fret", reg)].append(r)
        g[("candidates", str(r[8]))].append(r)
    out = defaultdict(dict)
    for (a, b), rows in sorted(g.items()):
        out[a][b] = acc(rows)
    wrong = [r for r in notes_rec if not (r[4] == r[6] and r[5] == r[7]) and r[6] is not None]
    if wrong:
        df = [r[7] - r[5] for r in wrong]
        out["errors"] = {"n": len(wrong),
                         "pred_higher_on_neck": round(sum(x > 0 for x in df) / len(df), 4),
                         "open_string_missed": round(sum(r[5] == 0 for r in wrong) / len(wrong), 4),
                         "open_string_wrongly_used": round(sum(r[7] == 0 for r in wrong) / len(wrong), 4),
                         "fret_distance_median": statistics.median(abs(x) for x in df),
                         "fret_distance_ge_5": round(sum(abs(x) >= 5 for x in df) / len(df), 4)}
    return dict(out)


def _pos_key(per):
    for p in per:
        p["pos_exact"] = p["position"]["exact"]
    return per


def cmd_eval(a):
    t0 = time.time()
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() and a.keep else {}
    dev, test = files_of(SPLIT["dev"]), files_of(SPLIT["test"])
    hs, L, Lc = load_costs("hand_set"), load_costs("learned"), load_costs("learned_cnn")
    decs = dict(baseline_decoders())
    decs["hmm_hand_set"] = lambda ns: fg.decode(ns, hs)
    decs["hmm_learned"] = lambda ns: fg.decode(ns, L)
    decs["hmm_learned+cnn"] = lambda ns: fg.decode(ns, Lc, extra=neg_cnn(ns))
    if hmm_path("learned_cnn_ft").exists():
        Lf = load_costs("learned_cnn_ft")
        decs["hmm_learned+cnn_ft"] = lambda ns: fg.decode(ns, Lf, extra=neg_cnn(ns, "cnn_ft"))
    only = set(a.only.split(",")) if a.only else None
    neural_meta = {}
    for v, cfg in VARIANTS.items():
        seeds = [s for s in SEEDS if (CK / "main" / f"{v}-s{s}" / "best.pt").exists()]
        if not seeds or (only and not any(o.startswith(f"nn_{v}") for o in only)):
            continue
        hmm = Lc if cfg["cnn"] else L
        kind = "bp" if cfg["bp"] else "true"
        key = cfg.get("key", "cnn")
        for s in seeds:
            m = [nn_model("main", v, s)]
            decs[f"nn_{v}/s{s}"] = nn_decoder(m, cfg["cnn"], key=key)
            lam, sc = tune_lambda(m, cfg["cnn"], hmm, dev, kind, key=key)
            decs[f"nn_{v}+hmm/s{s}"] = nn_decoder(m, cfg["cnn"], hmm, lam, key)
            neural_meta[f"{v}/s{s}"] = {"lambda": lam, "lambda_dev": sc,
                                        "run": json.loads((CK / "main" / f"{v}-s{s}" / "done.json").read_text())
                                        if (CK / "main" / f"{v}-s{s}" / "done.json").exists() else None}
        ms = [nn_model("main", v, s) for s in seeds]
        lam, sc = tune_lambda(ms, cfg["cnn"], hmm, dev, kind, key=key)
        decs[f"nn_{v}+hmm/ensemble"] = nn_decoder(ms, cfg["cnn"], hmm, lam, key)
        neural_meta[f"{v}/ensemble"] = {"lambda": lam, "lambda_dev": sc, "seeds": seeds}
        log(f"tuned {v}: ensemble lambda {lam} {sc}")
    out = res.get("test", {})
    dev_out = res.get("dev", {})
    for name, dec in decs.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        blk = {}
        for kind in ("true", "bp", "noisy"):
            sc = score(dec, test, kind)
            _pos_key(sc["per_file"])
            blk[kind] = summarize(sc, kind)
            if kind == "true":
                blk["breakdown_true"] = breakdown(sc["notes"])
                blk["per_file_true"] = {p["file"]: p["pos_exact"]["p"] for p in sc["per_file"]}
        out[name] = blk
        dsc = score(dec, dev, "true")
        _pos_key(dsc["per_file"])
        dev_out[name] = {"position_exact": bootstrap(dsc["per_file"], "pos_exact")}
        log(f"{name}: test true {blk['true']['position_exact']['p']} bp e2e {blk['bp']['e2e_recall']['p']} "
            f"noisy pos {blk['noisy']['position_exact_matched']['p']} ({time.time() - t0:.0f}s)")
    # human reference playability on test
    from run_tab_baseline import compact, pool_compact
    per = [compact(te.evaluate(ref_tab(d), ref_tab(d), offset=0.0)) for d in test]
    res["human_playability_test"] = pool_compact(per).get("playability_ref")
    res["test"], res["dev"] = out, dev_out
    res["neural_meta"] = {**res.get("neural_meta", {}), **neural_meta}
    res["seed_summary"] = seed_summary(out)
    res["noise_stats_train"] = json.loads((STATE / "noise_stats.json").read_text()) if (STATE / "noise_stats.json").exists() else None
    res["hmm"] = {n: json.loads(hmm_path(n).read_text()) for n in ("hand_set", "learned", "learned_cnn")}
    res.update(ABOUT)
    write_results(res)
    log(f"eval done in {time.time() - t0:.0f}s")


def seed_summary(out) -> dict:
    """Mean / sd / min / max over seeds for each neural decoder."""
    groups = defaultdict(list)
    for name, blk in out.items():
        if "/s" in name:
            groups[name.split("/s")[0]].append(blk)
    res = {}
    for g, bl in groups.items():
        def st(get):
            xs = [get(b) for b in bl]
            return {"mean": round(statistics.mean(xs), 4), "sd": round(statistics.pstdev(xs), 4),
                    "min": round(min(xs), 4), "max": round(max(xs), 4), "seeds": len(xs)}
        res[g] = {"position_exact_true": st(lambda b: b["true"]["position_exact"]["p"]),
                  "position_exact_true_comp": st(lambda b: b["true"]["position_exact_comp"]["p"]),
                  "position_exact_true_solo": st(lambda b: b["true"]["position_exact_solo"]["p"]),
                  "e2e_recall_bp": st(lambda b: b["bp"]["e2e_recall"]["p"]),
                  "position_exact_noisy": st(lambda b: b["noisy"]["position_exact_matched"]["p"])}
    return res


def write_results(res):
    order = ["about", "split", "data", "seeds", "augmentation", "noise_model", "attribution"]
    res = {**{k: res[k] for k in order if k in res}, **{k: v for k, v in res.items() if k not in order}}
    RESULTS.write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- leave one player out
def cmd_lopo(a):
    """Final model per fold: train on the other 5 players, fixed epochs (median best epoch of the main runs), fixed
    w_trans / w_extra / lambda from the main dev tuning; score the held-out player once."""
    v = a.variant
    cfg = VARIANTS[v]
    main = [json.loads((CK / "main" / f"{v}-s{s}" / "done.json").read_text()) for s in SEEDS]
    ep = int(statistics.median(m["best"]["epoch"] for m in main))
    L0, Lc0 = load_costs("learned"), load_costs("learned_cnn")
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    lam = res.get("neural_meta", {}).get(f"{v}/ensemble", {}).get("lambda")
    if lam is None:
        sys.exit("run eval on the main split first (lambda comes from its dev tuning)")
    fold_out = {}
    lopo_f = STATE / f"lopo_{v}.json"
    if lopo_f.exists():
        fold_out = json.loads(lopo_f.read_text())
    for p in PLAYERS:
        if p in fold_out and fold_out[p].get("complete"):
            continue
        trp = [q for q in PLAYERS if q != p]
        L, Lc = fit_hmms(trp, tag=f"lopo{p}", w_trans=L0.w_trans, w_extra=Lc0.w_extra)
        hmm = Lc if cfg["cnn"] else L
        ms = []
        for s in LOPO_SEEDS:
            r = train_nn(v, s, trp, None, f"lopo{p}", epochs=ep, fixed_epochs=True, device=a.device, quiet=True)
            log(f"lopo {p} {v} s{s}: {r['best']}")
            ms.append(nn_model(f"lopo{p}", v, s))
        test = files_of([p])
        blk = {"epochs": ep, "lambda": lam}
        decs = {"nearest_previous": baseline_decoders()["nearest_previous"], "hmm_hand_set": lambda ns: fg.decode(ns, fg.HandCosts.hand_set()),
                "hmm_learned": lambda ns: fg.decode(ns, L), "hmm_learned+cnn": lambda ns: fg.decode(ns, Lc, extra=neg_cnn(ns)),
                "string_cnn": baseline_decoders()["string_cnn"]}
        for s, m in zip(LOPO_SEEDS, ms):
            decs[f"nn_{v}+hmm/s{s}"] = nn_decoder([m], cfg["cnn"], hmm, lam)
        for name, dec in decs.items():
            sc = score(dec, test, "true")
            _pos_key(sc["per_file"])
            blk[name] = {"position_exact": bootstrap(sc["per_file"], "pos_exact"),
                         "comp": bootstrap([q for q in sc["per_file"] if q["mode"] == "comp"], "pos_exact"),
                         "solo": bootstrap([q for q in sc["per_file"] if q["mode"] == "solo"], "pos_exact"),
                         "per_file": [(q["file"], q["pos_exact"]["k"], q["pos_exact"]["n"]) for q in sc["per_file"]]}
            if name.startswith("nn_") or name.startswith("hmm_learned"):
                bsc = score(dec, test, "bp")
                _pos_key(bsc["per_file"])
                blk[name]["e2e_recall_bp"] = bootstrap(bsc["per_file"], "e2e_recall")
        blk["complete"] = True
        fold_out[p] = blk
        lopo_f.write_text(json.dumps(fold_out))
        log(f"lopo fold {p}: nn {blk[f'nn_{v}+hmm/s{LOPO_SEEDS[0]}']['position_exact']['p']} "
            f"hmm_learned {blk['hmm_learned']['position_exact']['p']} nearest {blk['nearest_previous']['position_exact']['p']}")
    # pooled over all 360 files: bootstrap over files
    pooled = {}
    for name in fold_out[PLAYERS[0]]:
        if not isinstance(fold_out[PLAYERS[0]][name], dict) or "per_file" not in fold_out[PLAYERS[0]][name]:
            continue
        per = [{"file": f, "x": {"k": k, "n": n}} for p in PLAYERS for f, k, n in fold_out[p][name]["per_file"]]
        pooled[name] = {"all_360_files": bootstrap(per, "x"),
                        "per_player": {p: fold_out[p][name]["position_exact"]["p"] for p in PLAYERS},
                        "comp": bootstrap([q for q in per if q["file"].endswith("comp")], "x"),
                        "solo": bootstrap([q for q in per if q["file"].endswith("solo")], "x")}
        if "e2e_recall_bp" in fold_out[PLAYERS[0]][name]:
            k = sum(fold_out[p][name]["e2e_recall_bp"]["k"] for p in PLAYERS)
            n = sum(fold_out[p][name]["e2e_recall_bp"]["n"] for p in PLAYERS)
            pooled[name]["e2e_recall_bp_pooled"] = te.prop(k, n)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res.setdefault("leave_one_player_out", {})[v] = {"variant": v, "epochs_fixed": ep, "lambda_fixed": lam, "seeds": LOPO_SEEDS,
                                   "w_trans_fixed": L0.w_trans, "w_extra_cnn_fixed": Lc0.w_extra,
                                   "note": "each fold trains on the other 5 players; nothing tuned on the held-out player",
                                   "pooled": pooled}
    write_results(res)


# --------------------------------------------------------------------------- new player AND new song
def prog_of(d) -> str:
    """Progression number of a GuitarSet file ('BN1-129-Eb' -> '1'); both tempos/keys of a progression share it."""
    return d["file"].split("_")[1].split("-")[0][-1]


def cmd_songcv(a):
    """Every GuitarSet piece is played by all six players, so the player split still shows the test player's
    songs (played by others) in training. Here, fold k = progression number k (1..3, both tempos, all 5 styles):
    train on players 00-03 without progression k, test on player 05's progression-k files. Same fixed settings as
    lopo (epochs, w_trans, w_extra, lambda from the main dev tuning). Compare with the main-split models on the
    same files (`main_models_same_files`)."""
    v = a.variant
    cfg = VARIANTS[v]
    main = [json.loads((CK / "main" / f"{v}-s{s}" / "done.json").read_text()) for s in SEEDS]
    ep = int(statistics.median(m["best"]["epoch"] for m in main))
    L0, Lc0 = load_costs("learned"), load_costs("learned_cnn")
    res = json.loads(RESULTS.read_text())
    lam = res["neural_meta"][f"{v}/ensemble"]["lambda"]
    f_out = STATE / f"songcv_{v}.json"
    folds = json.loads(f_out.read_text()) if f_out.exists() else {}
    for k in ("1", "2", "3"):
        if folds.get(k, {}).get("complete"):
            continue
        flt = lambda d, k=k: prog_of(d) != k  # noqa: E731
        L, Lc = fit_hmms(SPLIT["train"], tag=f"song{k}", w_trans=L0.w_trans, w_extra=Lc0.w_extra, train_filter=flt)
        hmm = Lc if cfg["cnn"] else L
        ms = []
        for s in SEEDS:
            r = train_nn(v, s, SPLIT["train"], None, f"song{k}", epochs=ep, fixed_epochs=True, device=a.device,
                         quiet=True, train_filter=flt)
            log(f"songcv {k} {v} s{s}: {r['best']}")
            ms.append(nn_model(f"song{k}", v, s))
        test = [d for d in files_of(SPLIT["test"]) if prog_of(d) == k]
        bl = baseline_decoders()
        decs = {"nearest_previous": bl["nearest_previous"], "string_cnn": bl["string_cnn"],
                "hmm_hand_set": lambda ns: fg.decode(ns, fg.HandCosts.hand_set()),
                "hmm_learned": lambda ns: fg.decode(ns, L), "hmm_learned+cnn": lambda ns: fg.decode(ns, Lc, extra=neg_cnn(ns))}
        for s, m in zip(SEEDS, ms):
            decs[f"nn_{v}+hmm/s{s}"] = nn_decoder([m], cfg["cnn"], hmm, lam)
        decs[f"nn_{v}+hmm/ensemble"] = nn_decoder(ms, cfg["cnn"], hmm, lam)
        # the main-split models (which saw progression k played by players 00-03) on the same files
        Lm, Lcm = load_costs("learned"), load_costs("learned_cnn")
        mm = [nn_model("main", v, s) for s in SEEDS]
        decs["main_models_same_files/hmm_learned"] = lambda ns: fg.decode(ns, Lm)
        decs["main_models_same_files/hmm_learned+cnn"] = lambda ns: fg.decode(ns, Lcm, extra=neg_cnn(ns))
        decs[f"main_models_same_files/nn_{v}+hmm/ensemble"] = nn_decoder(mm, cfg["cnn"], Lcm if cfg["cnn"] else Lm, lam)
        blk = {"test_files": len(test), "epochs": ep}
        for name, dec in decs.items():
            sc = score(dec, test, "true")
            _pos_key(sc["per_file"])
            blk[name] = {"per_file": [(q["file"], q["pos_exact"]["k"], q["pos_exact"]["n"]) for q in sc["per_file"]]}
        blk["complete"] = True
        folds[k] = blk
        f_out.write_text(json.dumps(folds))
        log(f"songcv fold {k} done")
    pooled = {}
    for name in folds["1"]:
        if not isinstance(folds["1"][name], dict):
            continue
        per = [{"file": f, "x": {"k": kk, "n": nn}} for k in folds for f, kk, nn in folds[k][name]["per_file"]]
        pooled[name] = {"all": bootstrap(per, "x"),
                        "comp": bootstrap([q for q in per if q["file"].endswith("comp")], "x"),
                        "solo": bootstrap([q for q in per if q["file"].endswith("solo")], "x")}
    res = json.loads(RESULTS.read_text())
    res.setdefault("new_player_and_new_song", {})[v] = {"variant": v, "epochs_fixed": ep, "lambda_fixed": lam,
                                      "design": "3 folds by progression number; train players 00-03 minus the fold's progressions; "
                                      "test player 05 on the fold's progressions (all 60 test files over the 3 folds)",
                                      "pooled": pooled}
    write_results(res)


def cmd_train_fold(a):
    """Train one fold model of lopo / songcv (same arguments those commands use), so folds can run in parallel."""
    import torch
    torch.set_num_threads(a.threads)
    v = a.variant
    main = [json.loads((CK / "main" / f"{v}-s{s}" / "done.json").read_text()) for s in SEEDS]
    ep = int(statistics.median(m["best"]["epoch"] for m in main))
    if a.kind == "lopo":
        if a.seed not in LOPO_SEEDS:
            log(f"lopo seed {a.seed} skipped (LOPO_SEEDS = {LOPO_SEEDS})")
            return
        trp = [q for q in PLAYERS if q != a.fold]
        r = train_nn(v, a.seed, trp, None, f"lopo{a.fold}", epochs=ep, fixed_epochs=True, quiet=True)
    else:
        flt = lambda d, k=a.fold: prog_of(d) != k  # noqa: E731
        r = train_nn(v, a.seed, SPLIT["train"], None, f"song{a.fold}", epochs=ep, fixed_epochs=True, quiet=True,
                     train_filter=flt)
    log(f"{a.kind} fold {a.fold} {v} s{a.seed}: {r['best']} ({r['train_notes']} train notes)")


# --------------------------------------------------------------------------- export for the harness
def cmd_export(a):
    """models/playing_model/: config.json + the learned decoder costs + the chosen neural checkpoints."""
    import shutil
    v = a.variant
    cfg = VARIANTS[v]
    res = json.loads(RESULTS.read_text())
    lam = res["neural_meta"][f"{v}/ensemble"]["lambda"]
    out = ROOT / "models/playing_model"
    out.mkdir(parents=True, exist_ok=True)
    hmm_name = "learned_cnn" if cfg["cnn"] else "learned"
    shutil.copy(hmm_path(hmm_name), out / "hmm.json")
    shutil.copy(hmm_path("learned"), out / "hmm_learned.json")
    ck = []
    for s in SEEDS:
        dst = out / f"{v}-s{s}.pt"
        shutil.copy(CK / "main" / f"{v}-s{s}" / "best.pt", dst)
        ck.append(dst.name)
    conf = {"variant": v, "use_cnn": cfg["cnn"], "lambda": lam, "checkpoints": ck, "hmm": "hmm.json",
            "cnn_model": "../../gta-features/models/string_cnn.pt (relative to the repo root's parent: "
                         "GH/gta-features/models/string_cnn.pt); falls back to models/string_cnn.pt",
            "trained_on": "GuitarSet players 00-03 (dev 04)", "created": time.strftime("%Y-%m-%d")}
    (out / "config.json").write_text(json.dumps(conf, indent=1))
    log(f"exported {v} -> {out}")


ABOUT = {
    "about": "Playing model (joint string+fret for a passage) on GuitarSet. scripts/train_playing_model.py; "
             "tutortab.fingering (decoders, augmentation, noise), tutortab.fingering_nn (BiGRU).",
    "split": {"train": SPLIT["train"], "dev": SPLIT["dev"], "test": SPLIT["test"],
              "rule": "by player (first two characters of the GuitarSet file name); tuned on dev only; test scored once"},
    "data": "GuitarSet: 360 files, 62,476 notes with exact string/fret (hexaphonic pickup). Basic Pitch notes on the "
            "mono mic audio, CLI defaults (cached by the eval harness). String CNN = gta-features/models/string_cnn.pt "
            "(trained on lesson silver labels; never saw GuitarSet).",
    "seeds": SEEDS,
    "augmentation": "per training crop (192 notes): with p=0.5 transpose by k semitones along the neck on the same "
                    "strings, k uniform among shifts in [-7, 7] that keep every fret in 0..22 (CNN probabilities keep "
                    "their strings, renormalised over the new valid strings); with p=0.5 time stretch x U(0.8, 1.25).",
    "noise_model": "c_noise: per crop, synthetic detector noise at the Basic Pitch error rates measured on the train "
                   "players (noise_stats_train): drop, extra notes (60% near a true pitch +-12/+-7/+-1, 40% random, "
                   "within +-0.3 s), octave errors (label removed), onset jitter (Gaussian). d_bp: half the crops "
                   "are real Basic Pitch notes of the train players, labeled where matched to a true note.",
    "metrics": "tab_eval: position exact among pitch-matched notes (given the true notes, offset 0); end to end = "
               "reference notes recovered with pitch+string+fret within +-50 ms (Basic Pitch input, offset estimated); "
               "playability pooled as in results/tab-eval-baseline.json. ci95_files = 2.5/97.5 percentiles of 2000 "
               "bootstrap resamples of test files (pooled ratio per resample).",
    "attribution": "GuitarSet: Q. Xi, R. Bittner, J. Pauwels, X. Ye, J. P. Bello, 'GuitarSet: A Dataset for Guitar "
                   "Transcription', ISMIR 2018. CC BY 4.0. Data not redistributed here.",
}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("noise-stats")
    sub.add_parser("hmm")
    p = sub.add_parser("nn"); p.add_argument("--variant", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=DEVICE); p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("nn-all"); p.add_argument("--variants", default="c,d,c_noise,d_bp"); p.add_argument("--device", default=DEVICE)
    p = sub.add_parser("eval"); p.add_argument("--only"); p.add_argument("--keep", action="store_true")
    p = sub.add_parser("lopo"); p.add_argument("--variant", default="d"); p.add_argument("--device", default=DEVICE)
    p = sub.add_parser("export"); p.add_argument("--variant", default="d")
    p = sub.add_parser("train-fold"); p.add_argument("--kind", choices=["lopo", "songcv"], required=True)
    p.add_argument("--fold", required=True); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variant", default="d"); p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("songcv"); p.add_argument("--variant", default="d"); p.add_argument("--device", default=DEVICE)
    a = ap.parse_args()
    {"noise-stats": cmd_noise_stats, "hmm": cmd_hmm, "nn": cmd_nn, "nn-all": cmd_nn_all, "eval": cmd_eval,
     "lopo": cmd_lopo, "export": cmd_export, "songcv": cmd_songcv, "train-fold": cmd_train_fold}[a.cmd](a)


if __name__ == "__main__":
    main()
