"""Train the chord model (tutortab.chord_model.ChordNet) on GuitarZero2Hero lesson chords + GuitarSet.

    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/train_chords.py --run c1 [--steps 8000] [--no-backing]

Train: lessons with split=train in data/eval/split.json, GuitarSet players 00-03. Model selection: dev lessons +
GuitarSet player 04, frame accuracy (root and majmin-style root+quality) with the dev items' backing variant 0
mixed in at 0 dB (logged) and without (selection). Test items are never loaded here.
Checkpoints: models/chords/<run>/{last.pt, best.pt, log.json} (gitignored). Resumable from last.pt.
Selection: clean dev score (mean of root and root+quality frame accuracy), or with --select clean+voice also dev
lessons overlaid with other dev lessons' talk. Dev backing is synthesized
from the dev labels (bass on the labelled root), so the with-backing number is logged but not trusted.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import chord_model as cm  # noqa: E402
from tutortab import chord_vocab as cv  # noqa: E402

LAB = cd.CACHE / "labels"
TABLAB = cd.CACHE / "tablabels"     # scripts/tab_chord_labels.py: play-along tab over the recording (full band)
WEAK = cd.CACHE / "weak"            # scripts/weak_labels.py: lesson chords aligned to the original recording


def frame_targets(lab: dict, T: int, n_weight: float = 0.3, solo_weight: float = 0.5):
    root = np.full(T, -1, np.int64)
    qual = np.full(T, -1, np.int64)
    bass = np.full(T, -1, np.int64)
    w = np.zeros(T, np.float32)
    for a, b in lab.get("n_spans", []):
        i0, i1 = int(a * cd.FPS), min(T, int(b * cd.FPS))
        root[i0:i1] = 12
        bass[i0:i1] = 12
        w[i0:i1] = n_weight
    for s in lab["spans"]:
        ch = tuple(s["chord"])
        i0, i1 = int(round(s["t"] * cd.FPS)), min(T, int(round(s["t_end"] * cd.FPS)))
        if i1 <= i0:
            continue
        if ch[0] is None:
            root[i0:i1] = 12
            bass[i0:i1] = 12
        else:
            root[i0:i1] = ch[0]
            qual[i0:i1] = cv.Q_INDEX[ch[1]]
            bass[i0:i1] = ch[2] if ch[2] is not None else ch[0]
        w[i0:i1] = solo_weight if s.get("mode") == "solo" else 1.0
    return root, qual, bass, w


def load_items(split: str, variants: int, with_backing: bool, n_weight: float = 0.3):
    sides = cd.splits()
    items = []
    for p in sorted(LAB.glob("*.json")):
        key = p.stem
        lab = json.loads(p.read_text())
        sp = lab["split"] if lab["kind"] == "gs" else sides.get(lab["id"])
        if sp != split:
            continue
        C = np.load(cd.feat_path(key))
        T = len(C)
        r, q, b, w = frame_targets(lab, T, n_weight=n_weight)
        if (w > 0).sum() < 10:
            continue
        bk = []
        if with_backing:
            for v in range(variants):
                fp = cd.feat_path(key, f"bk{v}")
                if fp.exists():
                    bk.append(np.load(fp))
        ch_idx = np.flatnonzero((w > 0) & (r >= 0) & (r < 12))
        n_idx = np.flatnonzero((w > 0) & (r == 12))
        items.append({"key": key, "kind": lab["kind"], "C": C, "bk": bk, "root": r, "qual": q, "bass": b, "w": w,
                      "lab_idx": ch_idx if len(ch_idx) else n_idx, "n_idx": n_idx,
                      "talk_idx": np.flatnonzero(r == 12) if lab["kind"] == "lesson" else n_idx})
    return items


SOURCES = {"tab": (TABLAB, "tab_*.json"), "screen": (WEAK, "orig_*.json"),
           "model": (cd.CACHE / "weak_model", "orig_*.json"), "template": (cd.CACHE / "weak_tmpl", "orig_*.json")}


EXCLUDE: set = set()      # --exclude-file: full-band item keys (tab_<id>, rec_<id>) kept out of training


def load_full_band(split: str, sources=("tab", "screen")) -> list[dict]:
    """Full-band items with partial labels: tab-rule beats (kind tab) and weak lesson->original spans (kind orig).
    Unlabelled frames carry weight 0 (no N targets: an unlabelled beat is unknown, not silence). Split comes from
    the label file (split_v2 side for tab videos; the lesson's side, test when either side is test, for originals)."""
    items, seen = [], set()
    # one label source per original, in this order; the template teacher (ablation) replaces the on-screen labels of
    # the originals it covers (it holds their template-agreeing part plus in-vocabulary template spans outside them)
    order = ("tab", "template", "screen", "model") if "template" in sources else ("tab", "screen", "model")
    for src in order:
        if src not in sources:
            continue
        d, pat = SOURCES[src]
        kind = "tab" if src == "tab" else "orig"
        fk = (lambda j: f"tab_{j['id']}") if src == "tab" else (lambda j: f"rec_{j['original']}")
        for p in sorted(d.glob(pat)):
            j = json.loads(p.read_text())
            if kind == "orig" and j["original"] in seen:
                continue
            if j.get("split") != split or not j.get("spans"):
                continue
            if kind == "orig" and split == "train" and not j.get("use_for_training"):
                continue     # unverified alignment or medium-confidence pair
            fp = cd.feat_path(fk(j))
            if not fp.exists():
                continue
            C = np.load(fp)
            T = len(C)
            if fk(j) in EXCLUDE:
                continue     # held out (e.g. the round-5 power-chord dev extension)
            if kind == "tab":
                spans = cd.held_spans(j)          # round 5: no single-beat labels in any weak training set
            else:
                bp = ROOT / "outputs/cache/beats_eval" / f"rec_{j['original']}.npz"
                bs = float(np.median(np.diff(np.load(bp)["net_beats"]))) if bp.exists() else 0.0
                spans = [s for s in j["spans"] if s[1] - s[0] >= cd.HELD_BEATS * bs]
            lab = {"spans": [{"t": a, "t_end": b, "chord": c} for a, b, c in spans]}
            r, q, b, w = frame_targets(lab, T, n_weight=0.0)
            ch_idx = np.flatnonzero((w > 0) & (r >= 0) & (r < 12))
            if len(ch_idx) < 10:
                continue
            if kind == "orig":
                seen.add(j["original"])
            items.append({"key": fk(j), "kind": kind, "C": C, "bk": [], "root": r, "qual": q, "bass": b, "w": w,
                          "lab_idx": ch_idx, "n_idx": np.array([], np.int64), "talk_idx": np.array([], np.int64),
                          "channel": j.get("channel"), "source": src, "labelled_s": float((w > 0).sum() / cd.FPS)})
    return items


def shift_bins(X, k):
    """Pitch shift by k semitones (2k CQT bins), zero fill."""
    s = 2 * k
    if s == 0:
        return X
    Y = np.zeros_like(X)
    if s > 0:
        Y[:, s:] = X[:, :-s]
    else:
        Y[:, :s] = X[:, -s:]
    return Y


def voice_pool(items):
    """N spans of lessons (the teacher talking, no guitar) as a voice/noise source to lay over chord crops: full-band
    recordings carry vocals over chords, and without this the model learns that a voice means N."""
    return [it for it in items if it["kind"] == "lesson" and len(it["talk_idx"]) > 50]


def voice_crop(pool, rng, Tw):
    it = pool[rng.integers(len(pool))]
    c = it["talk_idx"][rng.integers(len(it["talk_idx"]))]
    s = int(np.clip(c - Tw // 2, 0, max(0, len(it["C"]) - Tw)))
    V = it["C"][s:s + Tw].astype(np.float32) * (it["root"][s:s + Tw] == 12)[:, None]
    if len(V) < Tw:
        V = np.pad(V, ((0, Tw - len(V)), (0, 0)))
    return V


def add_voice(G, V, snr):
    act = V.any(1)
    if not act.any():
        return G
    g = (G.mean() + 1e-6) / (V[act].mean() + 1e-6) * 10 ** (-snr / 20)
    return G + g * V[:len(G)]


def sample_batch(items, probs, rng, B, Tw, p_backing, p_shift, voices=None, p_voice=0.0, gain_db=0.0,
                 prep_version=1, input_mode="mix"):
    xs, rs, qs, bs, ws = [], [], [], [], []
    for _ in range(B):
        it = items[rng.choice(len(items), p=probs)]
        T = len(it["C"])
        pool = it["n_idx"] if (len(it["n_idx"]) and rng.random() < 0.12) else it["lab_idx"]   # crops centred on N 12 %
        c = pool[rng.integers(len(pool))]
        s = int(np.clip(c - rng.integers(0, Tw), 0, max(0, T - Tw)))
        e = s + Tw
        G = it["C"][s:e].astype(np.float32)
        if it["bk"] and rng.random() < p_backing:
            Bk = it["bk"][rng.integers(len(it["bk"]))][s:e].astype(np.float32)
            snr = rng.uniform(-6, 12)
            g = (G.mean() + 1e-6) / (Bk.mean() + 1e-6) * 10 ** (-snr / 20)
            G = G + g * Bk
        r0 = it["root"][s:e]
        if voices and rng.random() < p_voice and (r0[(r0 >= 0)] < 12).any():   # voice over chord frames, labels kept
            G = add_voice(G, voice_crop(voices, rng, Tw)[:len(G)], rng.uniform(-6, 12))
        if gain_db:
            G = G * 10 ** (rng.uniform(-gain_db, gain_db) / 20)
        if rng.random() < 0.5:     # spectral tilt / EQ
            f = np.linspace(-1, 1, cd.NBINS)
            curve = np.exp(rng.uniform(-1.2, 1.2) * f + rng.uniform(-0.5, 0.5) * np.sin(np.pi * f * rng.uniform(1, 4) + rng.uniform(0, 6)))
            G = G * curve[None, :]
        r, q, b, w = it["root"][s:e].copy(), it["qual"][s:e].copy(), it["bass"][s:e].copy(), it["w"][s:e].copy()
        k = int(rng.integers(-5, 7)) if rng.random() < p_shift else 0
        if k:
            G = shift_bins(G, k)
            m = (r >= 0) & (r < 12)
            r[m] = (r[m] + k) % 12
            m = (b >= 0) & (b < 12)
            b[m] = (b[m] + k) % 12
        n = len(G)
        if n < Tw:
            pad = Tw - n
            G = np.pad(G, ((0, pad), (0, 0)))
            r, q, b = (np.pad(z, (0, pad), constant_values=-1) for z in (r, q, b))
            w = np.pad(w, (0, pad))
        xs.append(cm.make_input(G, prep_version, input_mode))
        rs.append(r), qs.append(q), bs.append(b), ws.append(w)
    t = lambda z, dt: torch.from_numpy(np.stack(z).astype(dt))  # noqa: E731
    return t(xs, np.float32), t(rs, np.int64), t(qs, np.int64), t(bs, np.int64), t(ws, np.float32)


def masked_ce(logits, y, w):
    m = (y >= 0) & (w > 0)
    if m.sum() == 0:
        return logits.sum() * 0
    l = F.cross_entropy(logits[m], y[m], reduction="none")
    return (l * w[m]).sum() / w[m].sum()


def root_bass_sep(lr_, r, b, w):
    """Root vs bass: where the labelled bass differs from the root (inversions, a drone under moving chords), push the
    root head's probability of the bass note down: -log(1 - p_root[bass])."""
    m = (b >= 0) & (b < 12) & (r >= 0) & (r < 12) & (b != r) & (w > 0)
    if m.sum() == 0:
        return lr_.sum() * 0
    p = torch.softmax(lr_[m], -1).gather(1, b[m][:, None]).squeeze(1)
    return -(torch.log1p(-p.clamp(max=1 - 1e-4)) * w[m]).sum() / w[m].sum()


def evaluate(net, items, with_bk: bool, voices=None):
    """Frame accuracy on dev. with_bk: + the item's synthesized backing (label-derived, logged only). voices: + dev
    lessons' own talk (N spans of other dev lessons, fixed seed), not derived from the labels."""
    hits = {"root": [0.0, 0.0], "rq": [0.0, 0.0]}
    net.eval()
    vr = np.random.default_rng(123)
    for it in items:
        C = it["C"].astype(np.float32)
        if voices:
            others = [v for v in voices if v["key"] != it["key"]]
            V = np.concatenate([voice_crop(others, vr, cm.WIN) for _ in range(len(C) // cm.WIN + 1)])[:len(C)]
            C = add_voice(C, V, 3.0)
        if with_bk:
            if not it["bk"]:
                continue
            Bk = it["bk"][0].astype(np.float32)
            C = C + (C.mean() + 1e-6) / (Bk.mean() + 1e-6) * Bk
        post = cm.posteriors(net, C)
        rp = post["root"].argmax(1)
        qp = post["qual"].argmax(1)
        m = it["root"] >= 0
        hits["root"][0] += (rp[m] == it["root"][m]).sum()
        hits["root"][1] += m.sum()
        m2 = (it["root"] >= 0) & (it["root"] < 12) & (it["qual"] >= 0)
        hits["rq"][0] += ((rp[m2] == it["root"][m2]) & (qp[m2] == it["qual"][m2])).sum()
        hits["rq"][1] += m2.sum()
    net.train()
    return {k: round(float(v[0] / max(1, v[1])), 4) for k, v in hits.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c1")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--win", type=int, default=cm.WIN)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p-backing", type=float, default=0.6)
    ap.add_argument("--p-shift", type=float, default=0.8)
    ap.add_argument("--gs-share", type=float, default=0.4)
    ap.add_argument("--no-backing", action="store_true")
    ap.add_argument("--no-lessons", action="store_true", help="GuitarSet only (ablation)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--p-voice", type=float, default=0.0, help="lay lesson talk (N spans) over chord crops")
    ap.add_argument("--gain-db", type=float, default=0.0, help="random input gain, +-dB")
    ap.add_argument("--init", help="warm start from this checkpoint (weights only)")
    ap.add_argument("--select", default="clean", choices=["clean", "clean+voice", "clean+full"])
    ap.add_argument("--n-weight", type=float, default=0.3,
                    help="weight of lesson N spans (talk, no guitar) as no-chord targets; 0 = no N supervision")
    ap.add_argument("--prep", type=int, default=1, choices=[1, 2], help="input scaling (chord_model.prep); 2 = level invariant")
    ap.add_argument("--input", default="mix", choices=["mix", "treble"], help="treble: + bass-suppressed channel")
    ap.add_argument("--sep-weight", type=float, default=0.0, help="root-vs-bass separation loss weight")
    ap.add_argument("--full-share", type=float, default=0.0,
                    help="sampling share of full-band items (tab-over-recording + weak lesson->original labels)")
    ap.add_argument("--no-tab", action="store_true", help="drop tab-over-recording items (ablation)")
    ap.add_argument("--sources", default="tab,screen", help="full-band label sources: tab,screen,model,template")
    ap.add_argument("--dev-sources", default="tab,screen", help="label sources of the full-band dev items")
    ap.add_argument("--exclude-file", help="file of full-band item keys (tab_<id> / rec_<id>) not to train on")
    ap.add_argument("--full-frac", type=float, default=1.0, help="share of the full-band labelled minutes used")
    a = ap.parse_args(argv)
    if a.exclude_file:
        EXCLUDE.update(x.strip() for x in open(a.exclude_file) if x.strip())
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = ROOT / "models/chords" / a.run
    out.mkdir(parents=True, exist_ok=True)
    train = load_items("train", 2, not a.no_backing, a.n_weight)
    if a.no_lessons:
        train = [it for it in train if it["kind"] == "gs"]
    dev = load_items("dev", 1, True)
    srcs = tuple(a.sources.split(","))
    if a.no_tab:
        srcs = tuple(x for x in srcs if x != "tab")
    full = load_full_band("train", srcs) if a.full_share > 0 else []
    if a.full_frac < 1.0 and full:    # learning curve: a seeded subset of originals, ~full_frac of the labelled minutes
        order = np.random.default_rng(1000 + a.seed).permutation(len(full))
        tot_s, keep, acc = sum(it["labelled_s"] for it in full), [], 0.0
        for i in order:
            if acc >= a.full_frac * tot_s:
                break
            keep.append(full[i])
            acc += full[i]["labelled_s"]
        full = keep
    if a.no_tab:
        full = [it for it in full if it["kind"] != "tab"]
    dev_full = load_full_band("dev", a.dev_sources.split(","))
    for it in full:
        it["n_w"] = len(it["lab_idx"])
    for it in train:   # sampling weight: chord frames + 0.1 x N-only frames
        it["n_w"] = (len(it["lab_idx"]) if len(it["lab_idx"]) and it["root"][it["lab_idx"][0]] < 12 else 0) + 0.1 * len(it["n_idx"])
    nl = sum(it["n_w"] for it in train if it["kind"] == "lesson")
    ng = sum(it["n_w"] for it in train if it["kind"] == "gs")
    nf = sum(it["n_w"] for it in full)
    print(f"train items {len(train)} (lesson frames {nl}, gs frames {ng}); full-band items {len(full)} (frames {nf}); "
          f"dev items {len(dev)} + full-band dev {len(dev_full)}", flush=True)
    fs = a.full_share if full else 0.0
    share = {"lesson": 0.0 if a.no_lessons else (1 - a.gs_share) * (1 - fs), "gs": (1.0 if a.no_lessons else a.gs_share) * (1 - fs),
             "tab": fs, "orig": fs}
    tot = {"lesson": max(1, nl), "gs": max(1, ng), "tab": max(1, nf), "orig": max(1, nf)}
    train = train + full
    probs = np.array([share[it["kind"]] * it["n_w"] / tot[it["kind"]] for it in train])
    probs /= probs.sum()
    voices = voice_pool(train) if a.p_voice > 0 else None
    dev_voices = voice_pool(dev)
    net = cm.make_net(2 if a.input == "treble" else 1)
    net.prep_version, net.input_mode = a.prep, a.input
    if a.init and not (out / "last.pt").exists():
        st = torch.load(a.init, map_location="cpu", weights_only=False)["state"]
        w0 = st["c1.0.weight"]
        if w0.shape[1] != net.state_dict()["c1.0.weight"].shape[1]:   # 1 -> 2 input channels: copy, halve
            st["c1.0.weight"] = w0.repeat(1, 2, 1, 1) / 2
        net.load_state_dict(st)
        print("init from", a.init, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    step, best, log = 0, -1.0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, log = ck["step"], ck["best"], ck["log"]
        rng = np.random.default_rng(a.seed + step)
        print("resumed at", step, flush=True)
    meta = {"args": vars(a), "voice_items": [it["key"] for it in (voices or [])], "train_keys": [it["key"] for it in train], "dev_keys": [it["key"] for it in dev],
            "full_keys": [it["key"] for it in full], "full_sources": {it["key"]: it["source"] for it in full},
            "full_minutes": round(sum(it["labelled_s"] for it in full) / 60, 2), "dev_full_keys": [it["key"] for it in dev_full],
            "qualities": cv.QUALITIES, "features": {"sr": cd.SR, "hop": cd.HOP, "bins": cd.NBINS, "bpo": cd.BPO, "fmin": cd.FMIN}}
    net.train()
    t0 = time.time()
    run_loss = []
    while step < a.steps:
        x, r, q, b, w = sample_batch(train, probs, rng, a.batch, a.win, a.p_backing, a.p_shift,
                                     voices, a.p_voice, a.gain_db, a.prep, a.input)
        lr_, lq_, lb_ = net(x)
        loss = masked_ce(lr_.reshape(-1, 13), r.reshape(-1), w.reshape(-1)) + \
            masked_ce(lq_.reshape(-1, cm.NQ), q.reshape(-1), w.reshape(-1)) + \
            0.5 * masked_ce(lb_.reshape(-1, 13), b.reshape(-1), w.reshape(-1))
        if a.sep_weight:
            loss = loss + a.sep_weight * root_bass_sep(lr_.reshape(-1, 13), r.reshape(-1), b.reshape(-1), w.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        step += 1
        run_loss.append(float(loss.detach()))
        if step % 100 == 0:
            print(f"step {step} loss {np.mean(run_loss[-100:]):.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            e0 = evaluate(net, dev, False)
            e1 = evaluate(net, dev, True)
            e2 = evaluate(net, dev, False, dev_voices)
            e3 = evaluate(net, dev_full, False) if dev_full else None
            # backing on dev follows the labels, so it is never used for selection; dev talk overlay is not label-derived
            score = float(np.mean([e0["root"], e0["rq"]]))
            if a.select == "clean+voice":
                score = float(np.mean([e0["root"], e0["rq"], e2["root"], e2["rq"]]))
            if a.select == "clean+full" and e3:   # mean over the two groups: lesson/GuitarSet dev, full-band dev
                score = float(np.mean([np.mean([e0["root"], e0["rq"]]), np.mean([e3["root"], e3["rq"]])]))
            log.append({"step": step, "loss": float(np.mean(run_loss[-a.eval_every:])), "dev_clean": e0, "dev_backing": e1,
                        "dev_voice": e2, "dev_full": e3,
                        "score": round(score, 4), "s": round(time.time() - t0)})
            print("EVAL", log[-1], flush=True)
            if score > best:
                best = score
                torch.save({"state": net.state_dict(), "meta": {**meta, "step": step, "dev": log[-1]}}, out / "best.pt")
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "best": best, "log": log}, out / "last.pt")
            (out / "log.json").write_text(json.dumps({"meta": meta, "log": log, "best": best}, indent=1))
    print("done best", best, flush=True)


if __name__ == "__main__":
    main()
