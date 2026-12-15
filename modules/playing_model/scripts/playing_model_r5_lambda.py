"""Playing model r5: dev-only sweep of the BiGRU prior weight (lambda), probe weight (cnn_weight) and w_trans.

Question: does the lesson-trained BiGRU prior at lambda=2.0 pull unusual fingerings toward common lesson habits?
Everything is DEV ONLY: the 53 r4/r5 dev lessons (grades A+B) and GuitarSet player 04. No test split is read.

Reuses existing caches only (no Kong inference):
  - outputs/cache/pm_r5/probs/kong_probe/<id>.json   (probe-all probabilities on dev lessons + GS04, as r5 used)
  - models/playing_nn/r5_ab/d5-s{0,1,2}/best.pt      (byte-identical to models/playing_model_r5/d5-r5-s*.pt)
  - models/playing_model_r5/hmm.json                 (shipped HMM, w_trans 1.0)

Steps:
  prep    build per-file arrays (BiGRU -log p, probe -log p, truth, meta) -> outputs/cache/pm_r5_lambda/prep.pkl
  repro   fast decoder == fg.decode at the shipped setting (exact), and r5's dev numbers
  sweep   grid lambda x cnn_weight x w_trans (+ an entropy-adaptive lambda variant), breakdowns, paired bootstraps
          -> results/playing-model-r5-lambda.json (+ .md)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CACHE = ROOT / "outputs/cache/pm_r5_lambda"
PREP = CACHE / "prep.pkl"
OUT = ROOT / "results/playing-model-r5-lambda.json"
OUT_MD = ROOT / "results/playing-model-r5-lambda.md"
PM = ROOT / "models/playing_model_r5"
SHIPPED = dict(lam=2.0, w=1.0, wt=1.0)
LAMS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
WS = (0.5, 1.0, 1.5, 2.0)
WTS = (0.5, 1.0, 2.0)
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- prep
def cmd_prep(a):
    import torch
    torch.set_num_threads(a.threads)
    import playing_model_r5 as R5          # sets NOTE_KEYS / VARIANTS["d5"] exactly as r5 did
    P4, T, P3 = R5.P4, R5.T, R5.P4.P3
    P2 = P3.P2
    from tutortab import tab_eval as te

    dv_gs = R5.attach_probe_probs(P4.gs(T.SPLIT["dev"], ()))
    dv_les = R5.attach_probe_probs(P4.lessons4("dev", "AB", ()))
    assert T.SPLIT["dev"] == ["04"] and all(d["file"].startswith("04_") for d in dv_gs)
    log(f"dev: {len(dv_les)} lessons, {len(dv_gs)} GuitarSet-04 takes")

    # most common training position per pitch (train lessons AB + GuitarSet 00-03), for the "unusual" breakdown
    cnt = defaultdict(Counter)
    for d in P4.lessons4("train", "AB", ()) + P4.gs(T.SPLIT["train"], ()):
        for n in d["true"]:
            cnt[n["pitch"]][(n["string"], n["fret"])] += 1
    train_mode = {p: c.most_common(1)[0][0] for p, c in cnt.items()}

    files = []
    for group, fs in (("lessons", dv_les), ("guitarset", dv_gs)):
        for d in fs:
            ns = P3._ns(d)
            lp = P2.lp_cached("r5_ab", "d5", [0, 1, 2], d, ns)
            lpc = np.where(np.isfinite(lp), -lp, 1e9)
            cn = T.neg_cnn(ns, "kong_probe")
            probe = np.full((len(ns), 7), np.nan)
            for i, n in enumerate(ns):
                if n.get("kong_probe") is not None:
                    probe[i, 1:] = n["kong_probe"]
            truth = []
            for n in d["true"]:
                opts = sorted(te.positions_for(n["pitch"], "standard", 0, 22), key=lambda x: (x[1], -x[0]))
                truth.append(dict(string=n["string"], fret=n["fret"], pitch=n["pitch"], t=n["t"],
                                  n_opts=len(opts), lowest=tuple(opts[0]) if opts else None,
                                  train_mode=train_mode.get(n["pitch"])))
            files.append(dict(file=d["file"], group=group, style=d.get("style") or "unknown",
                              ns=[{k: m.get(k) for k in ("t", "pitch", "dur")} for m in ns],
                              lpc=lpc, cn=cn, probe=probe, truth=truth))
    CACHE.mkdir(parents=True, exist_ok=True)
    PREP.write_bytes(pickle.dumps(files))
    log(f"prep -> {PREP} ({len(files)} files)")


# --------------------------------------------------------------------------- fast decoder
def load_hmm():
    from tutortab import fingering as fg
    c = fg.HandCosts.from_json(json.loads((PM / "hmm.json").read_text()))
    c.w_extra = 1.0
    return c


class FastFile:
    """fg.decode with everything that does not depend on (lam, w, w_trans) precomputed."""

    def __init__(self, f, costs):
        from tutortab import fingering as fg
        self.f = f
        ns = f["ns"]
        cands, events = fg._prepare(ns, "standard", 0)
        nc = costs.note_table()
        self.trans = costs.trans
        self.prior = costs.prior
        self.cands, self.events = cands, events
        self.evs = []
        for ev in events:
            assigns, _ = fg.event_assignments([cands[i] for i in ev])
            A = np.array(assigns)
            S = np.array([[cands[i][a][0] for i, a in zip(ev, row)] for row in assigns])
            F = np.clip(np.array([[cands[i][a][1] for i, a in zip(ev, row)] for row in assigns]), 0, fg.MAX_FRET)
            base = nc[:, F, S].sum(axis=2)
            self.evs.append((np.array(ev), A, S, base))
        self.gb = [fg.gap_bucket(ns[events[e][0]]["t"] - ns[events[e - 1][-1]]["t"]) for e in range(1, len(events))]
        self.dh_idx = fg.H[None, :] - fg.H[:, None] + fg.DH_MAX
        self.nH = len(fg.H)

    def decode(self, extra: np.ndarray, w_trans: float) -> list:
        out = [None] * len(self.f["ns"])
        if not self.events:
            return out
        E, nH = len(self.events), self.nH
        ecost = np.zeros((E, nH))
        ams = []
        for e, (ev, A, S, base) in enumerate(self.evs):
            ex = extra[ev[None, :], S].sum(axis=1)
            c = base + 1.0 * ex[None, :]
            am = c.argmin(axis=1)
            ecost[e] = c[np.arange(nH), am]
            ams.append(am)
        delta = self.prior + ecost[0]
        back = np.zeros((E, nH), dtype=np.int64)
        for e in range(1, E):
            Tm = w_trans * self.trans[self.gb[e - 1]][self.dh_idx]
            tot = delta[:, None] + Tm
            back[e] = tot.argmin(axis=0)
            delta = tot[back[e], np.arange(nH)] + ecost[e]
        hs = [int(delta.argmin())]
        for e in range(E - 1, 0, -1):
            hs.append(int(back[e][hs[-1]]))
        hs = hs[::-1]
        for e, (ev, A, S, base) in enumerate(self.evs):
            row = A[ams[e][hs[e]]]
            for i, a in zip(ev, row):
                out[int(i)] = self.cands[int(i)][int(a)]
        return out


def extra_of(f, lam, w, lam_vec=None):
    lv = lam if lam_vec is None else lam_vec[:, None]
    ex = np.zeros_like(f["lpc"])
    ex += lv * f["lpc"]
    ex += w * f["cn"]
    return ex


def probe_entropy(f):
    """Probe entropy over the playable strings of each note, normalised to [0, 1] (1 = uniform, unknown = 1)."""
    from tutortab import fingering as fg
    out = np.ones(len(f["ns"]))
    for i, n in enumerate(f["ns"]):
        p = f["probe"][i, 1:]
        if np.isnan(p).any():
            continue
        strs = sorted({s for s, _ in fg.candidates(n["pitch"], "standard", 0, fg.MAX_FRET)})
        if len(strs) < 2:
            out[i] = 0.0
            continue
        q = np.array([p[s - 1] for s in strs]) + 1e-9
        q = q / q.sum()
        out[i] = float(-(q * np.log(q)).sum() / np.log(len(strs)))
    return out


# --------------------------------------------------------------------------- scoring
def hits(f, pred):
    return np.array([p is not None and (t["string"], t["fret"]) == tuple(p) for t, p in zip(f["truth"], pred)])


def summarize(files, H):
    """H: list of per-file hit arrays aligned with files."""
    les = [(f, h) for f, h in zip(files, H) if f["group"] == "lessons"]
    gs = [(f, h) for f, h in zip(files, H) if f["group"] == "guitarset"]
    res = {"macro": float(np.mean([h.mean() for _, h in les])),
           "pooled": float(np.concatenate([h for _, h in les]).mean()),
           "guitarset_04": float(np.concatenate([h for _, h in gs]).mean())}

    def acc(sel_pairs, pred_fn):
        k = n = 0
        for f, h in sel_pairs:
            m = np.array([pred_fn(t) for t in f["truth"]], dtype=bool)
            k += int(h[m].sum()); n += int(m.sum())
        return {"acc": round(k / n, 4) if n else None, "n": n}

    br = {}
    for name, pairs in (("lessons", les), ("gs04", gs)):
        b = {}
        b["multi_option"] = acc(pairs, lambda t: t["n_opts"] >= 2)
        b["not_lowest_fret"] = acc(pairs, lambda t: t["n_opts"] >= 2 and (t["string"], t["fret"]) != t["lowest"])
        b["is_lowest_fret"] = acc(pairs, lambda t: t["n_opts"] >= 2 and (t["string"], t["fret"]) == t["lowest"])
        b["not_train_mode"] = acc(pairs, lambda t: t["n_opts"] >= 2 and t["train_mode"] is not None
                                  and (t["string"], t["fret"]) != tuple(t["train_mode"]))
        b["fret_ge7"] = acc(pairs, lambda t: t["fret"] >= 7)
        b["fret_ge10"] = acc(pairs, lambda t: t["fret"] >= 10)
        for s in range(1, 7):
            b[f"string_{s}"] = acc(pairs, lambda t, s=s: t["string"] == s)
        br[name] = b
    br["gs04"]["solo"] = acc([(f, h) for f, h in gs if f["file"].endswith("_solo")], lambda t: True)
    br["gs04"]["comp"] = acc([(f, h) for f, h in gs if f["file"].endswith("_comp")], lambda t: True)
    res["breakdown"] = br
    by = defaultdict(list)
    for f, h in les:
        by[f["style"]].append(h.mean())
    res["by_style"] = {s: round(float(np.mean(v)), 4) for s, v in sorted(by.items())}
    for k in ("macro", "pooled", "guitarset_04"):
        res[k] = round(res[k], 4)
    return res


def paired_boot(files, Ha, Hb, B=10000, seed=0):
    """Candidate a minus shipped b. Lessons: macro over resampled lessons; GS04: pooled over resampled takes."""
    rng = np.random.default_rng(seed)
    out = {}
    li = [i for i, f in enumerate(files) if f["group"] == "lessons"]
    gi = [i for i, f in enumerate(files) if f["group"] == "guitarset"]
    da = np.array([Ha[i].mean() - Hb[i].mean() for i in li])
    idx = rng.integers(0, len(li), (B, len(li)))
    bs = da[idx].mean(axis=1)
    out["lessons_macro"] = {"diff": round(float(da.mean()), 4), "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                            "p_le0": round(float((bs <= 0).mean()), 4)}
    ka = np.array([Ha[i].sum() for i in gi], float); kb = np.array([Hb[i].sum() for i in gi], float)
    nn = np.array([len(Ha[i]) for i in gi], float)
    idx = rng.integers(0, len(gi), (B, len(gi)))
    bs = (ka[idx].sum(1) - kb[idx].sum(1)) / nn[idx].sum(1)
    out["gs04_pooled"] = {"diff": round(float((ka.sum() - kb.sum()) / nn.sum()), 4),
                          "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                          "p_le0": round(float((bs <= 0).mean()), 4)}
    return out


# --------------------------------------------------------------------------- commands
def load_fast():
    files = pickle.loads(PREP.read_bytes())
    costs = load_hmm()
    t0 = time.time()
    ff = [FastFile(f, costs) for f in files]
    log(f"fast decoders built ({time.time() - t0:.0f}s, {sum(len(x.events) for x in ff)} events)")
    return files, ff, costs


def cmd_repro(a):
    from tutortab import fingering as fg
    files, ff, costs = load_fast()
    H, mism = [], 0
    for f, x in zip(files, ff):
        ex = extra_of(f, SHIPPED["lam"], SHIPPED["w"])
        p_fast = x.decode(ex, SHIPPED["wt"])
        c = fg.HandCosts.from_json(costs.to_json()); c.w_extra = 1.0; c.w_trans = SHIPPED["wt"]
        p_ref = fg.decode(f["ns"], c, extra=ex)
        mism += sum(tuple(p) != tuple(q) if p and q else p != q for p, q in zip(p_fast, p_ref))
        H.append(hits(f, p_ref))
    s = summarize(files, H)
    log(f"fast-vs-fg.decode mismatches: {mism}")
    log("shipped repro:", {k: s[k] for k in ("macro", "pooled", "guitarset_04")}, "(r5 reported .9451/.9438/.8984)")
    (CACHE / "repro.json").write_text(json.dumps({"mismatches": mism, **s}, indent=1))


def run_setting(files, ff, lam, w, wt, lam_vecs=None):
    H = []
    for i, (f, x) in enumerate(zip(files, ff)):
        lv = None if lam_vecs is None else lam_vecs[i]
        H.append(hits(f, x.decode(extra_of(f, lam, w, lv), wt)))
    return H


def cmd_sweep(a):
    files, ff, costs = load_fast()
    grid, Hs = {}, {}
    t0 = time.time()
    for wt in WTS:
        for lam in LAMS:
            for w in WS:
                k = f"lam={lam:g}|w={w:g}|wt={wt:g}"
                Hs[k] = run_setting(files, ff, lam, w, wt)
                grid[k] = summarize(files, Hs[k])
                g = grid[k]
                log(f"{k:24s} macro={g['macro']:.4f} pooled={g['pooled']:.4f} gs04={g['guitarset_04']:.4f} "
                    f"({time.time() - t0:.0f}s)")
    ship = f"lam=2|w=1|wt=1"
    base = grid[ship]
    assert abs(base["macro"] - 0.9451) <= 0.002 and abs(base["guitarset_04"] - 0.8984) <= 0.002, base

    # also probe-only (no BiGRU) at w=1 is lam=0 rows above. Entropy-adaptive lambda: lam_i = lam_hi * Hnorm_i^g
    # (confident probe -> small BiGRU weight), clipped below at lam_lo.
    ent = [probe_entropy(f) for f in files]
    adaptive = {}
    for lam_hi in (2.0, 3.0, 4.0):
        for lam_lo in (0.0, 0.5, 1.0):
            for g in (0.5, 1.0, 2.0):
                lv = [np.maximum(lam_lo, lam_hi * e ** g) for e in ent]
                k = f"adapt|hi={lam_hi:g}|lo={lam_lo:g}|g={g:g}|w=1|wt=1"
                Hs[k] = run_setting(files, ff, None, 1.0, 1.0, lam_vecs=lv)
                adaptive[k] = summarize(files, Hs[k])
                r = adaptive[k]
                log(f"{k:36s} macro={r['macro']:.4f} pooled={r['pooled']:.4f} gs04={r['guitarset_04']:.4f}")

    # decision rule (fixed in advance): improves GS04 AND macro drop <= .003 AND lesson CI includes 0 or positive
    def eligible(k, r):
        return r["guitarset_04"] > base["guitarset_04"] and r["macro"] >= base["macro"] - 0.003
    allrows = {**grid, **adaptive}
    elig = {k: r for k, r in allrows.items() if k != ship and eligible(k, r)}
    boots = {}
    # bootstrap: every eligible setting + top-5 by GS04 + top-5 by macro + the no-BiGRU rows at shipped w/wt
    cand = set(elig)
    cand |= set(sorted(grid, key=lambda k: -grid[k]["guitarset_04"])[:5])
    cand |= set(sorted(grid, key=lambda k: -grid[k]["macro"])[:5])
    cand |= {"lam=0|w=1|wt=1", "lam=1|w=1|wt=1", "lam=1.5|w=1|wt=1"}
    cand.discard(ship)
    for k in sorted(cand):
        boots[k] = paired_boot(files, Hs[k], Hs[ship])
    passing = {k: r for k, r in elig.items() if boots[k]["lessons_macro"]["ci95"][1] >= 0}
    if passing:
        best = max(passing, key=lambda k: (passing[k]["guitarset_04"], passing[k]["macro"]))
    else:
        best = None
    best_fixed = max((k for k in passing if k in grid), key=lambda k: (grid[k]["guitarset_04"], grid[k]["macro"]),
                     default=None)

    # per-note predictions for shipped vs best (for the e2e / Curveball steps)
    out = {"protocol": "DEV ONLY: 53 r5 dev lessons (grades A+B, per-note string accuracy on ground-truth notes) + "
                       "GuitarSet player 04 (60 takes). Caches: pm_r5 probe-all probs, r5_ab/d5 BiGRU seeds 0-2, "
                       "playing_model_r5/hmm.json. No test split, no Kong inference.",
           "shipped": ship, "shipped_row": base,
           "decision_rule": "change only if GS04 improves AND lesson macro drop <= .003 AND paired 95% CI (lesson "
                            "macro diff vs shipped, 10k resamples over lessons) upper bound >= 0",
           "eligible": sorted(elig), "passing_rule": sorted(passing), "best_passing": best,
           "best_passing_fixed": best_fixed,
           "grid": grid, "adaptive": adaptive, "bootstrap_vs_shipped": boots}
    OUT.write_text(json.dumps(out, indent=1))
    log("->", OUT, "best passing:", best, "best fixed:", best_fixed)
    write_md(out)


def write_md(out):
    g, ship = out["grid"], out["shipped"]
    L = ["# playing_model_r5: lambda / cnn_weight / w_trans sweep (dev only)", "",
         out["protocol"], "", f"Shipped: `{ship}`. Decision rule: {out['decision_rule']}.", "",
         "Columns: lesson macro / pooled; GS04 pooled; lesson + GS04 accuracy on multi-option notes whose true "
         "position is NOT the lowest-fret option; fret>=7; fret>=10 (lessons / GS04); GS04 solo / comp.", "",
         "| setting | L macro | L pooled | GS04 | L !low | GS !low | L f>=7 | GS f>=7 | L f>=10 | GS f>=10 | GS solo | GS comp |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(k, r):
        b = r["breakdown"]
        return (f"| `{k}` | {r['macro']:.4f} | {r['pooled']:.4f} | {r['guitarset_04']:.4f} | "
                f"{b['lessons']['not_lowest_fret']['acc']:.4f} | {b['gs04']['not_lowest_fret']['acc']:.4f} | "
                f"{b['lessons']['fret_ge7']['acc']:.4f} | {b['gs04']['fret_ge7']['acc']:.4f} | "
                f"{b['lessons']['fret_ge10']['acc']:.4f} | {b['gs04']['fret_ge10']['acc']:.4f} | "
                f"{b['gs04']['solo']['acc']:.4f} | {b['gs04']['comp']['acc']:.4f} |")
    for k in g:
        L.append(row(k, g[k]))
    L += ["", "## Entropy-adaptive lambda (lam_i = max(lo, hi * Hnorm_i^g), w=1, wt=1)", "",
          "| setting | L macro | L pooled | GS04 | L !low | GS !low | L f>=7 | GS f>=7 | L f>=10 | GS f>=10 | GS solo | GS comp |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in out["adaptive"].items():
        L.append(row(k, r))
    L += ["", "## Paired bootstrap vs shipped (10k resamples; lessons: macro over lessons; GS04: pooled over takes)", "",
          "| setting | L macro diff [95% CI] | GS04 diff [95% CI] |", "|---|---|---|"]
    for k, b in out["bootstrap_vs_shipped"].items():
        lb, gb = b["lessons_macro"], b["gs04_pooled"]
        L.append(f"| `{k}` | {lb['diff']:+.4f} [{lb['ci95'][0]:+.4f}, {lb['ci95'][1]:+.4f}] | "
                 f"{gb['diff']:+.4f} [{gb['ci95'][0]:+.4f}, {gb['ci95'][1]:+.4f}] |")
    L += ["", f"Eligible (GS04 up, macro drop <= .003): {out['eligible']}",
          f"Passing the full rule: {out['passing_rule']}", f"Best passing: `{out['best_passing']}`; "
          f"best passing fixed: `{out['best_passing_fixed']}`", ""]
    OUT_MD.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "repro", "sweep"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    {"prep": cmd_prep, "repro": cmd_repro, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
