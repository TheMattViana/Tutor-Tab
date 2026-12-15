"""Synthetic training clips for the note detector (and the string model): render, bank on disk, sample.

A clip is 5.0 s of 16 kHz audio (the detector's crop length) with exact labels {t, dur, pitch, string, fret, tech}
in clip time (notes that started up to 1.5 s before the clip are kept: their sustain reaches in). Rendering covers
a 1.5 s pre-roll so that strings, body and room are already ringing at the clip start.

Each clip records its ingredients, so ablations select subsets of one bank instead of re-rendering:
  src  : tab (train-side lesson tab) | proc (procedural) | gs (GuitarSet players 00-03 tab)
  tone : none (dry strings, DC high-pass only) | acoustic | nylon | electric_clean | electric_crunch | electric_highgain
  mix  : solo | voice | backing | real_backing
Bank layout (gitignored): outputs/cache/synth/bank_<name>/shard_<k>.npy (float16, [n, 80000]) +
shard_<k>.jsonl (one label/meta record per row). Choice recorded in the report: a pre-rendered bank (about 160 kB
per clip) rather than rendering inside the training loop, because the trainer samples in-process (workers=0) and a
render costs 50-100 ms per clip.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import synth_guitar as sg
from . import synth_score as ss
from . import synth_tone as st

SR = 16000
CLIP_S = 5.0
PRE_S = 1.5
CLIP_N = int(CLIP_S * SR)
ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "outputs/cache/synth"
TAB_CACHE = SYN / "tabs_train.json"

DEFAULT_MIX = {"src": {"tab": 0.55, "proc": 0.35, "gs": 0.10},
               "tone_none": 0.25,
               "mix": {"solo": 0.40, "voice": 0.20, "backing": 0.30, "real_backing": 0.10}}


def real_backing_ids() -> list[str]:
    """Train-side lessons whose htdemucs 'other' stem is already on disk (no new separation is run)."""
    import json as _j
    sides = {v: d["side"] for v, d in _j.loads(ss.SPLIT_V2.read_text())["videos"].items()}
    held = ss.held_out_ids()
    ids = set()
    for d in st.STEM_DIRS:
        if d.exists():
            for f in d.glob("*.wav"):
                v = f.stem
                if sides.get(v) == "train" and v not in held:
                    ids.add(v)
    return sorted(ids)


class Sources:
    def __init__(self, tab_cache: Path = TAB_CACHE, use_gs: bool = True):
        self.tabs = json.loads(tab_cache.read_text()) if tab_cache.exists() else []
        ss.assert_train_only({p["id"] for p in self.tabs})
        self.gs = ss.guitarset_phrases() if use_gs else []
        ss.assert_train_only({p["id"] for p in self.gs})
        self._tw = np.array([max(1.0, p["dur"]) for p in self.tabs]) if self.tabs else None
        self._gw = np.array([p["dur"] for p in self.gs]) if self.gs else None

    def phrase(self, src: str, rng: np.random.Generator) -> dict:
        if src == "tab" and self.tabs:
            return self.tabs[int(rng.choice(len(self.tabs), p=self._tw / self._tw.sum()))]
        if src == "gs" and self.gs:
            return self.gs[int(rng.choice(len(self.gs), p=self._gw / self._gw.sum()))]
        return ss.procedural_phrase(rng, length_s=float(rng.uniform(6.5, 9.0)))


def _durations(notes, rng, style: str):
    """Note lengths where the source gives none: ring (until the next onset on that string, capped), articulate
    (about the gap to the next onset), staccato."""
    notes = sorted(notes, key=lambda n: n["t"])
    on = np.array([n["t"] for n in notes])
    nxt_same = {}
    out = []
    for i in range(len(notes) - 1, -1, -1):
        n = dict(notes[i])
        s = n["string"]
        ns = nxt_same.get(s, n["t"] + 6.0)
        nxt_same[s] = n["t"]
        if n.get("dur") is None:
            j = np.searchsorted(on, n["t"] + 1e-4)
            gap = (on[j] - n["t"]) if j < len(on) else 1.0
            if style == "ring":
                d = min(ns - n["t"], rng.uniform(1.0, 4.0))
            elif style == "articulate":
                d = min(ns - n["t"], max(0.08, gap * rng.uniform(1.0, 2.5)))
            else:
                d = min(ns - n["t"], rng.uniform(0.08, 0.3))
            n["dur"] = float(max(0.05, d))
        out.append(n)
    return out[::-1]


def render_clip(rng: np.random.Generator, sources: Sources, beds: st.Beds | None, mix_cfg=None,
                force: dict | None = None) -> tuple[np.ndarray, list[dict], dict]:
    """One clip: (audio float32 [CLIP_N], labels, meta)."""
    cfg = mix_cfg or DEFAULT_MIX
    force = force or {}
    src = force.get("src") or str(rng.choice(list(cfg["src"]), p=list(cfg["src"].values())))
    ph = sources.phrase(src, rng)
    open_midi = {int(k): int(v) for k, v in ph["open_midi"].items()}
    notes = [dict(n) for n in ph["notes"]]
    # tempo variation (rendered labels stay exact)
    tempo = float(rng.uniform(0.85, 1.2)) if src != "gs" or rng.random() < 0.5 else 1.0
    for n in notes:
        n["t"] = n["t"] * tempo
        if n.get("dur") is not None:
            n["dur"] = n["dur"] * tempo
    dur = ph["dur"] * tempo
    # transpose by retuning the whole instrument (fingering kept): drop / raised tunings, low range coverage
    k = 0
    if rng.random() < 0.3:
        k = int(rng.choice([-7, -5, -4, -3, -2, -2, -1, -1, 1, 2]))
    open_midi = {s: p + k for s, p in open_midi.items()}
    for n in notes:
        n["pitch"] = n["pitch"] + k
    # window
    t0 = float(rng.uniform(-0.5, max(-0.5, dur - CLIP_S + 0.5)))
    lo, hi = t0 - PRE_S, t0 + CLIP_S
    win = [dict(n, t=n["t"] - lo) for n in notes if lo <= n["t"] < hi]
    style = str(rng.choice(["ring", "articulate", "staccato"], p=[0.45, 0.45, 0.10]))
    win = _durations(win, rng, style)
    kind = force.get("kind") or str(rng.choice(["acoustic", "nylon", "electric"], p=[0.4, 0.15, 0.45]))
    g = sg.random_guitar(rng, kind)
    g.open_midi = open_midi
    g.capo = int(ph.get("capo", 0))
    dry, labels = sg.render_guitar(win, PRE_S + CLIP_S, rng, g)
    tone_on = force.get("tone", rng.random() >= cfg["tone_none"])
    y, trec = st.tone_chain(dry, kind, rng, enabled=bool(tone_on))
    mode = force.get("mix") or str(rng.choice(list(cfg["mix"]), p=list(cfg["mix"].values())))
    y, mrec = st.mix_bed(y, labels, rng, beds, mode)
    s0 = int(PRE_S * SR)
    y = y[s0:s0 + CLIP_N]
    if len(y) < CLIP_N:
        y = np.pad(y, (0, CLIP_N - len(y)))
    pk = float(np.max(np.abs(y))) + 1e-9
    y = (y / pk * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
    lab = []
    for x in labels:
        t = x["t"] - PRE_S
        if t + x["dur"] > 0 and t < CLIP_S:
            lab.append(dict(x, t=round(t, 5)))
    meta = {"src": src, "id": ph["id"], "kind": kind, "tone": trec["tone"], "mix": mrec["mix"], "transpose": k,
            "tempo": round(tempo, 3), "style": style, "capo": g.capo, "tuning": [open_midi[s] for s in range(6, 0, -1)],
            "n_notes": sum(1 for x in lab if x["t"] >= 0), **({"proc": ph.get("kind")} if src == "proc" else {})}
    if not tone_on:
        meta["tone"] = "none"
    return y, lab, meta


# --------------------------------------------------------------------------- bank
def build_shard(bank: Path, k: int, n: int, seed: int, sources: Sources, beds: st.Beds, log=print) -> None:
    f_np, f_js = bank / f"shard_{k:03d}.npy", bank / f"shard_{k:03d}.jsonl"
    if f_np.exists() and f_js.exists():
        return
    rng = np.random.default_rng([seed, k])
    X = np.zeros((n, CLIP_N), np.float16)
    recs = []
    t0 = time.time()
    errors = 0
    for i in range(n):
        for _attempt in range(5):           # a rare renderer failure re-draws the clip (counted in the log)
            try:
                y, lab, meta = render_clip(rng, sources, beds)
                break
            except Exception as e:  # noqa: BLE001
                errors += 1
                log(f"shard {k} clip {i}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError(f"shard {k} clip {i}: 5 failed renders")
        X[i] = y.astype(np.float16)
        recs.append({"i": i, "notes": lab, **meta})
    tmp = bank / f"shard_{k:03d}.tmp.npy"
    np.save(tmp, X)
    (bank / f"shard_{k:03d}.jsonl.tmp").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    tmp.rename(f_np)
    (bank / f"shard_{k:03d}.jsonl.tmp").rename(f_js)
    log(f"shard {k} {n} clips {time.time() - t0:.0f}s, {errors} re-drawn")


META_KEYS = ("src", "kind", "tone", "mix", "proc", "id")


class Bank:
    """Clips of a bank, optionally restricted by an ingredient filter (ablations). Labels are held compactly
    (float32 [n, 5]: t, dur, pitch, string, fret) so a large bank fits in a training process."""

    def __init__(self, bank: Path, filt: dict | None = None):
        self.dir = Path(bank)
        self.filt = filt or {}
        self.index = []               # (shard, row)
        self.notes = []
        self.meta = []
        self._mm = {}
        for fj in sorted(self.dir.glob("shard_*.jsonl")):
            k = int(fj.stem.split("_")[1])
            if not (self.dir / f"shard_{k:03d}.npy").exists():
                continue
            for line in fj.read_text().splitlines():
                r = json.loads(line)
                if self._keep(r):
                    self.index.append((k, r["i"]))
                    self.notes.append(np.array([[n["t"], n["dur"], n["pitch"], n["string"], n["fret"]] for n in r["notes"]],
                                               np.float32).reshape(-1, 5))
                    self.meta.append({m: r.get(m) for m in META_KEYS})
        if not self.index:
            raise RuntimeError(f"empty synthetic bank {bank} with filter {filt}")

    def _keep(self, r):
        for key, allowed in self.filt.items():
            v = r.get(key)
            if key == "tone":
                v = "none" if v == "none" else "on"
            if v not in allowed:
                return False
        return True

    def __len__(self):
        return len(self.index)

    def get(self, j):
        k, i = self.index[j]
        if k not in self._mm:
            self._mm[k] = np.load(self.dir / f"shard_{k:03d}.npy", mmap_mode="r")
        a = self.notes[j]
        notes = [{"t": float(x[0]), "dur": float(x[1]), "pitch": int(x[2]), "string": int(x[3]), "fret": int(x[4])} for x in a]
        return np.asarray(self._mm[k][i], dtype=np.float32), notes, self.meta[j]

    def sample(self, rng):
        return self.get(int(rng.integers(len(self.index))))
