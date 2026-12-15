"""End to end for the listening model: detected notes -> exported playing model -> scored tab.

The playing model is gta-model's export (`../gta-model/models/playing_model/`, `nn_d[pool]+cnn+hmm`: BiGRU seed
ensemble with string-CNN input + the CNN's own probabilities, decoded with the learned hand-position HMM; config.json
gives lambda and cnn_weight). Its decode is re-implemented here exactly as `PlayingModel.choose` in gta-model's
tab_predict.py (read only), using this worktree's identical fingering / fingering_nn code. Detected pitches are mapped
to the standard neck with the item's down-tuning (as the playing model does with `tuning`).
String-CNN probabilities are cached per file and note (t, pitch) under outputs/cache/listening/e2e_r2/cnn/, so a sweep
over detector thresholds computes each note once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
PM_DIR = GH / "gta-model/models/playing_model"
CNN_PATH = GH / "gta-features/models/string_cnn.pt"
CACHE = ROOT / "outputs/cache/listening/e2e_r2"


class Pool:
    def __init__(self, model_dir: Path = PM_DIR, device: str = "cpu", cnn_tag: str = "mix"):
        from tutortab import fingering as fg
        from tutortab import fingering_nn as fnn
        self.fg, self.fnn = fg, fnn
        self.dir = Path(model_dir)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.models = [fnn.load(self.dir / c, device)[0] for c in self.cfg["checkpoints"]]
        self.costs = fg.HandCosts.from_json(json.loads((self.dir / self.cfg["hmm"]).read_text()))
        self.costs.w_extra = 1.0
        self.device = device
        self._cnn = None
        self._cnn_mem = {}
        self.cnn_tag = cnn_tag      # which audio the string CNN listens to (mix, or a separated stem)

    @property
    def name(self):
        return self.cfg["name"]

    def cnn(self):
        if self._cnn is None:
            from tutortab.tab_predict import StringCNN
            self._cnn = StringCNN(CNN_PATH)
            self._cnn._load()
        return self._cnn

    def cnn_probs(self, it: dict, ns: list[dict], shift: int) -> list:
        """String-CNN probabilities for standard-neck notes `ns` (actual pitch = pitch + shift), cached per note."""
        vid = it["id"]
        f = CACHE / "cnn" / self.cnn_tag / f"{vid}.json"
        if vid not in self._cnn_mem:
            self._cnn_mem[vid] = json.loads(f.read_text()) if f.exists() else {}
        mem = self._cnn_mem[vid]
        key = lambda n: f"{n['t']:.4f}|{n['pitch']}"  # noqa: E731
        todo = [n for n in ns if key(n) not in mem]
        if todo:
            from tutortab import tab_eval as te
            cnn = self.cnn()
            audio_path = Path(it["audio_src"])
            a = cnn._tsm.load_audio(audio_path)
            opts = [te.positions_for(n["pitch"], "standard", 0, 22) for n in todo]
            act = [dict(n, pitch=n["pitch"] + shift) for n in todo]
            probs = cnn.string_probs(act, opts, audio_path, audio=a)
            for n, p in zip(todo, probs):
                mem[key(n)] = [round(float(x), 5) for x in p] if p is not None else None
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(mem))
        return [mem[key(n)] for n in ns]

    def decode(self, virt: list[dict]) -> list:
        extra = np.zeros((len(virt), 7))
        if self.models:
            lps = [self.fnn.log_probs(m, virt, self.cfg["use_cnn"], self.device) for m in self.models]
            with np.errstate(divide="ignore"):
                lp = np.log(np.mean([np.exp(x) for x in lps], axis=0)) if len(lps) > 1 else lps[0]
            extra += float(self.cfg["lambda"]) * np.where(np.isfinite(lp), -lp, 1e9)
        w = float(self.cfg.get("cnn_weight", 0.0))
        if w > 0:
            for i, v in enumerate(virt):
                if v.get("cnn") is not None:
                    extra[i, 1:] += w * -np.log(np.asarray(v["cnn"]) + 1e-3)
        return self.fg.decode(virt, self.costs, extra=extra)

    def tab(self, it: dict, notes: list[dict]) -> list[dict]:
        """Detected notes (audio pitch) of an item -> standard-neck notes with string/fret."""
        shift = it.get("tuning_shift", 0) if it["kind"] == "screen" else 0
        ns = sorted(({"t": round(float(n["t"]), 4), "pitch": int(n["pitch"]) - shift, "dur": n.get("dur")} for n in notes
                     if 0 <= int(n["pitch"]) - shift), key=lambda n: (n["t"], n["pitch"]))
        if not ns:
            return []
        for n, p in zip(ns, self.cnn_probs(it, ns, shift)):
            n["cnn"] = p
        picks = self.decode(ns)
        return [{"t": n["t"], "pitch": n["pitch"], "dur": n["dur"], "string": (p[0] if p else None),
                 "fret": (p[1] if p else None)} for n, p in zip(ns, picks)]


def e2e_file(pool: Pool, it: dict, notes: list[dict], ref_tab_fn, tol100: bool = False) -> dict:
    """Harness end-to-end scores of one file (auto offset; +-50 ms, and +-100 ms too when tol100)."""
    from tutortab import tab_eval as te
    pred = pool.tab(it, notes)
    pt = te.make_tab(pred, video_id=it["id"], source="listen", full_spans=None, sparse=False)
    ref = ref_tab_fn(it, standard_pitch=True)
    import train_listen as TL
    mode = 0.0 if TL.score_offset_fixed() else "auto"
    r = te.evaluate(ref, pt, offset=mode)
    out = {"file": it["id"], "mode": it.get("channel", "guitarset"), "e2e_recall": r["end_to_end"]["recall"],
           "e2e_precision": r["end_to_end"]["precision"], "position_exact_matched": r["position"]["exact"]}
    if tol100:
        r2 = te.evaluate(ref, pt, offset=mode, tol=0.1)
        out.update(e2e_recall_100=r2["end_to_end"]["recall"], e2e_precision_100=r2["end_to_end"]["precision"])
    return out
