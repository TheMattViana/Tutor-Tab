"""Position step of the transcription chain: notes (onset, pitch) -> tab (onset, pitch, string, fret).

Every predictor has the same interface, so new models plug into `scripts/transcribe_baseline.py`
and `scripts/eval_tab.py` unchanged:

    predictor.name                       # short id used in file names and results
    predictor.predict(notes, audio_path, *, capo=0, tuning="standard") -> tab   (tab_eval format)

`notes` is a list of {t, pitch, dur?, ...}. Notes that no string can sound (outside the neck under
the given tuning/capo) are kept with string = fret = None, so they still count for note detection.

Built in: `lowest_fret` (what tab software does; ties go to the thicker string), `nearest_previous`
(minimise the fret distance to the previous fretted note), `string_cnn` (the current audio model,
`scripts/train_string_model.py`; needs torch + librosa + ffmpeg), `hmm_hand_set` / `hmm_learned` (joint
hand-position decoders, tutortab.fingering) and `playing_model` (the exported product model: learned decoder +
string CNN and/or BiGRU, chosen on a combined GuitarSet + lesson dev set; models/playing_model/config.json).
"""
from __future__ import annotations

from pathlib import Path

from .tab_eval import TUNINGS, OPEN_MIDI, make_tab, positions_for

GUITAR_MAX_FRET = 22   # same as scripts/train_string_model.py


class Predictor:
    name = "base"

    def choose(self, notes: list[dict], options: list[list[tuple[int, int]]], audio_path, capo, tuning) -> list:
        raise NotImplementedError

    def predict(self, notes: list[dict], audio_path=None, *, capo: int = 0, tuning: str = "standard",
                video_id: str = "", source_notes: str = "") -> dict:
        ns = sorted((dict(n) for n in notes), key=lambda n: (n["t"], n["pitch"]))
        opts = [positions_for(n["pitch"], tuning, capo, GUITAR_MAX_FRET) for n in ns]
        picks = self.choose(ns, opts, audio_path, capo, tuning)
        for n, p in zip(ns, picks):
            n["string"], n["fret"] = (p if p else (None, None))
        return make_tab(ns, video_id=video_id, source=f"{source_notes}+{self.name}", full_spans=None, sparse=False,
                        meta={"capo": capo, "tuning": tuning, "position_model": self.name, "notes_from": source_notes})


class LowestFret(Predictor):
    name = "lowest_fret"

    def choose(self, notes, options, audio_path, capo, tuning):
        return [min(o, key=lambda sf: (sf[1], -sf[0])) if o else None for o in options]


class NearestPrevious(Predictor):
    """Pick the position closest (in frets) to the hand position of the previous fretted note.

    The first note, and any note after a pause > `reset_s`, takes the lowest fret. An open string
    costs `open_cost` frets of distance (it can be played from any hand position, but a fretted note
    under the hand is preferred). Ties: lower fret, then thicker string.
    """
    name = "nearest_previous"

    def __init__(self, open_cost: float = 2.0, reset_s: float = 2.0):
        self.open_cost, self.reset_s = open_cost, reset_s

    def choose(self, notes, options, audio_path, capo, tuning):
        out, hand, t_last = [], None, None
        for n, o in zip(notes, options):
            if not o:
                out.append(None)
                continue
            if hand is None or (t_last is not None and n["t"] - t_last > self.reset_s):
                pick = min(o, key=lambda sf: (sf[1], -sf[0]))
            else:
                pick = min(o, key=lambda sf: (self.open_cost if sf[1] == 0 else abs(sf[1] - hand), sf[1], -sf[0]))
            out.append(pick)
            if pick[1] > 0:
                hand = pick[1]
            elif hand is None:
                hand = 0
            t_last = n["t"]
        return out


class StringCNN(Predictor):
    """The current audio string model: 0.5 s CQT clip from 50 ms before the onset + pitch -> string."""
    name = "string_cnn"

    def __init__(self, model_path, device: str = "cpu", batch: int = 256):
        self.model_path, self.device, self.batch = Path(model_path), device, batch
        self._model = None

    def _load(self):
        import sys
        import torch
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        if str(scripts) not in sys.path:
            sys.path.insert(0, str(scripts))
        import train_string_model as tsm
        ck = torch.load(self.model_path, map_location="cpu")
        m = tsm.make_model(ck["n_bins"])
        m.load_state_dict(ck["state_dict"])
        self._model, self._tsm, self._torch = m.to(self.device).eval(), tsm, torch

    def string_probs(self, notes, options, audio_path, audio=None) -> list:
        """Per-note probability over strings 1..6 (list of 6 floats, 0 for strings that cannot sound the pitch),
        or None for notes with no candidate. Notes with a single candidate get probability 1 there."""
        import numpy as np
        if self._model is None:
            self._load()
        tsm, torch = self._tsm, self._torch
        if audio is None:
            audio = tsm.load_audio(Path(audio_path))
        n_clip = int(tsm.CLIP_S * tsm.SR)
        idx, X, M, K = [], [], [], []
        out = [None] * len(notes)
        for i, (n, o) in enumerate(zip(notes, options)):
            if not o:
                continue
            if len(o) == 1:
                out[i] = [1.0 if s == o[0][0] else 0.0 for s in range(1, 7)]
                continue
            s0 = int((n["t"] - tsm.PRE_S) * tsm.SR)
            clip = audio[max(0, s0): max(0, s0) + n_clip]
            if len(clip) < n_clip:   # pad at the file edges instead of dropping the note
                clip = np.pad(clip, (0, n_clip - len(clip)))
            valid = {s for s, _ in o}
            idx.append(i); X.append(tsm.features(clip.astype(np.float32))); M.append(n["pitch"])
            K.append([s in valid for s in range(1, 7)])
        if idx:
            X, M, K = np.stack(X), np.array(M), np.array(K)
            probs = []
            with torch.no_grad():
                for b in range(0, len(idx), self.batch):
                    lg = self._model(torch.tensor(X[b:b + self.batch], device=self.device),
                                     torch.tensor(M[b:b + self.batch], dtype=torch.long, device=self.device),
                                     torch.tensor(K[b:b + self.batch], dtype=torch.bool, device=self.device))
                    probs.append(torch.softmax(lg, 1).cpu().numpy())
            probs = np.concatenate(probs)
            for i, pr in zip(idx, probs):
                out[i] = [float(x) for x in pr]
        return out

    def choose(self, notes, options, audio_path, capo, tuning):
        probs = self.string_probs(notes, options, audio_path)
        open_ = TUNINGS.get(tuning, OPEN_MIDI)
        out = [None] * len(notes)
        for i, (o, pr) in enumerate(zip(options, probs)):
            if pr is None:
                continue
            if len(o) == 1:
                out[i] = o[0]
                continue
            s = max(range(6), key=lambda k: pr[k]) + 1
            out[i] = (s, notes[i]["pitch"] - open_[s])
            notes[i]["p_string"] = round(float(pr[s - 1]), 4)
        return out


class HandHMM(Predictor):
    """Joint decoder over the whole passage (tutortab.fingering): hand-position HMM with hand-set costs
    (`hmm_hand_set`) or costs learned on GuitarSet (`hmm_learned`, models/playing_model/hmm_learned.json).
    No audio. Simultaneous notes always land on distinct strings when possible."""

    def __init__(self, costs_path=None, name: str = "hmm_hand_set"):
        from . import fingering as fg
        self.name = name
        self.costs = (fg.HandCosts.from_json(__import__("json").loads(Path(costs_path).read_text()))
                      if costs_path else fg.HandCosts.hand_set())

    def choose(self, notes, options, audio_path, capo, tuning):
        from . import fingering as fg
        return fg.decode(notes, self.costs, tuning=tuning, capo=capo)


class PlayingModel(Predictor):
    """The playing model (scripts/train_playing_model.py): a BiGRU over the passage's notes (+ the string CNN's
    per-string probabilities when the exported variant uses audio), ensembled over seeds, decoded jointly with
    the learned hand-position HMM. Model directory: models/playing_model/ (config.json, hmm.json, *.pt).
    With a capo / down-tuning the passage is mapped to a standard-tuned neck with the capo as the nut."""
    name = "playing_model"

    def __init__(self, model_dir=None, cnn_path=None, device: str = "cpu"):
        import json
        root = Path(__file__).resolve().parents[2]
        self.dir = Path(model_dir) if model_dir else root / "models/playing_model"
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.device = device
        own = self.cfg.get("cnn_model")
        if cnn_path is None and own and (self.dir / own).exists():   # a CNN shipped with the model (round 2)
            cnn_path = self.dir / own
        if cnn_path is None:
            cands = [root.parent / "gta-features/models/string_cnn.pt", root / "models/string_cnn.pt"]
            cnn_path = next((c for c in cands if c.exists()), cands[-1])
        self.cnn_path = cnn_path
        self._models = None
        self._cnn = None

    def choose(self, notes, options, audio_path, capo, tuning):
        """Extra cost per note and string: lambda * -log p_nn (seed ensemble, if checkpoints) + cnn_weight * -log p_cnn
        (if cnn_weight > 0), added to the hand-position HMM."""
        import json
        import numpy as np
        from . import fingering as fg
        from . import fingering_nn as fnn
        if self._models is None:
            self._models = [fnn.load(self.dir / c, self.device)[0] for c in self.cfg["checkpoints"]]
            self.costs = fg.HandCosts.from_json(json.loads((self.dir / self.cfg["hmm"]).read_text()))
            self.costs.w_extra = 1.0
        sh = fg.tuning_shift(tuning) + capo
        virt = [{"t": n["t"], "pitch": n["pitch"] - sh, "dur": n.get("dur")} for n in notes]
        cnn_w = float(self.cfg.get("cnn_weight", 0.0))
        if self.cfg["use_cnn"]:
            if audio_path is None:
                raise ValueError("playing_model (audio variant) needs the audio file")
            if self._cnn is None:
                self._cnn = StringCNN(self.cnn_path, self.device)
            probs = self._cnn.string_probs(notes, options, audio_path)
            for v, p in zip(virt, probs):
                v["cnn"] = p
        extra = np.zeros((len(virt), 7))
        if self._models:
            lps = [fnn.log_probs(m, virt, self.cfg["use_cnn"], self.device) for m in self._models]
            with np.errstate(divide="ignore"):
                lp = np.log(np.mean([np.exp(x) for x in lps], axis=0)) if len(lps) > 1 else lps[0]
            extra += float(self.cfg["lambda"]) * np.where(np.isfinite(lp), -lp, 1e9)
        if cnn_w > 0:
            for i, v in enumerate(virt):
                if v.get("cnn") is not None:
                    extra[i, 1:] += cnn_w * -np.log(np.asarray(v["cnn"]) + 1e-3)
        picks = fg.decode(virt, self.costs, extra=extra)
        out = []
        for n, p, o in zip(notes, picks, options):
            q = (p[0], p[1] + capo) if p else None
            out.append(q if q in o else (min(o, key=lambda sf: (sf[1], -sf[0])) if o else None))
        return out


def get_predictor(name: str, model_path=None, device: str = "cpu") -> Predictor:
    if name == "lowest_fret":
        return LowestFret()
    if name == "nearest_previous":
        return NearestPrevious()
    if name == "string_cnn":
        return StringCNN(model_path, device)
    if name == "hmm_hand_set":
        return HandHMM()
    if name == "hmm_learned":
        return HandHMM(Path(__file__).resolve().parents[2] / "models/playing_model/hmm_learned.json", "hmm_learned")
    if name == "playing_model":
        return PlayingModel(cnn_path=model_path, device=device)
    raise KeyError(name)
