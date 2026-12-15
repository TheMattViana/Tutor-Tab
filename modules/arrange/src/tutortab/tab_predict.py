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


class KongStringProbe:
    """Frozen Kong-embedding string classifier (playing_model_r5, 89.8% GuitarSet-04).

    Extracts 1024-d embeddings from `frame_model` + `reg_onset_model` (pre-fc) of `mix_v1_kong_s1`
    on 16 kHz mono audio and scores strings 1..6 with `kong_string_probe.pt`.
    """
    def __init__(self, probe_path: Path, kong_ckpt: Path, cloud_ft_dir: Path, device: str | None = None):
        self.probe_path = Path(probe_path)
        self.kong_ckpt = Path(kong_ckpt)
        self.cloud_ft_dir = Path(cloud_ft_dir)
        self.device = device
        self._probe = None
        self._kong = None
        self._KM = None

    def _load(self):
        import hashlib
        import importlib
        import importlib.util
        import sys
        import torch
        import torch.nn as nn

        dev = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self._dev = dev

        pkg = "tutortab_cloud_ft_" + hashlib.sha1(str(self.cloud_ft_dir).encode()).hexdigest()[:10]
        if pkg not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                pkg, self.cloud_ft_dir / "__init__.py", submodule_search_locations=[str(self.cloud_ft_dir)]
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg] = mod
            spec.loader.exec_module(mod)
        KM = importlib.import_module(pkg + ".kong")
        self._KM = KM

        ck_k = torch.load(self.kong_ckpt, map_location="cpu", weights_only=False)
        km = KM.KongNoteModel()
        km.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck_k["model"].items()})
        self._kong = km.to(dev).eval()

        ck_p = torch.load(self.probe_path, map_location="cpu", weights_only=False)
        d_in = int(ck_p.get("d_in", 1024))

        class _Probe(nn.Module):
            def __init__(self):
                super().__init__()
                self.pe = nn.Embedding(96, 32)
                self.net = nn.Sequential(
                    nn.LayerNorm(d_in + 32),
                    nn.Linear(d_in + 32, 256),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, 6),
                )

            def forward(self, x, midi, mask):
                h = torch.cat([x, self.pe(midi.clamp(0, 95))], dim=-1)
                return self.net(h).masked_fill(~mask, -1e9)

        pr = _Probe()
        pr.load_state_dict(ck_p["state_dict"])
        self._probe = pr.eval()

    def string_probs(self, notes, options, audio_path) -> list:
        import subprocess
        import numpy as np
        import torch

        if not notes:
            return []
        if self._probe is None:
            self._load()
        KM = self._KM
        r = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, check=True,
        )
        x = np.frombuffer(r.stdout, dtype=np.float32).copy()
        T_ = len(x) // KM.HOP + 1
        cf, of = int(10.0 * KM.FPS), int(1.0 * KM.FPS)
        step = cf - 2 * of
        starts = list(range(0, max(1, T_ - 2 * of), step)) or [0]
        n = (cf - 1) * KM.HOP
        f_buf, o_buf = [], []

        def hk_f(_m, inp):
            f_buf.append(inp[0].detach().cpu().numpy())

        def hk_o(_m, inp):
            o_buf.append(inp[0].detach().cpu().numpy())

        h1 = self._kong.frame_model.fc.register_forward_pre_hook(hk_f)
        h2 = self._kong.reg_onset_model.fc.register_forward_pre_hook(hk_o)
        full = np.zeros((T_, 1024), np.float16)
        try:
            clips = []
            for s in starts:
                a0 = (s - of) * KM.HOP
                seg = np.zeros(n, np.float32)
                lo, hi = max(0, a0), min(len(x), a0 + n)
                if hi > lo:
                    seg[lo - a0: hi - a0] = x[lo:hi]
                clips.append((s, seg))
            with torch.no_grad():
                for i in range(0, len(clips), 8):
                    grp = clips[i: i + 8]
                    f_buf.clear(); o_buf.clear()
                    _ = self._kong(torch.from_numpy(np.stack([g[1] for g in grp])).to(self._dev))
                    emb = np.concatenate([f_buf[0], o_buf[0]], axis=-1)
                    for j, (s, _) in enumerate(grp):
                        lo, hi = s, min(T_, s + step)
                        if hi > lo:
                            full[lo:hi] = emb[j][of: of + hi - lo].astype(np.float16)
        finally:
            h1.remove(); h2.remove()

        X = np.zeros((len(notes), 1024), np.float32)
        midi = np.zeros(len(notes), np.int64)
        mask = np.zeros((len(notes), 6), bool)
        for k, (nt, opt) in enumerate(zip(notes, options)):
            c = int(round(float(nt["t"]) * KM.FPS))
            a, b = max(0, c), min(T_, c + 6)
            if b > a:
                X[k] = full[a:b].astype(np.float32).mean(axis=0)
            midi[k] = int(nt["pitch"])
            for s, _ in opt:
                if 1 <= s <= 6:
                    mask[k, s - 1] = True
        with torch.no_grad():
            lg = self._probe(torch.from_numpy(X), torch.from_numpy(midi), torch.from_numpy(mask))
            pr = torch.softmax(lg, dim=1).numpy()
        out = []
        for k, opt in enumerate(options):
            if not opt or not mask[k].any():
                out.append(None)
            elif len(opt) == 1:
                out.append([1.0 if s == opt[0][0] else 0.0 for s in range(1, 7)])
            else:
                out.append([float(v) for v in pr[k]])
        return out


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
        self._probe = None
        self._root = root
        self.kong_probe_ckpt = self._kong_probe_ckpt()

    def _kong_probe_ckpt(self) -> Path:
        """Kong backbone the string probe embeds with. Optional config key `kong_probe_embed_ckpt`: an absolute path,
        a path relative to the model directory (anything containing '/' or ending in '.pt'), or a gta-cloud run name
        (e.g. "mix_v1_kong_s1" -> gta-cloud/outputs/cloud_results/<run>/results/best_weights.pt). Default: mix_v1_kong_s1,
        the backbone playing_model_r5's probe was trained on. Must match the probe, or its probabilities are meaningless."""
        cloud = self._root.parent / "gta-cloud/outputs/cloud_results"
        v = self.cfg.get("kong_probe_embed_ckpt")
        if not v:
            return cloud / "mix_v1_kong_s1/results/best_weights.pt"
        p = Path(v)
        if p.is_absolute():
            return p
        if "/" in v or v.endswith(".pt"):
            return self.dir / p
        return cloud / v / "results/best_weights.pt"

    def kong_probe_info(self) -> dict:
        """{} unless the model uses the Kong string probe; else its backbone checkpoint path + short sha256 (for run info)."""
        if self.cfg.get("audio_feature") != "kong_string_probe":
            return {}
        import hashlib
        p = self.kong_probe_ckpt
        sha = None
        if p.exists():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            sha = h.hexdigest()[:16]
        return {"kong_probe_embed_ckpt": str(p), "kong_probe_embed_ckpt_sha256": sha}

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
            if self.cfg.get("audio_feature") == "kong_string_probe":
                if self._probe is None:
                    probe_p = self.dir / self.cfg.get("kong_probe_model", "kong_string_probe.pt")
                    cloud_dir = self._root.parent / "gta-cloud/src/tutortab/cloud_ft"
                    self._probe = KongStringProbe(probe_p, self.kong_probe_ckpt, cloud_dir)
                probs = self._probe.string_probs(notes, options, audio_path)
            else:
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
