"""The transcribe pipeline: audio -> notes -> strings/frets -> beats -> chords -> bars -> arrangement -> one JSON.

Every song goes through the same stages with the same settings; nothing per song is typed in by hand
(no lesson keys, stored progressions or tab files). Each stage is an entry in a registry, picked by name
in `config/transcribe.json` (or a CLI flag), and the output records the name and version of every stage.

    audio       fetch_audio      yt-dlp (one fixed command) or a local file; reuses audio already on disk
    detector    DETECTORS        listening_model (../gta-listen) | basic_pitch
    fingering   FINGERING        playing_model (default) | any tutortab.tab_predict predictor
    beats       BEATS            beat_this (Beat This!, own venv) | uniform (a fixed 120 bpm grid; tests only)
    chords      CHORD_MODELS     chord_model (trained CRNN, models/chords/<run>) | triad_rule (old fixed rule) | none
    bars        meter            meter model over the beats (with chord-change evidence) when chords = chord_model;
                                 spans between Beat This! downbeats otherwise
    arrangement arrange_v1       roles, shapes, sections, cleaned notes (tutortab.arrange) when chords = chord_model

Output (schema SCHEMA; also a valid tutortab.tab_eval tab: `notes` are the cleaned, playable notes):
    {"schema", "kind": "model_output", "video_id", "title", "duration",
     "source": {...}, "pipeline": {"version", "stages": {audio, detector, fingering, beats, chords, bars, arrangement}, "timing_s"},
     "notes":  [{"t", "dur", "pitch", "string", "fret", "confidence", "t_q", "role"}]   cleaned (arrangement)
     "raw_notes": [{"t", "dur", "pitch", "string", "fret", "confidence"}]               detector + playing model, uncleaned
     "beats": [s], "downbeats": [s],
     "bars": [{"t", "t_end", "beats", "meter", "role", "p_lead", "section", "chord": {"name", "shape_name", "capo", "frets",
               "shape_source", "confidence"} | null, "chords"?, "strums"?}],
     "sections": [{"t", "t_end", "bar_start", "bar_end", "label", "occurrence", "repeats"}],
     "chords": [{"t", "t_end", "name", "confidence", "source": "chord_model"}]  (or {"derived": true} for triad_rule),
     "arrangement": {...}, "full_spans": null, "sparse": false, "pitch_from_detector": true, "meta": {}}
`confidence` on notes is the detector's own note confidence in 0..1. Chord shape frets are low E first, relative to
the capo (null = not played); note frets are absolute.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import ytsource

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "tutortab.transcription/2"
AUDIO_EXT = (".m4a", ".webm", ".opus", ".mp3", ".wav", ".flac", ".ogg", ".aac", ".mp4")
CACHE = ROOT / "outputs/cache"


class PipelineError(Exception):
    code = "pipeline"


class BotCheck(PipelineError):
    code = "bot_check"


class DownloadError(PipelineError):
    code = "download"


class BadSource(PipelineError):
    code = "bad_source"


# --------------------------------------------------------------------------- config
def load_config(path=None, **overrides) -> dict:
    p = Path(path) if path else ROOT / "config/transcribe.json"
    cfg = json.loads(p.read_text())
    run = overrides.pop("listening_run", None)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if run is not None:
        runs = cfg.get("listening_model_runs") or {}
        if run not in runs:
            raise KeyError(f"unknown listening run {run!r}; known: {sorted(runs)}")
        cfg["listening_model_run"] = runs[run]
    return cfg


def rpath(p) -> Path:
    """Absolute path (relative ones are taken from the repo root). Symlinks are kept: a venv's bin/python
    must not be resolved to the base interpreter."""
    p = Path(p).expanduser()
    return Path(os.path.normpath(p if p.is_absolute() else ROOT / p))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _noop(stage, detail=""):
    pass


# --------------------------------------------------------------------------- stage 1: audio
def find_local_audio(video_id: str, dirs) -> Path | None:
    for d in dirs:
        d = rpath(d)
        for ext in AUDIO_EXT:
            p = d / f"{video_id}{ext}"
            if p.is_file() and p.stat().st_size > 0:
                return p
    return None


def ytdlp_command(yt_dlp: str, out_dir: Path, video_id: str) -> list[str]:
    """The one download command (argument list, never a shell string); the URL is rebuilt from a checked id."""
    return [str(yt_dlp), "--remote-components", "ejs:github", "-f", "bestaudio[ext=m4a]/bestaudio",
            "-o", f"{out_dir}/%(id)s.%(ext)s", "--no-progress",
            "--print-to-file", "after_move:title", f"{out_dir}/%(id)s.title.txt",   # the video's title, for display
            "--", ytsource.watch_url(video_id)]


def downloaded_title(video_id: str, dirs) -> str | None:
    """Title yt-dlp wrote next to the audio (<id>.title.txt) when it downloaded it, if any."""
    for d in dirs:
        p = rpath(d) / f"{video_id}.title.txt"
        if p.is_file():
            t = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            if t and t[-1].strip():
                return t[-1].strip()[:200]
    return None


def fetch_audio(video_id: str, cfg: dict, *, run=subprocess.run) -> tuple[Path, dict]:
    """Audio for a YouTube id: reuse a file already on disk, else download it once with yt-dlp.
    YouTube's bot check is reported as BotCheck and nothing else is tried."""
    if not ytsource.is_video_id(video_id):
        raise BadSource(f"not a YouTube video id: {video_id!r}")
    have = find_local_audio(video_id, cfg["audio_dirs"])
    if have:
        return have, {"name": "local_file", "path_dir": str(have.parent)}
    out_dir = rpath(cfg["download_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ytdlp_command(cfg["yt_dlp"], out_dir, video_id)
    r = run(cmd, capture_output=True, text=True, timeout=900)
    err = (r.stderr or "") + (r.stdout or "")
    if ytsource.is_bot_check(err):
        raise BotCheck("YouTube blocked the download with its bot check (\"Sign in to confirm you're not a bot\"). "
                       "Nothing else was tried; try again later.")
    got = find_local_audio(video_id, [out_dir])
    if r.returncode != 0 or got is None:
        last = [ln for ln in err.strip().splitlines() if ln.strip()][-3:]
        raise DownloadError("yt-dlp could not download the audio: " + (" | ".join(last) or f"exit code {r.returncode}"))
    return got, {"name": "yt_dlp", "yt_dlp": str(cfg["yt_dlp"]), "format": "bestaudio[ext=m4a]/bestaudio"}


# --------------------------------------------------------------------------- stage 2: note detection
class BasicPitch:
    """Spotify Basic Pitch (ICASSP 2022 model), default settings, run in-process; notes cached as CSV."""
    name = "basic_pitch"

    def __init__(self, cfg=None):
        self.cfg = cfg or {}

    def info(self) -> dict:
        try:
            from importlib.metadata import version
            v = version("basic-pitch")
        except Exception:  # noqa: BLE001
            v = "unknown"
        return {"name": self.name, "version": v, "settings": "library defaults (onset 0.5, frame 0.3, min note 127.7 ms)"}

    def detect(self, audio: Path, key: str) -> list[dict]:
        from . import tab_io
        out = CACHE / "notes" / self.name / f"{key}.csv"
        if not out.exists():
            from basic_pitch.inference import predict
            _, _, events = predict(str(audio))
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["start_time_s", "end_time_s", "pitch_midi", "velocity", "pitch_bend"])
                for s, e, p, amp, _ in sorted(events, key=lambda x: (x[0], x[2])):
                    w.writerow([round(float(s), 4), round(float(e), 4), int(p), int(round(127 * float(amp)))])
            tmp.rename(out)
        notes = tab_io.notes_from_basic_pitch_csv(out)
        for n in notes:
            n["confidence"] = round(min(1.0, n.pop("velocity", 0) / 127.0), 3)
        return notes


class ListeningModel:
    """The trained detector from ../gta-listen (claude/listening-model): detect_file(audio, run_dir) with the
    run's own dev-tuned thresholds (thresholds.json: onset_thr, frame_thr). The run folder is a training run
    (models/listening/<run>) or an export (models/listening/export/<name>: best.pt + thresholds.json); named
    runs are in config "listening_model_runs". Its code is loaded from that worktree as a separate package, so
    nothing is copied here. Output range comes from the loaded code (listen_data.MIDI_LO..; 33-88 since round
    2). Notes are cached by checkpoint hash, so a new checkpoint is picked up (and versioned) automatically."""
    name = "listening_model"
    MIDI_RANGE = (33, 88)

    def __init__(self, cfg):
        self.run_dir = rpath(cfg["listening_model_run"])
        self.code_dir = rpath(cfg["listening_model_code"])
        self._sha = None
        # Pipeline operating point (config "listening_model_operating_points", keyed by run folder name), or an
        # explicit cfg["listening_thr"] = {"onset_thr", "frame_thr"} (sweeps). Without either, the run's own
        # thresholds.json is used through detect_file, as before.
        op = dict((cfg.get("listening_model_operating_points") or {}).get(self.run_dir.name) or {})
        if cfg.get("listening_thr"):
            op = {**{k: v for k, v in op.items() if k == "lead_conf_thr"}, **cfg["listening_thr"], "source": "cfg listening_thr"}
        self.op = op

    def weights_sha(self) -> str:
        if self._sha is None:
            ck = self.run_dir / "best.pt"
            if not ck.exists():
                raise PipelineError(f"listening model checkpoint missing: {ck}")
            self._sha = sha256_file(ck)[:16]
        return self._sha

    def code_commit(self):
        try:
            r = subprocess.run(["git", "-C", str(self.code_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
            return r.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    def _module(self):
        import importlib.util
        import hashlib
        pkg = "tutortab_listen_" + hashlib.sha1(str(self.code_dir).encode()).hexdigest()[:10]   # one package per code dir
        self._pkg = pkg
        if pkg not in sys.modules:
            spec = importlib.util.spec_from_file_location(pkg, self.code_dir / "__init__.py",
                                                          submodule_search_locations=[str(self.code_dir)])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg] = mod
            spec.loader.exec_module(mod)
        import importlib
        return importlib.import_module(pkg + ".listen_model")

    def midi_range(self) -> list[int]:
        """Output pitch range of the loaded code (round 1: MIDI 40-88; round 2: 33-88)."""
        try:
            import importlib
            self._module()
            ld = importlib.import_module(self._pkg + ".listen_data")
            return [int(ld.MIDI_LO), int(ld.MIDI_LO + ld.N_PITCH - 1)]
        except Exception:  # noqa: BLE001
            return list(self.MIDI_RANGE)

    def thresholds(self) -> tuple[float, float]:
        """(onset, frame) actually used: the pipeline operating point when set, else the run's thresholds.json."""
        th = json.loads((self.run_dir / "thresholds.json").read_text())
        return (float(self.op.get("onset_thr", th["onset_thr"])), float(self.op.get("frame_thr", th["frame_thr"])))

    def arrange_overrides(self) -> dict:
        """Arrangement settings that belong to this operating point (lead_conf_thr), applied over params.json."""
        return {"lead_conf_thr": float(self.op["lead_conf_thr"])} if "lead_conf_thr" in self.op else {}

    def info(self) -> dict:
        th = json.loads((self.run_dir / "thresholds.json").read_text())
        on, fr = self.thresholds()
        extra = {}
        if self.op:
            extra = {"operating_point": {k: v for k, v in self.op.items()},
                     "export_thresholds": {"onset_thr": th.get("onset_thr"), "frame_thr": th.get("frame_thr")}}
        return {"name": self.name, "run": self.run_dir.name, "checkpoint": "best.pt", "weights_sha256": self.weights_sha(),
                "onset_thr": on, "frame_thr": fr, **extra, "midi_range": self.midi_range(),
                "code": str(self.code_dir), "code_commit": self.code_commit(),
                "threshold_dev_ids": sorted({v for k, ids in (th.get("dev_ids") or {}).items() if k != "guitarset" for v in ids})}

    def probabilities(self, audio: Path, key: str):
        """Onset and frame probabilities (T, N_PITCH) of the network, cached per checkpoint and audio
        (outputs/cache/listen_probs/<sha>/<key>.npz, float32), so a threshold sweep runs the network once."""
        import numpy as np
        f = CACHE / "listen_probs" / f"{self.name}-{self.weights_sha()}" / f"{key}.npz"
        if f.exists():
            z = np.load(f)
            return z["on"].astype(np.float32), z["fr"].astype(np.float32)
        import importlib
        lm = self._module()
        ld = importlib.import_module(self._pkg + ".listen_data")
        model = lm.load(self.run_dir / "best.pt", "cpu")[0]
        on, fr = lm.infer(model, ld.decode(Path(audio)), "cpu")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez_compressed(tmp, on=on.astype(np.float32), fr=fr.astype(np.float32))
        tmp.rename(f)
        return on, fr

    def detect(self, audio: Path, key: str) -> list[dict]:
        if self.op:
            on_t, fr_t = self.thresholds()
            out = CACHE / "notes" / f"{self.name}-{self.weights_sha()}-on{on_t:g}-fr{fr_t:g}" / f"{key}.json"
        else:
            out = CACHE / "notes" / f"{self.name}-{self.weights_sha()}" / f"{key}.json"
        if out.exists():
            notes = json.loads(out.read_text())
        else:
            if self.op:
                on, fr = self.probabilities(audio, key)
                notes = self._module().decode(on, fr, on_t, fr_t)
            else:
                notes = self._module().detect_file(audio, self.run_dir, "cpu")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(notes))
        res = []
        for n in notes:
            res.append({"t": float(n["t"]), "pitch": int(n["pitch"]), "dur": n.get("dur"),
                        "confidence": round(min(1.0, float(n.get("velocity", 64)) / 127.0), 3)})
        return sorted(res, key=lambda n: (n["t"], n["pitch"]))


class KongDetector:
    """Fine-tuned Kong et al. 2021 piano CRNN from ../gta-cloud (claude/cloud-finetune).

    Supports either a single checkpoint (`kong_checkpoints`: [path]) or a probability-averaged ensemble of multiple
    checkpoints, plus a named preset via `kong_run` in `kong_runs`. Supports `onset_thr`, `frame_thr`, and optional
    calibration-free `max_dur_s` duration clamping. Probabilities and decoded notes are cached by checkpoint hash.
    """
    name = "kong"
    MIDI_RANGE = (33, 88)

    def __init__(self, cfg):
        runs = cfg.get("kong_runs") or {}
        run_name = cfg.get("kong_run")
        preset = dict(runs[run_name]) if run_name and run_name in runs else {}
        if run_name and run_name not in runs:
            raise KeyError(f"unknown kong_run {run_name!r}; known: {sorted(runs)}")
        ckpts = cfg.get("kong_checkpoints") or preset.get("checkpoints")
        if not ckpts:
            raise PipelineError("kong detector requires kong_checkpoints or a valid kong_run in config")
        if isinstance(ckpts, (str, Path)):
            ckpts = [ckpts]
        self.checkpoints = [rpath(p) for p in ckpts]
        self.code_dir = rpath(cfg.get("kong_code") or "../gta-cloud/src/tutortab/cloud_ft")
        self.run_name = run_name or (self.checkpoints[0].parent.parent.name if len(self.checkpoints) == 1 else "ensemble")
        self.onset_thr = float(cfg.get("kong_onset_thr", preset.get("onset_thr", 0.15)))
        self.frame_thr = float(cfg.get("kong_frame_thr", preset.get("frame_thr", 0.999)))
        md = cfg.get("kong_max_dur_s", preset.get("max_dur_s"))
        self.max_dur_s = float(md) if md is not None else None
        self.tuning_normalize = bool(cfg.get("tuning_normalize", False))
        self.device = cfg.get("kong_device")
        self._sha = None

    def weights_sha(self) -> str:
        if self._sha is None:
            import hashlib
            h = hashlib.sha256()
            for ck in self.checkpoints:
                if not ck.exists():
                    raise PipelineError(f"kong checkpoint missing: {ck}")
                h.update(sha256_file(ck).encode())
            self._sha = h.hexdigest()[:16]
        return self._sha

    def _cloud_ft(self):
        import hashlib
        import importlib
        import importlib.util
        pkg = "tutortab_cloud_ft_" + hashlib.sha1(str(self.code_dir).encode()).hexdigest()[:10]
        if pkg not in sys.modules:
            spec = importlib.util.spec_from_file_location(pkg, self.code_dir / "__init__.py",
                                                          submodule_search_locations=[str(self.code_dir)])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg] = mod
            spec.loader.exec_module(mod)
        return importlib.import_module(pkg + ".kong"), importlib.import_module(pkg + ".score")

    def info(self) -> dict:
        return {
            "name": self.name, "run": self.run_name,
            "checkpoints": [str(p) for p in self.checkpoints],
            "weights_sha256": self.weights_sha(),
            "onset_thr": self.onset_thr, "frame_thr": self.frame_thr,
            "max_dur_s": self.max_dur_s, "midi_range": list(self.MIDI_RANGE),
            "code": str(self.code_dir),
        }

    def _load_audio_16k(self, audio: Path):
        import numpy as np
        r = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, check=True,
        )
        x = np.frombuffer(r.stdout, dtype=np.float32).copy()
        if self.tuning_normalize and len(x) >= 16000:
            try:
                import librosa
                # Estimate tuning offset in semitones ([-0.5, 0.5]); shift back to A=440Hz if noticeably off
                t_st = float(librosa.estimate_tuning(y=x[:16000 * 45], sr=16000))
                if 0.12 <= abs(t_st) <= 0.48:
                    x = librosa.effects.pitch_shift(x, sr=16000, n_steps=-t_st).astype(np.float32)
            except Exception:
                pass
        return x

    def _infer_one(self, ckpt: Path, x, KM, torch, dev: str):
        import numpy as np
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = KM.KongNoteModel()
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        m = m.to(dev).eval()
        ks = KM.key_range(self.MIDI_RANGE[0], self.MIDI_RANGE[1])
        T_ = len(x) // KM.HOP + 1
        cf, of = int(10.0 * KM.FPS), int(1.0 * KM.FPS)
        step = cf - 2 * of
        P = ks.stop - ks.start
        on_out = np.zeros((T_, P), np.float32)
        fr_out = np.zeros((T_, P), np.float32)
        starts = list(range(0, max(1, T_ - 2 * of), step)) or [0]
        n = (cf - 1) * KM.HOP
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
                o = m(torch.from_numpy(np.stack([g[1] for g in grp])).to(dev))
                on_b = torch.sigmoid(o["onset"][..., ks].float()).cpu().numpy()
                fr_b = torch.sigmoid(o["frame"][..., ks].float()).cpu().numpy()
                for j, (s, _) in enumerate(grp):
                    lo, hi = s, min(T_, s + step)
                    if hi > lo:
                        on_out[lo:hi] = on_b[j][of: of + hi - lo]
                        fr_out[lo:hi] = fr_b[j][of: of + hi - lo]
        return on_out, fr_out

    def probabilities(self, audio: Path, key: str):
        import numpy as np
        f = CACHE / "kong_probs" / f"{self.name}-{self.weights_sha()}" / f"{key}.npz"
        if f.exists():
            z = np.load(f)
            return z["on"].astype(np.float32), z["fr"].astype(np.float32)
        import torch
        KM, _ = self._cloud_ft()
        dev = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        x = self._load_audio_16k(Path(audio))
        ons, frs = [], []
        for ck in self.checkpoints:
            on_i, fr_i = self._infer_one(ck, x, KM, torch, dev)
            ons.append(on_i); frs.append(fr_i)
        t_min = min(a.shape[0] for a in ons)
        on = np.mean([a[:t_min] for a in ons], axis=0).astype(np.float32)
        fr = np.mean([a[:t_min] for a in frs], axis=0).astype(np.float32)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez_compressed(tmp, on=on.astype(np.float16), fr=fr.astype(np.float16))
        tmp.rename(f)
        return on, fr

    def decode_probs(self, on, fr) -> list[dict]:
        KM, SC = self._cloud_ft()
        notes = SC.decode(on, fr, self.onset_thr, self.frame_thr, KM.FPS, self.MIDI_RANGE[0])
        res = []
        for n in notes:
            dur = float(n["dur"]) if n.get("dur") is not None else None
            if dur is not None and self.max_dur_s is not None:
                dur = round(min(dur, self.max_dur_s), 4)
            res.append({"t": float(n["t"]), "pitch": int(n["pitch"]), "dur": dur,
                        "confidence": round(min(1.0, float(n.get("velocity", 64)) / 127.0), 3)})
        return sorted(res, key=lambda n: (n["t"], n["pitch"]))

    def detect(self, audio: Path, key: str) -> list[dict]:
        cap = f"-cap{self.max_dur_s:g}" if self.max_dur_s is not None else ""
        out = CACHE / "notes" / f"{self.name}-{self.weights_sha()}-on{self.onset_thr:g}-fr{self.frame_thr:g}{cap}" / f"{key}.json"
        if out.exists():
            return json.loads(out.read_text())
        on, fr = self.probabilities(audio, key)
        res = self.decode_probs(on, fr)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        return res


def pool_repeat_probs(on, bars: list[dict], fps: float = 100.0, alpha: float = 0.2):
    """Blend onset probabilities across bar-aligned repeated sections (same section label) to suppress band bleed."""
    import numpy as np
    from collections import defaultdict
    if alpha <= 0 or not bars:
        return on
    runs = []
    for b in bars:
        sec = b.get("section")
        if not sec:
            continue
        if runs and runs[-1][0] == sec:
            runs[-1][1].append(b)
        else:
            runs.append((sec, [b]))
    by_sec = defaultdict(list)
    for sec, bs in runs:
        by_sec[sec].append(bs)
    out = on.copy()
    T = on.shape[0]
    GRID = 128
    for occs in by_sec.values():
        if len(occs) < 2:
            continue
        for bi in range(max(len(o) for o in occs)):
            slices = []
            for o in occs:
                if bi >= len(o):
                    continue
                a = max(0, int(round(o[bi]["t"] * fps)))
                b = min(T, int(round(o[bi]["t_end"] * fps)))
                if b - a < 8:
                    continue
                idx = np.linspace(a, b - 1, GRID)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, b - 1)
                w = (idx - lo)[:, None]
                slices.append((a, b, on[lo] * (1.0 - w) + on[hi] * w))
            if len(slices) < 2:
                continue
            mean_bar = np.mean([s[2] for s in slices], axis=0)
            for a, b, _ in slices:
                idx = np.linspace(0, GRID - 1, b - a)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, GRID - 1)
                w = (idx - lo)[:, None]
                out[a:b] = (1.0 - alpha) * out[a:b] + alpha * (mean_bar[lo] * (1.0 - w) + mean_bar[hi] * w)
    return out


DETECTORS = {"basic_pitch": BasicPitch, "listening_model": ListeningModel, "kong": KongDetector}


def get_detector(name: str, cfg: dict):
    if name not in DETECTORS:
        raise KeyError(f"unknown detector {name!r}; known: {sorted(DETECTORS)}")
    return DETECTORS[name](cfg)


# --------------------------------------------------------------------------- stage 2a: optional separation front end
DETECTOR_INPUTS = ("mix", "guitar_stem", "guitar_plus_other", "auto")
STEM_MIXES = {
    "guitar_stem": ("guitar",),
    "guitar_plus_other": ("guitar", "other"),
    "drums_plus_bass": ("drums", "bass"),
    "guitar_other_bass": ("guitar", "other", "bass"),
}
SEP_DEFAULT = {"python": "../gta-mix/.venv-sep/bin/python", "model": "htdemucs_6s", "device": "mps"}
_SEP_READY: dict = {}


def offline_env() -> dict:
    """Environment for every separator call: Hugging Face hub offline, so a missing model fails instead of downloading."""
    return {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def separator_ready(sep: dict) -> None:
    """Ask the separator venv to load the model with the hub offline (wherever that Demucs version keeps its weights).
    Raises PipelineError if it cannot; checked once per process."""
    k = (sep["python"], sep["model"])
    if _SEP_READY.get(k):
        return
    py = rpath(sep["python"])
    if not py.exists():
        raise PipelineError(f"separator python missing: {py}")
    r = subprocess.run([str(py), "-c", f"from demucs.pretrained import get_model; get_model({sep['model']!r})"],
                       capture_output=True, text=True, env=offline_env(), timeout=300)
    if r.returncode != 0:
        raise PipelineError(f"separator model {sep['model']} does not load offline (weights not on disk?); it is never "
                            f"downloaded by the pipeline: {r.stderr[-400:]}")
    _SEP_READY[k] = True


def stem_mix_audio(audio: Path, audio_sha: str, which: str, cfg: dict) -> tuple[Path, dict]:
    """Return a cached Demucs stem or sum of stems (`which` in STEM_MIXES or 'mix')."""
    if which == "mix":
        return audio, {"name": "mix"}
    if which not in STEM_MIXES:
        raise KeyError(f"unknown stem mix {which!r}; known: {sorted(STEM_MIXES)}")
    parts = STEM_MIXES[which]
    sep = {**SEP_DEFAULT, **(cfg.get("separator") or {})}
    d = CACHE / "stems" / sep["model"] / audio_sha
    want = d / (f"{parts[0]}.wav" if len(parts) == 1 else f"{which}.wav")
    info = {"name": which, "separator": sep["model"], "device": sep["device"], "cache": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d)}
    if want.exists():
        return want, {**info, "cached": True}
    need_sep = any(not (d / f"{st}.wav").exists() for st in parts)
    if need_sep:
        separator_ready(sep)
        py = rpath(sep["python"])
        import tempfile
        d.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=d.parent) as td:
            td = Path(td)
            wav = td / "in.wav"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-vn", "-ac", "2", "-ar", "44100", str(wav)], check=True)
            r = subprocess.run([str(py), "-m", "demucs.separate", "-n", sep["model"], "-d", sep["device"], "--float32",
                                "-o", str(td / "sep"), str(wav)], capture_output=True, text=True, env=offline_env())
            if r.returncode != 0:
                raise PipelineError(f"separation failed: {r.stderr[-600:]}")
            sd = td / "sep" / sep["model"] / "in"
            if d.exists():
                for st in ("guitar", "other", "drums", "bass"):
                    if (sd / f"{st}.wav").exists() and not (d / f"{st}.wav").exists():
                        (sd / f"{st}.wav").rename(d / f"{st}.wav")
            else:
                out = td / "out"
                out.mkdir()
                for st in ("guitar", "other", "drums", "bass"):
                    if (sd / f"{st}.wav").exists():
                        (sd / f"{st}.wav").rename(out / f"{st}.wav")
                out.rename(d)                              # whole folder appears at once (resumable, no partial stems)
    if len(parts) > 1 and not want.exists():
        tmp = d / f"{which}.tmp.wav"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        for st in parts:
            cmd += ["-i", str(d / f"{st}.wav")]
        cmd += ["-filter_complex", f"amix=inputs={len(parts)}:normalize=0", str(tmp)]
        subprocess.run(cmd, check=True)
        tmp.rename(want)
    return want, {**info, "cached": False}


def _wav_rms(p: Path) -> float:
    import numpy as np
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    x = np.frombuffer(r.stdout, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def onset_features_for(audio: Path) -> dict | None:
    """tutortab.arrange.onset_features of an audio file (mono, 16 kHz via ffmpeg); None if ffmpeg cannot decode it
    (the role fix and strum decoding are then inert)."""
    import numpy as np
    from . import arrange
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True)
    if r.returncode != 0 or len(r.stdout) < 4 * 1600:
        return None
    return arrange.onset_features(np.frombuffer(r.stdout, dtype=np.float32), 16000)


def detector_input_audio(audio: Path, audio_sha: str, cfg: dict) -> tuple[Path, dict]:
    """cfg["detector_input"]: "mix" | "guitar_stem" | "guitar_plus_other" | "auto" (solo -> mix, band -> guitar+other)."""
    which = cfg.get("detector_input", "mix")
    if which not in DETECTOR_INPUTS:
        raise KeyError(f"unknown detector_input {which!r}; known: {DETECTOR_INPUTS}")
    if which == "auto":
        go_path, go_info = stem_mix_audio(audio, audio_sha, "guitar_plus_other", cfg)
        db_path, _ = stem_mix_audio(audio, audio_sha, "drums_plus_bass", cfg)
        ratio = _wav_rms(db_path) / (_wav_rms(go_path) + 1e-6)
        if ratio < 0.25:
            return audio, {"name": "auto_solo_mix", "band_ratio": round(ratio, 3)}
        return go_path, {**go_info, "name": "auto_band_guitar_plus_other", "band_ratio": round(ratio, 3)}
    return stem_mix_audio(audio, audio_sha, which, cfg)


# --------------------------------------------------------------------------- stage 3: strings and frets
def model_dir_info(d: Path) -> dict:
    cfg = json.loads((d / "config.json").read_text())
    files = ["config.json", cfg.get("hmm", "hmm.json")] + list(cfg.get("checkpoints", []))
    h = hashlib.sha256()
    per = {}
    for f in files:
        p = d / f
        if not p.exists():
            raise PipelineError(f"playing model file missing: {p} (weights are read from the gta-model worktree)")
        s = sha256_file(p)
        per[f] = s[:16]
        h.update(f.encode() + s.encode())
    return {"dir": str(d), "variant": cfg.get("variant"), "use_cnn": cfg.get("use_cnn"), "created": cfg.get("created"),
            "trained_on": cfg.get("trained_on"), "config": cfg, "files_sha256": per, "sha256": h.hexdigest()[:16]}


def fingering_stage(name: str, cfg: dict):
    """-> (predictor, info). playing_model is loaded from cfg['playing_model_dir'] at run time."""
    from . import tab_predict
    if name == "playing_model":
        d = rpath(cfg["playing_model_dir"])
        info = {"name": name, **model_dir_info(d)}
        pred = tab_predict.PlayingModel(model_dir=d)
        if info.get("use_cnn"):
            info["string_cnn_sha256"] = sha256_file(pred.cnn_path)[:16] if Path(pred.cnn_path).exists() else None
        return pred, info
    return tab_predict.get_predictor(name), {"name": name}


# --------------------------------------------------------------------------- stage 4: beats and bars
def beat_python(cfg: dict) -> Path | None:
    cands = cfg.get("beats_python") or []
    for c in [cands] if isinstance(cands, str) else cands:
        p = rpath(c)
        if p.exists():
            return p
    return None


def beat_this(audio: Path, key: str, cfg: dict) -> tuple[list[float], list[float], dict]:
    """Beat This! (CPJKU, ISMIR 2024; checkpoint final0), the network's own peak picking, run in its venv."""
    py = beat_python(cfg)
    if py is None:
        raise PipelineError("Beat This! venv not found (config beats_python)")
    out = CACHE / "beats" / f"{key}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(py), str(ROOT / "scripts/beat_activations.py"), str(audio), str(out)],
                           capture_output=True, text=True, timeout=3600)
        if r.returncode != 0 or not out.exists():
            raise PipelineError("beat tracker failed: " + (r.stderr or "").strip()[-300:])
    import numpy as np
    z = np.load(out)
    beats = [round(float(x), 4) for x in z["net_beats"]]
    downs = [round(float(x), 4) for x in z["net_downbeats"]]
    from . import meter
    dact = meter.downbeat_activation(beats, z["downbeat"]) if "downbeat" in z.files else None
    return beats, downs, {"name": "beat_this", "checkpoint": "final0", "decoding": "network peak picking (dbn=False)",
                          "venv": str(py.parent.parent.name), "_dact": dact}


def uniform_beats(duration: float, bpm: float = 120.0, per_bar: int = 4):
    step = 60.0 / bpm
    beats = [round(i * step, 4) for i in range(int(duration / step) + 1)]
    dact = [0.9 if i % per_bar == 0 else 0.05 for i in range(len(beats))]
    return beats, beats[::per_bar], {"name": "uniform", "bpm": bpm, "_dact": dact}


def bars_from(beats: list[float], downbeats: list[float], duration: float) -> list[dict]:
    """Bars = spans between consecutive downbeats (each snapped to its nearest beat); without downbeats, groups of 4."""
    if not beats:
        return []
    idx = []
    for d in downbeats:
        j = min(range(len(beats)), key=lambda i: abs(beats[i] - d))
        if abs(beats[j] - d) < 0.2 and (not idx or j > idx[-1]):
            idx.append(j)
    if len(idx) < 2:
        idx = list(range(0, len(beats), 4))
    out = []
    for a, b in zip(idx, idx[1:] + [None]):
        t_end = beats[b] if b is not None else (beats[-1] + (beats[-1] - beats[-2] if len(beats) > 1 else 0.5))
        n = (b if b is not None else len(beats)) - a
        out.append({"t": beats[a], "t_end": round(t_end, 4), "beats": n, "beat_index": a})
    return out


# --------------------------------------------------------------------------- stage 5: chords (derived)
PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TRIADS = [(r, q, {r, (r + (4 if q == "" else 3)) % 12, (r + 7) % 12}) for r in range(12) for q in ("", "m")]
CHORD_RULE = "triad_rule_v1"


def chord_for_span(notes: list[dict], t0: float, t1: float, min_weight: float = 0.25) -> str:
    """Fixed rule: duration x confidence weighted pitch-class histogram of the notes sounding in [t0, t1);
    best major/minor triad by (weight inside - 0.5 x weight outside + 0.3 x bass weight on the root).
    Too little sound -> "N.C."."""
    h = [0.0] * 12
    bass = [0.0] * 12
    low = None
    for n in notes:
        a, b = n["t"], n["t"] + max(0.05, n.get("dur") or 0.1)
        ov = min(b, t1) - max(a, t0)
        if ov <= 0:
            continue
        w = ov * (n.get("confidence") or 0.5)
        h[n["pitch"] % 12] += w
        low = n["pitch"] if low is None else min(low, n["pitch"])
    if sum(h) < min_weight:
        return "N.C."
    for n in notes:
        if n["pitch"] <= (low or 0) + 4 and min(n["t"] + (n.get("dur") or 0.1), t1) > max(n["t"], t0):
            bass[n["pitch"] % 12] += 1
    tot = sum(h)
    best = max(TRIADS, key=lambda c: (sum(h[p] for p in c[2]) - 0.5 * (tot - sum(h[p] for p in c[2])) + 0.3 * bass[c[0]] * tot / max(1, sum(bass)), -c[0]))
    return PC_NAMES[best[0]] + best[1]


def derive_chords(notes: list[dict], bars: list[dict]) -> list[dict]:
    out = []
    for b in bars:
        name = chord_for_span(notes, b["t"], b["t_end"])
        if out and out[-1]["name"] == name and abs(out[-1]["t_end"] - b["t"]) < 1e-6:
            out[-1]["t_end"] = b["t_end"]
        else:
            out.append({"t": b["t"], "t_end": b["t_end"], "name": name, "derived": True})
    return out


class ChordModel:
    """The trained chord model (tutortab.chord_model, scripts/train_chords.py): CQT -> frame posteriors over root,
    quality and bass. Weights: <chord_model_run>/best.pt (never committed; sha256 recorded); decoding settings tuned on
    dev (<run>/decode.json) and the meter model's (<run>/meter.json). Posteriors are cached by audio key + weights hash."""
    name = "chord_model"

    def __init__(self, cfg):
        self.run_dir = rpath(cfg["chord_model_run"])
        self._sha = None
        self._net = None

    def weights_sha(self) -> str:
        if self._sha is None:
            ck = self.run_dir / "best.pt"
            if not ck.exists():
                raise PipelineError(f"chord model checkpoint missing: {ck}")
            self._sha = sha256_file(ck)[:16]
        return self._sha

    def decode_params(self) -> dict:
        p = self.run_dir / "decode.json"
        d = json.loads(p.read_text()) if p.exists() else {}
        return d

    def meter_params(self):
        p = self.run_dir / "meter.json"
        return json.loads(p.read_text())["params"] if p.exists() else None

    def info(self) -> dict:
        d = self.decode_params()
        return {"name": self.name, "run": self.run_dir.name, "checkpoint": "best.pt", "weights_sha256": self.weights_sha(),
                "decode": d.get("params"), "meter": self.meter_params(), "qualities": __import__("tutortab.chord_vocab", fromlist=["x"]).QUALITIES}

    def posteriors(self, audio: Path, key: str) -> dict:
        import numpy as np
        from . import chord_data, chord_model
        out = CACHE / "chord_post" / f"{self.name}-{self.weights_sha()}" / f"{key}.npz"
        if out.exists():
            z = np.load(out)
            return {k: z[k].astype(np.float64) for k in ("root", "qual", "bass")}
        if self._net is None:
            self._net = chord_model.load(self.run_dir / "best.pt")[0]
        C = chord_data.cqt(chord_data.decode(audio))
        post = chord_model.posteriors(self._net, C)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{k: v.astype(np.float32) for k, v in post.items()})
        return post


    def template_frames(self, audio: Path, key: str, beta: float):
        """Frame log-likelihoods of the chroma-template HMM baseline (chord_model.template_loglik), for decode-time
        fusion when the run's decode.json has w_fuse > 0. Cached like the posteriors."""
        import numpy as np
        from . import chord_data, chord_model
        out = CACHE / "chord_tmpl" / f"b{beta:g}" / f"{key}.npy"
        if out.exists():
            return np.load(out).astype(np.float64)
        S = chord_model.template_loglik(chord_data.cqt(chord_data.decode(audio)), beta=beta)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, S.astype(np.float32))
        return S


CHORD_MODELS = {"chord_model": ChordModel}


def state_prior(transitions: dict | None):
    """Log prior over chord states for a change (quality frequencies of the training labels, roots uniform)."""
    import math
    import numpy as np
    from . import chord_model as cm
    qp = np.array((transitions or {}).get("quality_prior") or [1.0] * cm.NQ, float)
    qp = qp / qp.sum()
    pr = np.empty(cm.NSTATE)
    pr[0] = math.log(0.05)
    pr[1:] = np.log(0.95 * np.tile(qp, 12) / 12)
    return pr


# --------------------------------------------------------------------------- the pipeline
def audio_duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
                       capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 3)
    except ValueError:
        return 0.0


def known_title(video_id: str) -> str | None:
    """Display title from the repo's harvested metadata (manifest / candidates), if this id is there."""
    for f, col in ((ROOT / "data/manifest.csv", "title"), (ROOT / "data/candidates/videos.csv", "title")):
        if not f.exists():
            continue
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("video_id") == video_id and row.get(col):
                    return row[col]
    return None


def pipeline_version(stages: dict) -> str:
    keys = {k: {kk: vv for kk, vv in v.items() if kk in ("name", "version", "sha256", "run", "weights_sha256", "checkpoint", "rule",
                                                          "role_model_sha256", "shape_model_sha256", "params", "decode", "meter")}
            for k, v in stages.items() if k != "audio"}
    return "tt-" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:10]


def transcribe(source: str, cfg: dict | None = None, *, progress=_noop, title: str | None = None) -> dict:
    """source = YouTube URL | 11-character id | path to an audio file. Returns the transcription dict."""
    cfg = cfg or load_config()
    timing = {}
    t_all = time.time()
    p = Path(source).expanduser()
    if p.suffix.lower() in AUDIO_EXT and p.is_file():
        vid = p.stem
        audio, a_info = p.resolve(), {"name": "local_file"}
        src = {"type": "file", "id": vid}
    else:
        vid = ytsource.parse_youtube(source)
        if vid is None:
            raise BadSource("not a YouTube link, an 11-character video id or an audio file: " + repr(source)[:80])
        progress("fetching")
        t = time.time()
        audio, a_info = fetch_audio(vid, cfg)
        timing["audio"] = round(time.time() - t, 2)
        src = {"type": "youtube", "id": vid, "url": ytsource.watch_url(vid)}
    src.update({"audio_file": audio.name, "audio_bytes": audio.stat().st_size, "audio_sha256": sha256_file(audio)[:16]})
    key = f"{vid}-{src['audio_sha256']}"
    duration = audio_duration(audio)

    det_audio, det_key, sep_info = audio, key, None
    if cfg.get("detector_input", "mix") != "mix":
        progress("separating", cfg["detector_input"])
        t = time.time()
        det_audio, sep_info = detector_input_audio(audio, src["audio_sha256"], cfg)
        det_key = f"{key}-{sep_info['name']}"
        if cfg.get("tuning_normalize"):
            det_key += "-tnorm"
        timing["separation"] = round(time.time() - t, 2)
    elif cfg.get("tuning_normalize"):
        det_key = f"{key}-tnorm"
    progress("detecting", cfg["detector"])
    t = time.time()
    det_cfg = cfg
    if sep_info and sep_info.get("name") == "auto_band_guitar_plus_other" and cfg.get("kong_run_band"):
        det_cfg = {**cfg, "kong_run": cfg["kong_run_band"]}     # band-routed audio: preset chosen by scripts/strum_metric.py
    det = get_detector(cfg["detector"], det_cfg)
    d_info = det.info()
    d_info["input"] = sep_info or {"name": "mix"}
    raw = det.detect(det_audio, det_key)
    timing["detector"] = round(time.time() - t, 2)

    progress("fingering", cfg["fingering"])
    t = time.time()
    pred, f_info = fingering_stage(cfg["fingering"], cfg)
    tab = pred.predict(raw, audio, video_id=vid, source_notes=d_info["name"])
    notes = []
    for n in tab["notes"]:
        notes.append({"t": round(n["t"], 4), "dur": round(n["dur"], 4) if n.get("dur") is not None else None, "pitch": n["pitch"],
                      "string": n.get("string"), "fret": n.get("fret"), "confidence": n.get("confidence")})
    timing["fingering"] = round(time.time() - t, 2)

    progress("beats", cfg["beats"])
    t = time.time()
    b_in = cfg.get("beats_input", "mix")
    b_audio, b_key = audio, key
    if b_in == "auto":
        if sep_info and sep_info.get("name") == "auto_band_guitar_plus_other":
            b_in = "drums_plus_bass"
        else:
            b_in = "mix"
    if b_in != "mix":
        b_audio, _ = stem_mix_audio(audio, src["audio_sha256"], b_in, cfg)
        b_key = f"{key}-{b_in}"
    if cfg["beats"] == "beat_this":
        beats, downs, b_info = beat_this(b_audio, b_key, cfg)
    elif cfg["beats"] == "uniform":
        beats, downs, b_info = uniform_beats(duration or (notes[-1]["t"] + 1 if notes else 1))
    else:
        raise KeyError(f"unknown beats stage {cfg['beats']!r}")
    b_info["input"] = b_in
    dact = b_info.pop("_dact", None)
    timing["beats"] = round(time.time() - t, 2)

    chords, sections, arr = [], [], None
    clean_notes = notes
    c_info = {"name": "none"}
    bar_info = {"name": "beat_this_downbeats", "note": "bar = span between consecutive Beat This! downbeats"}
    ar_info = {"name": "none"}
    cname = cfg.get("chords", "none")
    if cname in CHORD_MODELS:
        progress("chords", cname)
        t = time.time()
        cm_stage = CHORD_MODELS[cname](cfg)
        c_info = cm_stage.info()
        c_in = cfg.get("chords_input", "mix")
        c_audio, c_key = audio, key
        if c_in != "mix":
            c_audio, _ = stem_mix_audio(audio, src["audio_sha256"], c_in, cfg)
            c_key = f"{key}-{c_in}"
        c_info["input"] = c_in
        post = cm_stage.posteriors(c_audio, c_key)
        timing["chords"] = round(time.time() - t, 2)
        progress("arranging", "arrange_v1")
        t = time.time()
        from . import arrange
        role, shape, a_params = arrange.load_models(rpath(cfg.get("arrange_dir", "models/arrange")))
        # detector-specific settings (confidence scales differ between note detectors), tuned on dev
        a_params = {k: v for k, v in a_params.items() if k not in ("by_detector", "tuned_on", "rule", "sections_tuned_on")} | \
            (a_params.get("by_detector") or {}).get(cfg["detector"], {})
        a_params.pop("dev_f1", None)
        a_params |= getattr(det, "arrange_overrides", dict)()      # the detector's pipeline operating point (config)
        dec = cm_stage.decode_params()
        cpar = dict(dec.get("params") or {"p_change_bar": 0.5, "p_change_beat": 0.08, "bass_thr": 0.5, "obs_scale": 1.0})
        if dact is None:
            from . import meter as _m
            dact = [0.9 if any(abs(b - d) < 0.05 for d in downs) else 0.05 for b in beats]
        extra = cm_stage.template_frames(c_audio, c_key, float(cpar.get("tmpl_beta", 20.0))) if cpar.get("w_fuse", 0) > 0 else None
        onset = None
        eff = {**arrange.DEFAULT_PARAMS, **a_params}
        is_band = bool(sep_info and sep_info.get("name") == "auto_band_guitar_plus_other")
        aux = arrange.load_aux(rpath(cfg.get("arrange_dir", "models/arrange")))
        if eff["strum_decode"] or eff["role_audio"] or (eff["role_band"] and is_band):
            onset = onset_features_for(det_audio)       # onsets of the detector's input (guitar+other when band-routed)
            if onset is not None and hasattr(det, "probabilities"):
                # the detector's onset probabilities (cached by the detector stage): texture gate / band-path role
                on_p, _ = det.probabilities(det_audio, det_key)
                onset.update({"kong_on": on_p, "kong_fps": 100.0, "kong_midi_lo": det.MIDI_RANGE[0]})
        arr = arrange.build(notes, beats, dact, duration or (beats[-1] + 1 if beats else 1), post, role=role, shape=shape,
                            params=a_params, chord_params=cpar, prior=state_prior(dec.get("transitions")),
                            meter_params=cm_stage.meter_params(), extra=extra, onset=onset,
                            gate=aux["gate"], role_band=aux["role_band"], band=is_band)
        if eff["strum_decode"]:
            for n in notes:
                n["source"] = "detector"
        bars = arr["bars"]
        chords = arr["chords"]
        sections = arr["sections"]
        clean_notes = arr["notes"]
        bar_info = {"name": "meter", "params": cm_stage.meter_params(), "note": "meter-consistency HMM over Beat This! beats, "
                    "downbeat phase chosen jointly with the chord model's change evidence (tutortab.meter)"}
        ar_info = {"name": arrange.VERSION, "role_model": bool(role), "shape_model": bool(shape),
                  "role_model_sha256": hashlib.sha256(json.dumps(role.d, sort_keys=True).encode()).hexdigest()[:16] if role else None,
                  "shape_model_sha256": hashlib.sha256(json.dumps(shape.d, sort_keys=True).encode()).hexdigest()[:16] if shape else None,
                  "gate_sha256": hashlib.sha256(json.dumps(aux["gate"].d, sort_keys=True).encode()).hexdigest()[:16] if aux["gate"] else None,
                  "role_band_sha256": hashlib.sha256(json.dumps(aux["role_band"].d, sort_keys=True).encode()).hexdigest()[:16] if aux["role_band"] else None,
                  "band_routed": is_band, "params": arr["info"]["params"]}
        timing["arrangement"] = round(time.time() - t, 2)
    else:
        bars = [{k: b[k] for k in ("t", "t_end", "beats")} for b in bars_from(beats, downs, duration)]
        if cname == "triad_rule":
            progress("chords", CHORD_RULE)
            t = time.time()
            chords = derive_chords(notes, bars)
            c_info = {"name": "triad_rule", "rule": CHORD_RULE, "derived_from": "detected notes, per bar",
                      "note": "derived by a fixed rule from the model's notes, not a chord model"}
            timing["chords"] = round(time.time() - t, 2)
    timing["total"] = round(time.time() - t_all, 2)

    stages = {"audio": a_info, "detector": d_info, "fingering": {k: v for k, v in f_info.items() if k != "config"}, "beats": b_info,
              "chords": c_info, "bars": bar_info, "arrangement": ar_info}
    return {
        "schema": SCHEMA, "kind": "model_output", "video_id": vid, "title": title or downloaded_title(vid, cfg["audio_dirs"] + [cfg["download_dir"]]) or known_title(vid) or vid,
        "duration": duration, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": src,
        "pipeline": {"version": pipeline_version(stages), "stages": stages, "timing_s": timing},
        "notes": clean_notes, "raw_notes": notes, "beats": beats, "downbeats": downs,
        "bars": bars, "sections": sections,
        "chords": chords,
        "arrangement": ({k: v for k, v in arr["info"].items()} if arr else None),
        "full_spans": None, "sparse": False, "pitch_from_detector": True,
        "meta": {"capo": 0, "tuning": "standard", "fingering_config": f_info.get("config")},
    }


# --------------------------------------------------------------------------- output checks
REQUIRED = {"schema": str, "kind": str, "video_id": str, "title": str, "duration": (int, float), "source": dict,
            "pipeline": dict, "notes": list, "beats": list, "downbeats": list, "bars": list, "chords": list}


def validate(tx: dict) -> list[str]:
    """Problems with a transcription dict ([] = valid)."""
    errs = []
    for k, typ in REQUIRED.items():
        if not isinstance(tx.get(k), typ):
            errs.append(f"{k}: missing or wrong type")
    if errs:
        return errs
    if tx["schema"] != SCHEMA:
        errs.append("schema: " + str(tx["schema"]))
    if tx["kind"] != "model_output":
        errs.append("kind must be model_output")
    if not ytsource.ID_RE.match(tx["video_id"]) and tx["source"].get("type") == "youtube":
        errs.append("video_id is not a YouTube id")
    st = tx["pipeline"].get("stages", {})
    for s in ("audio", "detector", "fingering", "beats", "chords", "bars", "arrangement"):
        if not isinstance(st.get(s), dict) or not st[s].get("name"):
            errs.append(f"pipeline.stages.{s}.name missing")
    if not str(tx["pipeline"].get("version", "")).startswith("tt-"):
        errs.append("pipeline.version missing")
    for i, n in enumerate(tx["notes"]):
        if not all(k in n for k in ("t", "dur", "pitch", "string", "fret", "confidence")):
            errs.append(f"notes[{i}] lacks a field")
            break
        if n["string"] is not None and (n["string"] not in range(1, 7) or n["fret"] is None or n["fret"] < 0):
            errs.append(f"notes[{i}] bad position")
            break
        if n["string"] is not None:
            from .tab_eval import OPEN_MIDI
            if OPEN_MIDI[n["string"]] + n["fret"] != n["pitch"]:
                errs.append(f"notes[{i}] position does not sound its pitch")
                break
    if any(b2 < b1 for b1, b2 in zip(tx["beats"], tx["beats"][1:])):
        errs.append("beats not sorted")
    for c in tx["chords"]:
        if not (c.get("derived") or c.get("source") in CHORD_MODELS):
            errs.append("chords must be marked derived or name the chord model that made them")
            break
    for key in ("raw_notes",):
        for i, n in enumerate(tx.get(key) or []):
            if n.get("string") is not None:
                from .tab_eval import OPEN_MIDI
                if OPEN_MIDI[n["string"]] + n["fret"] != n["pitch"]:
                    errs.append(f"{key}[{i}] position does not sound its pitch")
                    break
    for i, b in enumerate(tx["bars"]):
        ch = b.get("chord")
        if ch and ch.get("frets") is not None:
            if len(ch["frets"]) != 6 or not all(f is None or (isinstance(f, int) and 0 <= f <= 24) for f in ch["frets"]):
                errs.append(f"bars[{i}].chord.frets malformed")
                break
    for bad in ("lesson_key", "progressions", "tab_file", "segments", "shapes"):
        if bad in tx:
            errs.append(f"{bad}: hand-made content is not allowed in model output")
    return errs


def variant_tag(detector: str) -> str:
    """Transcriptions are kept per note detector: app/transcriptions/<id>.<tag>.json."""
    if detector not in DETECTORS:
        raise KeyError(detector)
    return detector


def out_path(cfg: dict, video_id: str, detector: str | None = None) -> Path:
    return rpath(cfg["out_dir"]) / f"{video_id}.{variant_tag(detector or cfg['detector'])}.json"


def save(tx: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(tx, separators=(",", ":")))
    os.replace(tmp, path)
    return path
