"""Training / evaluation data for the chord model: audio -> CQT features, chord labels per item, backing.

Items
  lesson   GuitarZero2Hero lesson with on-screen chord names (../gta-video/data/screen_labels/<id>.jsonl).
           Names are shapes relative to the capo; the sounding chord = shape + shift, where shift comes from
           the reader's per-segment `tuning` row (chord_shift, fitted on Basic Pitch notes) and is checked here
           against the audio's own CQT chroma per segment (verify_shift). Both names are kept.
  gs       GuitarSet file (CC BY 4.0), first `chord` annotation (the instructed lead-sheet chords); players 00-03
           train, 04 dev, 05 test.
  record   any audio file without labels (evaluation recordings).

Features: mono 16 kHz, constant-Q magnitude, 24 bins per octave from C1 over 7 octaves (168 bins), hop 0.1 s,
stored as float16 under outputs/cache/chords/feat/ (gitignored; never committed). Backing (augmentation) is
synthesized per item from its own sounding-chord timeline, so the harmony of the backing agrees with the label:
drums (from ../gta-listen's listen_aug, imported, not copied), a bass on the chord's bass note, a sustained pad and
a struck keyboard comp on chord tones. Its CQT is stored next to the guitar's and mixed in magnitude at train time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import chord_vocab as cv

ROOT = Path(__file__).resolve().parents[2]
GH = ROOT.parent
SR = 16000
HOP = 1600
FPS = SR / HOP            # 10 frames per second
BPO = 24
NBINS = 168
FMIN = 32.703195662574829  # C1
CACHE = ROOT / "outputs/cache/chords"
SCREEN_DIR = GH / "gta-video/data/screen_labels"
VIDEO_DIR = GH / "gta-video/data/video"
AUDIO_DIRS = [ROOT / "data/audio", GH / "gta-features/data/audio"]
GS_DIR = GH / "gta-features/data/guitarset"
LISTEN_AUG = GH / "gta-listen/src/tutortab/listen_aug.py"


# --------------------------------------------------------------------------- audio + features
def audio_for(vid: str) -> Path | None:
    for d in AUDIO_DIRS:
        for ext in (".m4a", ".webm", ".opus", ".mp3", ".wav"):
            p = d / f"{vid}{ext}"
            if p.is_file() and p.stat().st_size > 0:
                return p
    v = VIDEO_DIR / f"{vid}.mp4"
    if v.is_file():
        out = CACHE / "audio" / f"{vid}.m4a"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.m4a")
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(v), "-vn", "-c:a", "copy", str(tmp)],
                               capture_output=True)
            if r.returncode != 0 or not tmp.exists():      # video-only download: no audio track
                tmp.unlink(missing_ok=True)
                return None
            tmp.rename(out)
        return out
    return None


def decode(path, sr: int = SR) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def cqt(y: np.ndarray) -> np.ndarray:
    """(T, 168) float32 CQT magnitude, frame i centred at i / FPS seconds."""
    import librosa
    C = np.abs(librosa.cqt(y.astype(np.float32), sr=SR, hop_length=HOP, fmin=FMIN, n_bins=NBINS, bins_per_octave=BPO))
    return C.T.astype(np.float32)


def feat_path(key: str, variant: str = "") -> Path:
    return CACHE / "feat" / (f"{key}.npy" if not variant else f"{key}.{variant}.npy")


def features(key: str, audio: Path | None = None, y: np.ndarray | None = None) -> np.ndarray:
    p = feat_path(key)
    if p.exists():
        return np.load(p).astype(np.float32)
    if y is None:
        y = decode(audio)
    C = cqt(y)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p.with_suffix(".tmp.npy"), C.astype(np.float16))
    p.with_suffix(".tmp.npy").rename(p)
    return C


CHROMA_GAMMA = 1.0   # chosen on dev (template top-1 on dev lesson/GuitarSet chord spans, results/chroma-level.json)


def chroma(C: np.ndarray, bass: bool = False, gamma: float | None = CHROMA_GAMMA) -> np.ndarray:
    """Fold the CQT (T, 168) into 12 pitch classes (semitone-centred bins, compressed, L2 per frame).
    The CQT is first scaled by its own 99th percentile, so the chroma does not depend on the recording's level
    (the old fixed log1p(1000 C) saturated on loud mastered records: template top-1 on Layla 0.07 vs 0.75).
    gamma=None gives the old fixed compression. bass=True keeps only C1..B2 (the bass register)."""
    if gamma is None:
        L = np.log1p(1000.0 * C)
    else:
        L = np.log1p(gamma * C / (np.percentile(C, 99) + 1e-9))
    T = L.shape[0]
    hi = 48 if bass else NBINS
    lo = 0 if bass else 16          # skip below E1-ish for the treble chroma
    ch = np.zeros((T, 12), np.float32)
    for b in range(lo, hi):
        w = 1.0 if b % 2 == 0 else 0.0
        if w:
            ch[:, (b // 2) % 12] += L[:, b]
    n = np.linalg.norm(ch, axis=1, keepdims=True) + 1e-6
    return ch / n


def template(ch) -> np.ndarray:
    v = np.zeros(12, np.float32)
    for p in cv.pcs(ch):
        v[p] = 1.0
    if ch and ch[0] is not None:
        v[ch[0]] += 0.5
    return v / (np.linalg.norm(v) + 1e-9)


# --------------------------------------------------------------------------- lesson labels
HELD_BEATS = 1.5     # round 5: tab-rule labels count only when held >= 1.5 beats (single-beat labels are riff notes)


def held_spans(j: dict, min_beats: float = HELD_BEATS) -> list:
    """Spans of a tab-rule label file (scripts/tab_chord_labels.py) lasting >= min_beats beats (consecutive equal
    beat labels are already merged); the beat length is the file's mean beat (duration / n_beats)."""
    beat_s = float(j["duration"]) / max(1, int(j.get("n_beats") or 1))
    return [s for s in j["spans"] if s[1] - s[0] >= min_beats * beat_s]


def read_jsonl(p: Path) -> list[dict]:
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def screen_ids() -> list[str]:
    return sorted(p.name[:-6] for p in SCREEN_DIR.glob("*.jsonl"))


def used_ids() -> list[str]:
    """The lessons this model was built from: the screen-label ids present when scripts/chord_build.py ran
    (outputs/cache/chords/inventory.json). Lessons that arrive later are not mixed in."""
    inv = CACHE / "inventory.json"
    if inv.exists():
        return sorted(json.loads(inv.read_text())["screen_label_ids"])
    return screen_ids()


def splits() -> dict:
    sp = json.loads((ROOT / "data/eval/split.json").read_text())
    return {v: k for k in ("test", "dev", "train") for v in sp[k]}


def mode_at(rows: list[dict], t: float) -> str:
    for r in rows:
        if r["kind"] == "mode" and r["t"] <= t < r["t_end"]:
            return r["mode"]
    return "unknown"


def verify_shift(C: np.ndarray, spans: list[tuple[float, float, tuple]], candidates=range(-3, 9)) -> dict:
    """Per-segment transposition check from the audio's CQT chroma: for each candidate shift s, the mean cosine
    between each chord span's mean chroma and the template of (written chord + s). Returns {best, scores, margin}."""
    ch = chroma(C)
    means = []
    for a, b, wr in spans:
        i0, i1 = int(a * FPS), max(int(a * FPS) + 1, int(b * FPS))
        if i0 >= len(ch):
            continue
        m = ch[i0:i1].mean(0)
        means.append((m / (np.linalg.norm(m) + 1e-9), wr))
    if not means:
        return {"best": None, "scores": {}, "margin": 0.0, "n": 0}
    scores = {s: float(np.mean([m @ template(cv.transpose(wr, s)) for m, wr in means])) for s in candidates}
    order = sorted(scores, key=lambda s: -scores[s])
    return {"best": order[0], "scores": {k: round(v, 4) for k, v in scores.items()},
            "margin": round(scores[order[0]] - scores[order[1]], 4), "n": len(means)}


def lesson_labels(vid: str, C: np.ndarray, rows: list[dict] | None = None) -> dict:
    """Chord spans of one lesson in sounding pitch, plus N spans (talk, no guitar events) and shapes.

    Shift policy per tuning segment (two independent estimates: the reader's chord_shift, fitted on Basic Pitch
    notes, or the spoken capo when it has none; and the CQT chroma check here):
      agree                              -> keep that shift;
      chroma better by < 0.03 (cosine)   -> keep the reader's shift if its own score is >= 0.5, else drop;
      chroma clearly better              -> use the chroma shift if its score is >= 0.5, else drop.
    Every decision is recorded per segment."""
    rows = rows if rows is not None else read_jsonl(SCREEN_DIR / f"{vid}.jsonl")
    tunings = [r for r in rows if r["kind"] == "tuning"]
    chords = [r for r in rows if r["kind"] == "chord" and r.get("valid", True)]
    segs = []
    for tu in tunings or [{"t": 0.0, "t_end": 1e9, "mode": "unknown", "chord_shift": None, "speech_capo": 0}]:
        sp = []
        for c in chords:
            mid = 0.5 * (c["t"] + c["t_end"])
            if tu["t"] <= mid < tu["t_end"]:
                p = cv.parse_name(c["name"])
                if p is not None and p[0] is not None:
                    sp.append((c["t"], c["t_end"], p, c["name"]))
        if not sp:
            continue
        chk = verify_shift(C, [(a, b, p) for a, b, p, _ in sp])
        reader = tu.get("chord_shift")
        if reader is None:
            reader = tu.get("speech_capo") or 0
            src = "speech_capo"
        else:
            src = "reader"
        sc = chk["scores"]
        if chk["best"] is None:
            continue
        if chk["best"] == reader:
            shift, how, ok = reader, f"{src}, chroma agrees", True
        elif sc.get(chk["best"], 0) - sc.get(reader, -1) < 0.03:
            shift, how = reader, f"{src}, chroma not clearly better"
            ok = sc.get(reader, 0) >= 0.5
        else:
            shift, how = chk["best"], f"chroma check overrides {src}={reader}"
            ok = sc.get(shift, 0) >= 0.5
        segs.append({"t": tu["t"], "t_end": tu["t_end"], "mode": tu.get("mode"), "reader_shift": tu.get("chord_shift"),
                     "speech_capo": tu.get("speech_capo"), "chroma_best": chk["best"], "chroma_margin": chk["margin"],
                     "score_used": round(sc.get(shift, 0), 4), "shift": shift, "how": how, "kept": ok, "n_spans": len(sp),
                     "spans": sp})
    spans = []
    for s in segs:
        if not s["kept"]:
            continue
        for a, b, p, name in s["spans"]:
            snd = cv.transpose(p, s["shift"])
            spans.append({"t": a, "t_end": b, "chord": snd, "shape_name": name, "shift": s["shift"], "mode": mode_at(rows, a)})
    # N: inside the lesson, >= 3 s away from any guitar-related event
    ev_t = sorted([r["t"] for r in rows if r["kind"] in ("chord", "tab_note", "shape", "strum", "cue")] +
                  [r["t_end"] for r in rows if r["kind"] in ("chord", "shape", "cue") and "t_end" in r])
    dur = len(C) / FPS
    nspans = []
    prev = 0.0
    for t in ev_t + [dur]:
        if t - prev > 8.0:
            nspans.append((prev + 3.0, t - 3.0))
        prev = max(prev, t)
    shapes = [r for r in rows if r["kind"] == "shape"]
    return {"id": vid, "kind": "lesson", "duration": dur, "spans": spans, "n_spans": nspans,
            "segments": [{k: v for k, v in s.items() if k != "spans"} for s in segs], "shapes": shapes}


# --------------------------------------------------------------------------- GuitarSet
def gs_files() -> list[Path]:
    return sorted((GS_DIR / "annotation").glob("*.jams"))


def gs_split(name: str) -> str:
    p = int(name[:2])
    return "train" if p <= 3 else "dev" if p == 4 else "test"


def gs_labels(jams: Path) -> dict:
    d = json.loads(jams.read_text())
    ch = [a for a in d["annotations"] if a["namespace"] == "chord"]
    spans = []
    for o in ch[0]["data"]:
        p = cv.parse_harte(o["value"])
        if p is None:
            continue
        spans.append({"t": float(o["time"]), "t_end": float(o["time"]) + float(o["duration"]), "chord": p,
                      "shape_name": None, "shift": 0, "mode": "comp" if "_comp" in jams.name else "solo"})
    beats = []
    for a in d["annotations"]:
        if a["namespace"] == "beat_position":
            beats = [(float(o["time"]), int(o["value"]["position"]), int(o["value"]["num_beats"])) for o in a["data"]]
    return {"id": "gs_" + jams.stem, "kind": "gs", "file": jams.stem, "spans": spans, "n_spans": [], "beats": beats,
            "duration": float(d["file_metadata"]["duration"]), "split": gs_split(jams.name),
            "mode": "comp" if "_comp" in jams.name else "solo"}


def gs_audio(stem: str) -> Path:
    return GS_DIR / "audio_mono-mic" / f"{stem}_mic.wav"


# --------------------------------------------------------------------------- backing synthesis (augmentation)
_AUG = None


def listen_aug():
    """../gta-listen's listen_aug module (drums, EQ, reverb), loaded by path; nothing is copied."""
    global _AUG
    if _AUG is None:
        spec = importlib.util.spec_from_file_location("tutortab_listen_aug", LISTEN_AUG)
        _AUG = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_AUG)
    return _AUG


def _hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


def _tone(f, L, rng, n_harm=6, decay=None, attack=0.01):
    tt = np.arange(L) / SR
    env = np.minimum(1.0, tt / max(attack, 1e-3))
    if decay:
        env = env * np.exp(-tt / decay)
    env = env * np.clip((L / SR - tt) / 0.05, 0, 1)
    tilt = rng.uniform(1.0, 2.2)
    ph = 2 * np.pi * f * tt
    return env * sum(np.sin(h * ph) / h ** tilt for h in range(1, n_harm + 1))


def synth_backing(duration: float, spans: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Band backing that follows the item's sounding chords: drums throughout (tempo 70-150 bpm), bass on the chord's
    bass note (root unless slash) per beat with occasional fifths, a sustained pad and/or a struck keyboard on chord
    tones. Parts and levels are random per call. Returns (waveform at 16 kHz, what was synthesized)."""
    aug = listen_aug()
    n = int(duration * SR) + 1
    bpm = float(rng.uniform(70, 150))
    step = 60.0 / bpm
    use = {"drums": rng.random() < 0.85, "bass": rng.random() < 0.9, "pad": rng.random() < 0.6, "keys": rng.random() < 0.5}
    if not (use["pad"] or use["keys"] or use["bass"]):
        use["bass"] = True
    parts = []
    if use["drums"]:
        parts.append(("drums", aug.drums(n, rng)))
    bass = np.zeros(n)
    pad = np.zeros(n)
    keys = np.zeros(n)
    for s in spans:
        ch = s["chord"]
        if ch[0] is None:
            continue
        a, b = s["t"], s["t_end"]
        bp = ch[2] if ch[2] is not None else ch[0]
        bm = 28 + (bp - 4) % 12          # E1..D#2
        tones = sorted(cv.pcs(ch))
        if use["bass"]:
            t = a
            k = 0
            while t < b - 0.05:
                d = min(step * rng.choice([1, 1, 2]), b - t)
                m = bm + (7 if (k % 4 == 2 and rng.random() < 0.3) else 0)
                i0 = int(t * SR)
                L = min(int(d * SR), n - i0)
                if L > 0:
                    bass[i0:i0 + L] += _tone(_hz(m), L, rng, n_harm=5, decay=rng.uniform(0.3, 1.5), attack=0.005)
                t += d
                k += 1
        if use["pad"]:
            i0 = int(a * SR)
            L = min(int((b - a) * SR), n - i0)
            if L > 0:
                base = int(rng.integers(52, 62))
                for p in tones:
                    m = base + (p - base) % 12
                    pad[i0:i0 + L] += _tone(_hz(m), L, rng, n_harm=5, attack=rng.uniform(0.05, 0.3)) * 0.6
        if use["keys"]:
            t = a
            base = int(rng.integers(55, 67))
            while t < b - 0.05:
                d = min(step * rng.choice([1, 2]), b - t)
                i0 = int(t * SR)
                L = min(int(d * SR), n - i0)
                if L > 0:
                    for p in tones:
                        m = base + (p - base) % 12
                        keys[i0:i0 + L] += _tone(_hz(m), L, rng, n_harm=4, decay=rng.uniform(0.2, 0.8), attack=0.003) * 0.5
                t += d
    for name, z in (("bass", bass), ("pad", pad), ("keys", keys)):
        if use[name] and np.any(z):
            parts.append((name, z))
    y = np.zeros(n)
    levels = {}
    for name, z in parts:
        g = 10 ** (rng.uniform(-8, 0) / 20)
        y += z / (np.std(z) + 1e-9) * g
        levels[name] = round(float(20 * np.log10(g)), 1)
    if rng.random() < 0.5:
        y = aug.reverb(y.astype(np.float32), rng)
    return np.asarray(y, np.float32), {"bpm": round(bpm, 1), "parts": levels}


def item_seed(key: str, variant: int) -> int:
    return int(hashlib.sha256(f"{key}:{variant}".encode()).hexdigest()[:8], 16)
