"""Full-band proxy ("band mix"): real guitar recordings with exact note labels mixed with real backing stems.

Backing = drums + bass + vocals + piano stems of separated original recordings (the guitar and "other" stems are
left out: "other" carries residual guitar). Backing sources are listed in a JSON file (`SOURCES_V1`), one entry per
recording:

    {"id": ..., "side": "train" | "dev", "dir": <folder with drums.wav, bass.wav, vocals.wav, piano.wav>}
    {"id": ..., "side": ..., "residual": {"mix": <audio>, "minus": [<guitar.wav>, <other.wav>]}}

The second form builds the backing as mix - guitar - other from a recording whose 6-stem separation kept only the
guitar and other stems. A folder of separated stems can be dropped in without code changes (`stem_root_sources`):
<root>/<id>/{drums,bass,vocals,piano}.wav (any subset) plus <root>/sides.json {id: "train" | "dev"}.
Test-side recordings and Layla (Q_L-0Ryhmic) must never appear in a source list; `check_sources` refuses them.

Prepared backing is cached at 16 kHz mono float16 under outputs/cache/bandmix/backing/<id>/ (gitignored) with a meta
file: duration, per-stem active RMS, beat times and tempo (librosa beat tracker on drums + bass; madmom is not used).

Mixing (`mix_guitar`): backing gain is set so that the guitar's active RMS is `level_db` above the backing's active
RMS (active = 50 ms frames within 35 dB of the loudest frame), then a light shared bus: a short room (exponential
noise IR, T60 0.25-0.5 s, wet 12-22%) and a gentle RMS compressor (ratio 1.5-2.5, threshold 12-20 dB below peak),
then peak normalisation to 0.9. Labels are unchanged (the guitar is not moved or stretched); the backing may be time
stretched (phase vocoder, pitch kept) to match a target tempo and placed so one of its beats falls on a target beat.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import signal

SR = 16000
STEMS = ("drums", "bass", "vocals", "piano")
ROOT = Path(__file__).resolve().parents[2]
GH = ROOT.parent
SOURCES_V1 = ROOT / "data/bandmix/backing_sources_v1.json"
CACHE = ROOT / "outputs/cache/bandmix"
FORBIDDEN = {"Q_L-0Ryhmic"}          # Layla Unplugged: test item, never opened
FRAME = 800                          # 50 ms at 16 kHz (active-RMS frames)


# --------------------------------------------------------------------------- sources
def expand(p: str) -> Path:
    return Path(os.path.expanduser(p.replace("{GH}", str(GH))))


def load_sources(path: Path | str = SOURCES_V1) -> list[dict]:
    d = json.loads(Path(path).read_text())
    return [s for s in d["sources"] if not s.get("skip")]


def stem_root_sources(root: Path | str) -> list[dict]:
    """Drop-in folder of separated stems: <root>/<id>/<stem>.wav + <root>/sides.json {id: side}."""
    root = Path(root)
    sides = json.loads((root / "sides.json").read_text())
    return [{"id": k, "side": v, "dir": str(root / k)} for k, v in sorted(sides.items()) if (root / k).is_dir()]


def resolve_sources(spec) -> list[dict]:
    """spec: a source-list JSON, a drop-in stem folder, or a list / comma-separated string of either."""
    if isinstance(spec, str):
        spec = [x for x in spec.split(",") if x]
    out = []
    for x in spec:
        p = expand(str(x))
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists() or (p.is_dir() and not (p / "sides.json").exists()):
            continue                      # optional source not present (e.g. MUSDB before its download)
        out += stem_root_sources(p) if p.is_dir() else load_sources(p)
    return out


def check_sources(sources: list[dict], test_ids: set[str] = frozenset()) -> None:
    for s in sources:
        assert s["id"] not in FORBIDDEN and s["id"] not in test_ids, f"forbidden backing source {s['id']}"
        assert s["side"] in ("train", "dev"), s


def decode(p: Path) -> np.ndarray:
    import subprocess
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32).copy()


def active_rms(x: np.ndarray, floor_db: float = 35.0) -> float:
    """RMS over 50 ms frames within floor_db of the loudest frame (0 for silence)."""
    n = len(x) // FRAME
    if n == 0:
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    e = np.mean(x[: n * FRAME].astype(np.float64).reshape(n, FRAME) ** 2, axis=1)
    if e.max() <= 0:
        return 0.0
    keep = e >= e.max() * 10 ** (-floor_db / 10)
    return float(np.sqrt(e[keep].mean()))


def beats_of(x: np.ndarray) -> tuple[float, np.ndarray]:
    import librosa
    tempo, fr = librosa.beat.beat_track(y=x.astype(np.float32), sr=SR, hop_length=256, units="frames")
    t = librosa.frames_to_time(fr, sr=SR, hop_length=256)
    return float(np.atleast_1d(tempo)[0]), t


def prep_source(s: dict, cache: Path = CACHE) -> dict:
    """Decode a source's stems to the cache (once) and write its meta. Returns the meta."""
    d = cache / "backing" / s["id"]
    mf = d / "meta.json"
    if mf.exists():
        return json.loads(mf.read_text())
    d.mkdir(parents=True, exist_ok=True)
    stems = {}
    if "residual" in s:
        mix = decode(expand(s["residual"]["mix"]))
        sub = [decode(expand(p)) for p in s["residual"]["minus"]]
        n = min([len(mix)] + [len(z) for z in sub])
        res = mix[:n] - sum(z[:n] for z in sub)
        stems["residual"] = res
        extra = {"residual_to_mix_db": round(20 * np.log10(active_rms(res) / (active_rms(mix[:n]) + 1e-12)), 2)}
    else:
        for st in STEMS:
            p = expand(s["dir"]) / f"{st}.wav"
            if p.exists():
                stems[st] = decode(p)
        n = min(len(z) for z in stems.values())
        stems = {k: v[:n] for k, v in stems.items()}
        extra = {}
        g = expand(s["dir"]) / "guitar.wav"
        if g.exists():          # the recording's own guitar level (plausibility check only; never mixed in)
            gx = decode(g)[:n]
            extra["own_guitar_rms"] = active_rms(gx)
    tot = sum(stems.values())
    for k, v in stems.items():
        np.save(d / f"{k}.npy", v.astype(np.float16))
    perc = stems.get("drums", 0) + stems.get("bass", 0) if ("drums" in stems or "bass" in stems) else tot
    tempo, bt = beats_of(perc if np.ndim(perc) else tot)
    meta = {"id": s["id"], "side": s["side"], "duration_s": round(n / SR, 3), "stems": sorted(stems),
            "stem_rms": {k: active_rms(v) for k, v in stems.items()}, "rms": active_rms(tot),
            "tempo": round(tempo, 2), "beats": [round(float(t), 4) for t in bt], **extra}
    mf.write_text(json.dumps(meta))
    return meta


class Backing:
    """Cached backing stems of one side (train | dev), memory mapped."""

    def __init__(self, sources: list[dict], side: str, cache: Path = CACHE):
        self.items = []
        for s in sources:
            if s["side"] != side:
                continue
            m = prep_source(s, cache)
            d = cache / "backing" / s["id"]
            self.items.append({"meta": m, "stems": {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in m["stems"]}})
        assert self.items, f"no backing for side {side}"
        self.ids = [it["meta"]["id"] for it in self.items]

    def __len__(self):
        return len(self.items)

    def excerpt(self, k: int, n: int, rng: np.random.Generator, *, start_s: float | None = None,
                stretch: float = 1.0, stem_jitter_db: float = 3.0) -> tuple[np.ndarray, dict]:
        """n samples of backing k (sum of stems, each with a random gain of +-stem_jitter_db), read from start_s
        (random if None, inside the loud part), time-stretched by `stretch` (>1 = faster)."""
        it = self.items[k]
        m = it["meta"]
        L = len(next(iter(it["stems"].values())))
        n_src = int(np.ceil(n * stretch)) + 2048
        if start_s is None:
            start_s = self.loud_start(k, n_src / SR, rng)
        a = int(max(0, min(L - n_src, start_s * SR)))
        gains = {s: float(10 ** (rng.uniform(-stem_jitter_db, stem_jitter_db) / 20)) for s in it["stems"]}
        seg = sum(np.asarray(it["stems"][s][a: a + n_src], np.float32) * g for s, g in gains.items())
        if len(seg) < n_src:                      # short source: loop it
            reps = int(np.ceil(n_src / max(1, len(seg))))
            seg = np.tile(seg, reps)[:n_src]
        if abs(stretch - 1.0) > 1e-3:
            import librosa
            seg = librosa.effects.time_stretch(seg.astype(np.float32), rate=stretch)
        seg = seg[:n]
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)))
        return seg.astype(np.float32), {"backing": m["id"], "start_s": round(a / SR, 3), "stretch": round(stretch, 4),
                                        "stem_gain_db": {s: round(20 * np.log10(g), 2) for s, g in gains.items()}}

    def loud_start(self, k: int, dur_s: float, rng: np.random.Generator, tries: int = 20) -> float:
        """A random start whose excerpt has active RMS within 6 dB of the song's (skips silent intros / breaks)."""
        it = self.items[k]
        m = it["meta"]
        hi = max(0.0, m["duration_s"] - dur_s)
        best, best_r = 0.0, -1.0
        tot = None
        for _ in range(tries):
            s = float(rng.uniform(0, hi)) if hi > 0 else 0.0
            a, b = int(s * SR), int((s + dur_s) * SR)
            tot = sum(np.asarray(z[a:b], np.float32) for z in it["stems"].values())
            r = active_rms(tot)
            if r >= m["rms"] * 0.5:
                return s
            if r > best_r:
                best, best_r = s, r
        return best


# --------------------------------------------------------------------------- tempo / beats
def tempo_ratio(target_bpm: float, src_bpm: float) -> float:
    """Stretch rate taking the backing's tempo to the target, folded by octaves into [0.75, 1.5)."""
    r = target_bpm / max(src_bpm, 1e-6)
    while r < 0.75:
        r *= 2
    while r >= 1.5:
        r /= 2
    return r


def beat_aligned_start(meta: dict, rate: float, target_beat_s: float, dur_s: float, rng: np.random.Generator) -> tuple[float, float]:
    """(source start, output delay) so that a random backing beat lands on target_beat_s in the output after a
    time stretch by `rate` (source time s maps to output (s - start) / rate)."""
    bt = np.array(meta["beats"])
    need = dur_s * rate + 1.0
    ok = bt[(bt - target_beat_s * rate >= 0) & (bt + need <= meta["duration_s"])]
    b = float(rng.choice(ok)) if len(ok) else float(bt[0] if len(bt) else 0.0)
    start = b - target_beat_s * rate
    return max(0.0, start), 0.0


# --------------------------------------------------------------------------- bus
def room(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    t60 = float(rng.uniform(0.25, 0.5))
    n = int(t60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / t60)
    b, a = signal.butter(1, 5000 / (SR / 2), "low")
    ir = signal.lfilter(b, a, ir)
    ir[: int(0.008 * SR)] = 0.0                      # 8 ms pre-delay
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    wet = signal.fftconvolve(x, ir)[: len(x)]
    w = float(rng.uniform(0.12, 0.22))
    y = (1 - w) * x + w * wet * (np.std(x) / (np.std(wet) + 1e-9))
    return y.astype(np.float32), {"t60": round(t60, 3), "wet": round(w, 3)}


def bus_compress(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    pk = np.max(np.abs(x)) + 1e-9
    thr_db, ratio = float(rng.uniform(-20, -12)), float(rng.uniform(1.5, 2.5))
    thr = pk * 10 ** (thr_db / 20)
    env = np.sqrt(signal.lfilter([0.01], [1, -0.99], x.astype(np.float64) ** 2) + 1e-12)
    g = np.where(env > thr, (thr * (env / thr) ** (1 / ratio)) / env, 1.0)
    g = signal.lfilter([0.02], [1, -0.98], g)
    return (x * g).astype(np.float32), {"thr_db": round(thr_db, 2), "ratio": round(ratio, 2)}


def apply_bus(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    y, r1 = room(x, rng)
    y, r2 = bus_compress(y, rng)
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return y.astype(np.float32), {"room": r1, "comp": r2}


def mix_guitar(guitar: np.ndarray, backing: np.ndarray | None, level_db: float | None, rng: np.random.Generator,
               guitar_rms: float | None = None) -> tuple[np.ndarray, dict]:
    """guitar + backing scaled so guitar active RMS - backing active RMS = level_db (dB), then the bus.
    backing None or level_db None: the guitar alone through the same bus ("solo_bus")."""
    g = guitar.astype(np.float32)
    rec = {}
    if backing is not None and level_db is not None:
        gr = guitar_rms if guitar_rms is not None else active_rms(g)
        br = active_rms(backing) + 1e-9
        k = gr / br * 10 ** (-level_db / 20)
        g = g + backing[: len(g)] * k
        rec["level_db"] = level_db
        rec["backing_gain"] = round(float(k), 5)
    y, rb = apply_bus(g, rng)
    rec["bus"] = rb
    return y, rec


# --------------------------------------------------------------------------- statistics (plausibility check)
BANDS = ((30, 200), (200, 800), (800, 3000), (3000, 7900))
GUITAR_BAND = (80, 5000)


def band_shares(x: np.ndarray) -> list[float]:
    f, P = signal.welch(x.astype(np.float64), SR, nperseg=4096)
    tot = P[(f >= BANDS[0][0]) & (f < BANDS[-1][1])].sum() + 1e-20
    return [round(float(P[(f >= a) & (f < b)].sum() / tot), 4) for a, b in BANDS]


def band_energy(x: np.ndarray, band=GUITAR_BAND) -> float:
    f, P = signal.welch(x.astype(np.float64), SR, nperseg=4096)
    return float(P[(f >= band[0]) & (f < band[1])].sum())
