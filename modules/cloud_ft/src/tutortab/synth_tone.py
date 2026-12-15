"""Tone, space and mix chain for synthetic guitar (16 kHz, numpy/scipy; nothing downloaded).

Instrument tone (`tone_chain`):
- acoustic / nylon: synthetic body = modal resonator bank (air mode 85-125 Hz, top-plate modes 170-260 and
  300-520 Hz, 12-30 higher modes with rising damping), mixed with the direct string signal; microphone colouring
  (random peaking EQ, distance low-pass).
- electric: pickup resonance (2nd-order resonant low-pass, 2-5.5 kHz), then one amp voicing:
  clean (0-8 dB drive, soft tanh), crunch (12-26 dB, asymmetric clip after a pre-emphasis), high-gain (two clipping
  stages, 26-46 dB, tight pre-high-pass and mid scoop), each clipped at 2x oversampling; cabinet = synthetic
  speaker response (high-pass 70-130 Hz, 4th-order low-pass 3.2-6 kHz, 2-4 resonant peaks / dips, a short comb from
  the cab back wall), or direct injection (no cab) for some clean takes.
- shared: compression (feed-forward RMS), random EQ, synthetic room (sparse early reflections + two-band
  exponentially decaying noise tail, RT60 0.15-1.6 s, pre-delay), noise floor (pink-ish noise -72..-38 dB re the
  signal, mains hum on some electric takes), output gain.
Mixes (`mix_bed`): solo; talking-voice bed (local speech recordings already used by the detector's augmentation,
or a formant-synthesised babble voice); synthetic backing (kick / snare / hats on the score's own beat grid and a
bass line following the lowest guitar note of each beat); real backing = htdemucs "other" stems of train-side
lessons that exist on disk (`REAL_BACKING_IDS`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import signal

SR = 16000


def _db(x):
    return 10 ** (x / 20)


def _norm(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def peak_filter(f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / SR
    al = math.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * math.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * math.cos(w), 1 - al / A])
    return b / a[0], a / a[0]


def resonant_lowpass(fc, q):
    w = 2 * math.pi * min(fc, 0.45 * SR) / SR
    al = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
    a = np.array([1 + al, -2 * c, 1 - al])
    return b / a[0], a / a[0]


# --------------------------------------------------------------------------- acoustic body
def body_ir(rng: np.random.Generator, kind: str = "acoustic", length_s: float = 0.35) -> np.ndarray:
    n = int(length_s * SR)
    t = np.arange(n) / SR
    # v2 (after the realism check: v1 was ~11 dB too strong below 110 Hz and 7-15 dB too weak above 2 kHz)
    modes = [(rng.uniform(85, 125), rng.uniform(8, 20), rng.uniform(0.3, 0.6)),
             (rng.uniform(170, 260), rng.uniform(12, 30), rng.uniform(0.6, 1.0)),
             (rng.uniform(300, 520), rng.uniform(10, 25), rng.uniform(0.3, 0.7))]
    for _ in range(int(rng.integers(15, 35))):
        f = float(np.exp(rng.uniform(np.log(500), np.log(7000))))
        modes.append((f, rng.uniform(15, 60), rng.uniform(0.1, 0.4) * (f / 500) ** 0.2))
    ir = np.zeros(n)
    for f, q, a in modes:
        ir += a * np.exp(-math.pi * f * t / q) * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi))
    ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-9)
    direct = np.zeros(n)
    direct[0] = 1.0
    mix = rng.uniform(0.25, 0.6) if kind != "nylon" else rng.uniform(0.4, 0.75)
    return (1 - mix) * direct + mix * ir * 2.0


def acoustic_tone(x, rng, kind="acoustic"):
    y = signal.fftconvolve(x, body_ir(rng, kind))[: len(x)]
    for _ in range(int(rng.integers(1, 3))):            # microphone / placement colouring
        b, a = peak_filter(float(np.exp(rng.uniform(np.log(150), np.log(5000)))), rng.uniform(-6, 6), rng.uniform(0.7, 2.5))
        y = signal.lfilter(b, a, y)
    b, a = signal.butter(1, 120 / (SR / 2), "high")            # microphone / room low cut
    y = signal.lfilter(b, a, y)
    b, a = signal.butter(2, float(rng.uniform(6000, 7800)) / (SR / 2), "low")
    return signal.lfilter(b, a, y)


# --------------------------------------------------------------------------- electric
def _clip_os(z, kind, asym=0.0):
    """Waveshaper at 2x oversampling."""
    u = signal.resample_poly(z, 2, 1)
    if kind == "soft":
        v = np.tanh(u + asym) - math.tanh(asym)
    else:
        v = np.where(u > 0, np.tanh(u), np.tanh(0.6 * u) / 0.6 * 0.85)
    return signal.resample_poly(v, 1, 2)[: len(z)]


def cab_filter(y, rng):
    b, a = signal.butter(2, float(rng.uniform(70, 130)) / (SR / 2), "high")
    y = signal.lfilter(b, a, y)
    b, a = signal.butter(4, float(rng.uniform(3200, 6000)) / (SR / 2), "low")
    y = signal.lfilter(b, a, y)
    for _ in range(int(rng.integers(2, 5))):
        b, a = peak_filter(float(np.exp(rng.uniform(np.log(100), np.log(3500)))), rng.uniform(-8, 7), rng.uniform(1, 5))
        y = signal.lfilter(b, a, y)
    d = int(rng.uniform(0.4, 2.5) * SR / 1000)            # back-wall reflection
    y[d:] = y[d:] + rng.uniform(-0.4, 0.4) * y[:-d]
    return y


def electric_tone(x, rng, amp: str | None = None):
    amp = amp or str(rng.choice(["clean", "crunch", "highgain"], p=[0.45, 0.3, 0.25]))
    b, a = resonant_lowpass(float(rng.uniform(2000, 5500)), float(rng.uniform(0.8, 3.0)))
    y = signal.lfilter(b, a, x)
    y = _norm(y) * 0.25
    if amp == "clean":
        y = _clip_os(y * _db(rng.uniform(0, 8)), "soft", rng.uniform(0, 0.2))
        if rng.random() < 0.7:
            y = cab_filter(y, rng)
    elif amp == "crunch":
        b, a = signal.butter(1, float(rng.uniform(250, 700)) / (SR / 2), "high")
        y = y + rng.uniform(0.5, 2.0) * signal.lfilter(b, a, y)
        y = _clip_os(y * _db(rng.uniform(12, 26)), "asym" if rng.random() < 0.5 else "soft", rng.uniform(0, 0.3))
        y = cab_filter(y, rng)
    else:
        b, a = signal.butter(2, float(rng.uniform(400, 900)) / (SR / 2), "high")
        y = signal.lfilter(b, a, y)
        y = _clip_os(y * _db(rng.uniform(14, 26)), "soft", rng.uniform(0, 0.2))
        b, a = peak_filter(float(rng.uniform(500, 900)), rng.uniform(-9, -3), 0.8)          # mid scoop
        y = signal.lfilter(b, a, y)
        y = _clip_os(_norm(y) * _db(rng.uniform(10, 20)), "soft", rng.uniform(0, 0.2))
        y = cab_filter(y, rng)
    return y, amp


# --------------------------------------------------------------------------- shared processing
def compress(x, rng):
    pk = np.max(np.abs(x)) + 1e-9
    thr = pk * _db(rng.uniform(-30, -10))
    ratio = rng.uniform(2, 8)
    env = np.sqrt(signal.lfilter([0.02], [1, -0.98], x.astype(np.float64) ** 2) + 1e-12)
    g = np.where(env > thr, (thr * (env / thr) ** (1 / ratio)) / env, 1.0)
    g = signal.lfilter([0.05], [1, -0.95], g)
    return x * g


def random_eq(x, rng):
    y = x
    for _ in range(int(rng.integers(1, 4))):
        b, a = peak_filter(float(np.exp(rng.uniform(np.log(80), np.log(6000)))), rng.uniform(-10, 10), rng.uniform(0.5, 3.0))
        y = signal.lfilter(b, a, y)
    return y


def room(x, rng):
    t60 = rng.uniform(0.15, 1.6)
    n = int(min(2.0, t60 * 1.2) * SR)
    t = np.arange(n) / SR
    lo = signal.lfilter(*signal.butter(1, 1500 / (SR / 2), "low"), rng.standard_normal(n)) * np.exp(-6.9 * t / t60)
    hi = signal.lfilter(*signal.butter(1, 1500 / (SR / 2), "high"), rng.standard_normal(n)) * np.exp(-6.9 * t / (t60 * rng.uniform(0.4, 0.8)))
    ir = lo + hi
    pre = int(rng.uniform(0.003, 0.03) * SR)
    ir = np.concatenate([np.zeros(pre), ir])[:n]
    for _ in range(int(rng.integers(5, 12))):              # early reflections
        k = int(rng.uniform(0.004, 0.045) * SR)
        if k < n:
            ir[k] += rng.uniform(-1, 1) * 3.0
    ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-9)
    wet = signal.fftconvolve(x, ir)[: len(x)]
    mix = rng.uniform(0.08, 0.45)
    return (1 - mix) * x + mix * wet * (np.std(x) / (np.std(wet) + 1e-9))


def noise_floor(x, rng, electric=False):
    n = len(x)
    w = rng.standard_normal(n)
    F = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    F[1:] /= f[1:] ** (rng.uniform(0.3, 1.2) / 2)
    F[0] = 0
    z = np.fft.irfft(F, n)
    y = x + _norm(z) * np.sqrt(np.mean(x ** 2)) * _db(rng.uniform(-72, -38))
    if electric and rng.random() < 0.3:
        mains = 50 if rng.random() < 0.5 else 60
        tt = np.arange(n) / SR
        hum = sum(np.sin(2 * math.pi * mains * k * tt + rng.uniform(0, 6.3)) / k for k in range(1, 8))
        y = y + _norm(hum) * np.sqrt(np.mean(x ** 2)) * _db(rng.uniform(-60, -36))
    return y


def tone_chain(dry: np.ndarray, kind: str, rng: np.random.Generator, enabled: bool = True) -> tuple[np.ndarray, dict]:
    """Instrument tone + space for a dry string render. enabled=False (ablation): only a DC high-pass."""
    b, a = signal.butter(1, 30 / (SR / 2), "high")
    x = signal.lfilter(b, a, dry.astype(np.float64))
    rec = {"tone": "none"}
    if not enabled:
        return x.astype(np.float32), rec
    if kind == "electric":
        x, amp = electric_tone(x, rng)
        rec["tone"] = f"electric_{amp}"
    else:
        x = acoustic_tone(x, rng, kind)
        rec["tone"] = kind
    if rng.random() < 0.35:
        x = compress(x, rng); rec["comp"] = True
    if rng.random() < 0.5:
        x = random_eq(x, rng); rec["eq"] = True
    if rng.random() < 0.6:
        x = room(x, rng); rec["room"] = True
    x = noise_floor(x, rng, electric=kind == "electric")
    return x.astype(np.float32), rec


# --------------------------------------------------------------------------- mixes
def babble(n, rng):
    """Formant-synthesised talking voice: glottal pulses (F0 85-230 Hz with an intonation contour), 3 formants
    re-drawn per syllable, syllabic amplitude envelope, pauses and fricative noise."""
    y = np.zeros(n)
    f0 = rng.uniform(85, 230)
    t = 0
    while t < n:
        L = int(rng.uniform(0.08, 0.3) * SR)
        L = min(L, n - t)
        if rng.random() < 0.15:                             # pause
            t += int(rng.uniform(0.1, 0.5) * SR)
            continue
        tt = np.arange(L) / SR
        f = f0 * (1 + 0.1 * np.sin(2 * math.pi * rng.uniform(0.5, 2) * tt + rng.uniform(0, 6)))
        ph = np.cumsum(f) / SR
        src = (np.mod(ph, 1.0) < 0.4).astype(float) * np.sin(np.pi * np.mod(ph, 1.0) / 0.4) ** 2
        src = np.diff(src, prepend=0)
        if rng.random() < 0.25:
            src = rng.standard_normal(L) * 0.3               # unvoiced
        seg = np.zeros(L)
        for fc, bw in ((rng.uniform(300, 900), 80), (rng.uniform(900, 2400), 120), (rng.uniform(2300, 3400), 180)):
            r = math.exp(-math.pi * bw / SR)
            th = 2 * math.pi * fc / SR
            seg += signal.lfilter([1 - r], [1, -2 * r * math.cos(th), r * r], src)
        env = np.sin(np.pi * np.linspace(0, 1, L)) ** rng.uniform(0.5, 2)
        y[t:t + L] += seg * env
        t += L
    return y


GH = Path(__file__).resolve().parents[3]
SPEECH = [Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-am_michael.wav",
          Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-am_adam.wav",
          Path.home() / "Documents/GitHub/SortingChest/marketing/voiceover-bm_george.wav",
          Path.home() / "Documents/GitHub/guitar-player/backend/cache/kseSoguuiCs/vocals.wav",
          Path.home() / "Documents/GitHub/guitar-player/backend/cache/Man4Xw8Xypo/vocals.wav"]
STEM_DIRS = [GH / "gta-listen/outputs/cache/listening/stems/htdemucs_6s/other",
             GH / "gta-arrange/outputs/cache/chords/stems/htdemucs_6s/other"]


def drum_kit(n, beats, rng):
    y = np.zeros(n)
    sub = int(rng.choice([1, 2, 2, 4]))
    for bi in range(len(beats) - 1):
        for k in range(sub):
            t = beats[bi] + k * (beats[bi + 1] - beats[bi]) / sub
            s = int(t * SR)
            if s < 0 or s >= n:
                continue
            L = min(n - s, int(0.35 * SR))
            tt = np.arange(L) / SR
            if k == 0 and bi % 2 == 0 or rng.random() < 0.05:
                f = rng.uniform(45, 60) + 100 * np.exp(-tt / 0.03)
                y[s:s + L] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.15) * rng.uniform(0.6, 1.0)
            if k == 0 and bi % 2 == 1:
                nz = signal.lfilter(*signal.butter(2, [900 / (SR / 2), 6000 / (SR / 2)], "band"), rng.standard_normal(L))
                y[s:s + L] += (nz * 2 + 0.5 * np.sin(2 * np.pi * rng.uniform(160, 240) * tt)) * np.exp(-tt / rng.uniform(0.05, 0.15))
            Lh = min(L, int(0.08 * SR))
            hh = signal.lfilter(*signal.butter(2, 6000 / (SR / 2), "high"), rng.standard_normal(Lh))
            y[s:s + Lh] += hh * np.exp(-np.arange(Lh) / SR / 0.02) * rng.uniform(0.1, 0.4)
    return y


def bass_line(n, beats, notes, rng):
    """One bass note per beat: the lowest guitar pitch sounding in that beat, one or two octaves down."""
    y = np.zeros(n)
    for bi in range(len(beats) - 1):
        a, b = beats[bi], beats[bi + 1]
        ps = [x["pitch"] for x in notes if a - 0.05 <= x["t"] < b]
        if not ps:
            continue
        m = min(ps) - 12
        while m > 52:
            m -= 12
        s, L = int(a * SR), int((b - a) * SR * rng.uniform(0.6, 1.0))
        if s < 0 or s >= n:
            continue
        L = min(L, n - s)
        tt = np.arange(L) / SR
        f = 440 * 2 ** ((m - 69) / 12)
        w = np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(4 * np.pi * f * tt) + 0.15 * np.sin(6 * np.pi * f * tt)
        y[s:s + L] += w * np.exp(-tt / rng.uniform(0.3, 1.2)) * np.minimum(1, tt / 0.005)
    return signal.lfilter(*signal.butter(2, float(rng.uniform(500, 1500)) / (SR / 2), "low"), y)


def beat_grid(notes, n, rng):
    """Beat times: from the score tempo if given, else the median inter-onset interval folded into 0.3-0.8 s."""
    on = np.array(sorted({round(x["t"], 3) for x in notes}))
    ioi = np.diff(on) if len(on) > 2 else np.array([0.5])
    ioi = ioi[ioi > 0.06]
    beat = float(np.median(ioi)) if len(ioi) else 0.5
    while beat < 0.3:
        beat *= 2
    while beat > 0.8:
        beat /= 2
    t0 = float(on[0]) if len(on) else 0.0
    t0 = t0 - math.ceil(t0 / beat) * beat
    return np.arange(t0, n / SR + beat, beat)


class Beds:
    """Loaded once per process: speech recordings and real backing stems (16 kHz)."""

    def __init__(self, real_backing_ids=()):
        self.speech, self.stems = [], []
        self._ids = tuple(real_backing_ids)
        self._loaded = False

    def load(self):
        if self._loaded:
            return self
        from .listen_data import decode
        for p in SPEECH:
            if p.exists():
                try:
                    self.speech.append(decode(p))
                except Exception:  # noqa: BLE001
                    pass
        for v in self._ids:
            for d in STEM_DIRS:
                p = d / f"{v}.wav"
                if p.exists():
                    try:
                        self.stems.append(decode(p))
                    except Exception:  # noqa: BLE001
                        pass
                    break
        self._loaded = True
        return self


def _crop(z, n, rng):
    if len(z) <= n:
        return np.pad(z, (0, n - len(z))).astype(np.float64)
    s = int(rng.integers(0, len(z) - n))
    return z[s:s + n].astype(np.float64)


def mix_bed(guitar: np.ndarray, notes: list[dict], rng: np.random.Generator, beds: Beds | None, mode: str) -> tuple[np.ndarray, dict]:
    """Mix a guitar render with a bed. mode: solo | voice | backing | real_backing."""
    n = len(guitar)
    rec = {"mix": mode}
    if mode == "solo":
        return guitar, rec
    parts = []
    if mode == "voice":
        if beds and beds.speech and rng.random() < 0.6:
            parts.append(_crop(beds.speech[int(rng.integers(len(beds.speech)))], n, rng))
            rec["voice"] = "speech"
        else:
            parts.append(babble(n, rng))
            rec["voice"] = "babble"
        snr = rng.uniform(-6, 12)
    elif mode == "backing":
        beats = beat_grid(notes, n, rng)
        if rng.random() < 0.85:
            parts.append(_norm(drum_kit(n, beats, rng)) * _db(rng.uniform(-6, 0)))
        if rng.random() < 0.75:
            parts.append(_norm(bass_line(n, beats, notes, rng)) * _db(rng.uniform(-6, 0)))
        if not parts:
            parts.append(drum_kit(n, beats, rng))
        snr = rng.uniform(-3, 12)
    elif mode == "real_backing":
        if not (beds and beds.stems):
            return mix_bed(guitar, notes, rng, beds, "backing")
        parts.append(_crop(beds.stems[int(rng.integers(len(beds.stems)))], n, rng))
        snr = rng.uniform(-3, 12)
    else:
        raise ValueError(mode)
    bed = np.sum([_norm(p) for p in parts], axis=0)
    gs = np.sqrt(np.mean(guitar.astype(np.float64) ** 2)) + 1e-9
    y = guitar + _norm(bed) * gs * _db(-snr)
    rec["snr_db"] = round(float(snr), 1)
    return y.astype(np.float32), rec
