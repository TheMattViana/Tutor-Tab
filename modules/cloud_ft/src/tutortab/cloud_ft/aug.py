"""Copy of tutortab/listen_aug.py (claude/band-mix 6638d42) plus the band-mix bus of tutortab/bandmix.py, so the
Colab pack needs no repo checkout. Keep in sync by hand if the originals change.

Training-time augmentation for the listening model (numpy/scipy, waveform domain, 16 kHz).

Nothing here is downloaded. Non-guitar backing is synthesized (`synth_backing`): drum-like hits (kick = pitch-swept
sine, snare = band-passed noise burst + tone, hi-hat = high-passed noise), a bass line (MIDI 28-52, saw/sine with a
low-pass and pluck envelope), slow-attack pads (harmonic tones, MIDI 48-79, no sharp onsets), and coloured noise.
Optionally local speech recordings (`speech_files`) are mixed in as "teacher talking". Tone changes: random
peaking/shelving EQ, compression, overdrive-like waveshaping (tanh / asymmetric clip with pre-emphasis), synthetic
reverb (exponentially decaying noise impulse response), gain. Pitch shift +-2 semitones is done by resampling a
crop (so time also scales); `pitch_shift_crop` returns the time factor so labels can be moved.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

SR = 16000


def midi_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


# --------------------------------------------------------------------------- pitch shift
def pitch_shift_crop(x: np.ndarray, start: int, length: int, semitones: float) -> tuple[np.ndarray, float]:
    """Read `length * a` samples from `start` (a = 2**(semitones/12)) and resample them to `length` samples:
    pitch goes up by `semitones`, a source time s (relative to start) lands at s / a. Returns (crop, a)."""
    a = 2.0 ** (semitones / 12.0)
    n_src = int(math.ceil(length * a))
    seg = x[start: start + n_src]
    if len(seg) < n_src:
        seg = np.pad(seg, (0, n_src - len(seg)))
    if abs(a - 1.0) < 1e-6:
        return seg[:length].astype(np.float32), 1.0
    y = signal.resample(seg.astype(np.float64), length)
    return y.astype(np.float32), a


# --------------------------------------------------------------------------- tone
def _biquad_peak(f0, gain_db, q, sr=SR):
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / sr
    al = math.sin(w) / (2 * q)
    b = [1 + al * A, -2 * math.cos(w), 1 - al * A]
    a = [1 + al / A, -2 * math.cos(w), 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]


def random_eq(x, rng: np.random.Generator):
    y = x
    for _ in range(rng.integers(1, 4)):
        f0 = float(np.exp(rng.uniform(np.log(80), np.log(6000))))
        b, a = _biquad_peak(f0, float(rng.uniform(-12, 12)), float(rng.uniform(0.5, 3.0)))
        y = signal.lfilter(b, a, y)
    if rng.random() < 0.5:   # low-pass (dull amp / mic) or high-pass (thin)
        if rng.random() < 0.5:
            b, a = signal.butter(2, float(rng.uniform(2500, 7000)) / (SR / 2), "low")
        else:
            b, a = signal.butter(2, float(rng.uniform(60, 250)) / (SR / 2), "high")
        y = signal.lfilter(b, a, y)
    return y.astype(np.float32)


def compress(x, rng: np.random.Generator):
    """Feed-forward RMS compressor (ratio 2-8, threshold -30..-10 dB re peak, attack 5 ms, release 80 ms)."""
    pk = np.max(np.abs(x)) + 1e-9
    thr = pk * 10 ** (rng.uniform(-30, -10) / 20)
    ratio = rng.uniform(2, 8)
    env = np.sqrt(signal.lfilter([0.02], [1, -0.98], x.astype(np.float64) ** 2) + 1e-12)
    g = np.where(env > thr, (thr * (env / thr) ** (1 / ratio)) / env, 1.0)
    g = signal.lfilter([0.05], [1, -0.95], g)
    return (x * g).astype(np.float32)


def overdrive(x, rng: np.random.Generator):
    """Electric-guitar-like distortion: pre-emphasis, drive gain, tanh or asymmetric soft clip, tone low-pass."""
    b, a = signal.butter(1, float(rng.uniform(300, 900)) / (SR / 2), "high")
    pre = x + rng.uniform(0.5, 2.0) * signal.lfilter(b, a, x)
    pk = np.max(np.abs(pre)) + 1e-9
    drive = 10 ** (rng.uniform(6, 30) / 20) / pk
    z = pre * drive
    if rng.random() < 0.5:
        y = np.tanh(z)
    else:
        y = np.where(z > 0, np.tanh(z), np.tanh(0.6 * z) / 0.6 * 0.8)
    b, a = signal.butter(2, float(rng.uniform(3000, 6500)) / (SR / 2), "low")
    y = signal.lfilter(b, a, y)
    return (y / (np.max(np.abs(y)) + 1e-9) * pk).astype(np.float32)


def reverb(x, rng: np.random.Generator):
    t60 = rng.uniform(0.2, 1.5)
    n = int(t60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / t60)
    b, a = signal.butter(1, float(rng.uniform(2000, 7000)) / (SR / 2), "low")
    ir = signal.lfilter(b, a, ir)
    ir[0] = 0.0
    ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-9)
    wet = signal.fftconvolve(x, ir)[: len(x)]
    mix = rng.uniform(0.1, 0.5)
    return ((1 - mix) * x + mix * wet * (np.std(x) / (np.std(wet) + 1e-9))).astype(np.float32)


# --------------------------------------------------------------------------- synthetic backing
def _env(n, attack, decay, sr=SR):
    t = np.arange(n) / sr
    e = np.exp(-t / max(decay, 1e-3))
    na = min(n, max(1, int(attack * sr)))
    e[:na] *= np.linspace(0, 1, na)
    return e


def drums(n, rng: np.random.Generator):
    y = np.zeros(n)
    bpm = rng.uniform(60, 160)
    step = 60.0 / bpm / 2   # eighth notes
    t0 = rng.uniform(0, step)
    k = 0
    while True:
        t = t0 + k * step
        s = int(t * SR)
        if s >= n:
            break
        beat = k % 8
        L = min(n - s, int(0.4 * SR))
        if beat in (0, 4) or rng.random() < 0.1:      # kick
            tt = np.arange(L) / SR
            f = 50 + 100 * np.exp(-tt / 0.03)
            y[s:s + L] += np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(L, 0.002, 0.15) * rng.uniform(0.6, 1.0)
        if beat in (2, 6) or rng.random() < 0.05:     # snare
            b, a = signal.butter(2, [float(rng.uniform(800, 1500)) / (SR / 2), float(rng.uniform(4000, 7000)) / (SR / 2)], "band")
            nz = signal.lfilter(b, a, rng.standard_normal(L))
            tone = np.sin(2 * np.pi * rng.uniform(150, 250) * np.arange(L) / SR)
            y[s:s + L] += (nz * 2 + 0.5 * tone) * _env(L, 0.001, rng.uniform(0.05, 0.15)) * rng.uniform(0.4, 0.9)
        if rng.random() < 0.8:                        # hi-hat
            Lh = min(n - s, int(0.1 * SR))
            b, a = signal.butter(2, float(rng.uniform(5000, 7500)) / (SR / 2), "high")
            y[s:s + Lh] += signal.lfilter(b, a, rng.standard_normal(Lh)) * _env(Lh, 0.0005, 0.02) * rng.uniform(0.1, 0.4)
        k += 1
    return y


def bass(n, rng: np.random.Generator):
    y = np.zeros(n)
    t = 0.0
    while t < n / SR:
        dur = rng.choice([0.25, 0.5, 0.75, 1.0]) * rng.uniform(0.5, 1.2)
        m = rng.integers(28, 53)
        s, L = int(t * SR), int(dur * SR)
        L = min(L, n - s)
        if L > 0:
            tt = np.arange(L) / SR
            f = midi_hz(m)
            if rng.random() < 0.5:
                w = 2 * ((f * tt) % 1.0) - 1          # saw
            else:
                w = np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)
            y[s:s + L] += w * _env(L, 0.004, rng.uniform(0.3, 1.5))
        t += dur
    b, a = signal.butter(2, float(rng.uniform(400, 1500)) / (SR / 2), "low")
    return signal.lfilter(b, a, y)


def pads(n, rng: np.random.Generator):
    """Organ/string-pad-like sustained chords with slow attacks (50-400 ms), so no sharp note onsets."""
    y = np.zeros(n)
    t = 0.0
    while t < n / SR:
        dur = rng.uniform(1.0, 4.0)
        s, L = int(t * SR), min(int(dur * SR), n - int(t * SR))
        if L > 0:
            root = rng.integers(48, 68)
            chord = [root, root + rng.choice([3, 4]), root + 7] + ([root + 10] if rng.random() < 0.4 else [])
            tt = np.arange(L) / SR
            att = rng.uniform(0.05, 0.4)
            env = np.minimum(1.0, tt / att) * np.minimum(1.0, (L / SR - tt) / 0.1).clip(0, 1)
            for m in chord:
                f = midi_hz(m) * (1 + 0.003 * np.sin(2 * np.pi * rng.uniform(4, 6) * tt))
                ph = 2 * np.pi * np.cumsum(f) / SR
                y[s:s + L] += env * sum(np.sin(h * ph) / h ** rng.uniform(1.0, 2.0) for h in range(1, 6))
        t += dur
    return y


def coloured_noise(n, rng: np.random.Generator):
    w = rng.standard_normal(n)
    beta = rng.uniform(0, 2)   # 0 white, 1 pink, 2 brown
    F = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    F[1:] /= f[1:] ** (beta / 2)
    F[0] = 0
    return np.fft.irfft(F, n)


def synth_backing(n, rng: np.random.Generator, speech: list[np.ndarray] | None = None) -> tuple[np.ndarray, list[str]]:
    parts, names = [], []
    choices = [("drums", 0.6), ("bass", 0.5), ("pads", 0.3), ("noise", 0.4)]
    if speech:
        choices.append(("speech", 0.25))
    for name, p in choices:
        if rng.random() < p:
            if name == "drums":
                z = drums(n, rng)
            elif name == "bass":
                z = bass(n, rng)
            elif name == "pads":
                z = pads(n, rng)
            elif name == "noise":
                z = coloured_noise(n, rng)
            else:
                sp = speech[rng.integers(len(speech))]
                if len(sp) <= n:
                    z = np.pad(sp, (0, n - len(sp)))
                else:
                    s = rng.integers(0, len(sp) - n)
                    z = sp[s:s + n].astype(np.float64)
            z = z / (np.std(z) + 1e-9) * 10 ** (rng.uniform(-6, 0) / 20)
            parts.append(z)
            names.append(name)
    if not parts:
        return np.zeros(n, np.float32), []
    return np.sum(parts, axis=0).astype(np.float32), names


# --------------------------------------------------------------------------- the whole chain
def augment(x: np.ndarray, rng: np.random.Generator, speech=None, p_backing=0.7, p_eq=0.6, p_comp=0.3,
            p_drive=0.35, p_reverb=0.4) -> tuple[np.ndarray, dict]:
    """Random tone + backing chain on a guitar crop (labels unchanged). Returns (audio, record of what was done)."""
    did = {}
    y = x.astype(np.float32)
    if rng.random() < p_drive:
        y = overdrive(y, rng); did["drive"] = True
    if rng.random() < p_eq:
        y = random_eq(y, rng); did["eq"] = True
    if rng.random() < p_comp:
        y = compress(y, rng); did["comp"] = True
    if rng.random() < p_reverb:
        y = reverb(y, rng); did["reverb"] = True
    if rng.random() < p_backing:
        b, names = synth_backing(len(y), rng, speech)
        if names:
            snr = rng.uniform(-3, 15)    # guitar-to-backing ratio in dB
            gs = np.std(y) + 1e-9
            y = y + b / (np.std(b) + 1e-9) * gs * 10 ** (-snr / 20)
            did["backing"] = names
            did["snr_db"] = round(float(snr), 1)
    g = 10 ** (rng.uniform(-24, 6) / 20)
    pk = np.max(np.abs(y)) + 1e-9
    y = y / pk * min(0.99, 0.5 * g * 2)
    did["gain"] = round(float(g), 3)
    return y.astype(np.float32), did


# --------------------------------------------------------------------------- band-mix bus (copy of tutortab/bandmix.py)
FRAME = 800                          # 50 ms at 16 kHz (active-RMS frames)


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


def room(x: np.ndarray, rng: np.random.Generator):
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
    return y.astype(np.float32)


def bus_compress(x: np.ndarray, rng: np.random.Generator):
    pk = np.max(np.abs(x)) + 1e-9
    thr_db, ratio = float(rng.uniform(-20, -12)), float(rng.uniform(1.5, 2.5))
    thr = pk * 10 ** (thr_db / 20)
    env = np.sqrt(signal.lfilter([0.01], [1, -0.99], x.astype(np.float64) ** 2) + 1e-12)
    g = np.where(env > thr, (thr * (env / thr) ** (1 / ratio)) / env, 1.0)
    g = signal.lfilter([0.02], [1, -0.98], g)
    return (x * g).astype(np.float32)


def apply_bus(x: np.ndarray, rng: np.random.Generator):
    y = bus_compress(room(x, rng), rng)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)
