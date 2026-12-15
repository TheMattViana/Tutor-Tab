"""Physical-model guitar synthesiser (extended Karplus-Strong / digital waveguide), 16 kHz, numpy + numba.

Every note is a list item {t, dur, string (1 = high E .. 6 = low E), fret (physical fret, capo included), pitch
(sounding MIDI), vel (0..1), tech (None | 'hammer' | 'pull' | 'slide' | 'bend' | 'vibrato' | 'mute' | 'tied')}.
Each of the six strings is one waveguide voice running over the whole render, so a string can only sound one note
at a time, re-plucking a ringing string first damps it, and legato notes (hammer-on, pull-off, slide) keep the
string vibrating while its length changes.

Per string (`GuitarParams`): open pitch (tuning), gauge -> stiffness (dispersion all-pass stages, so partials are
stretched more on short plain strings), loop low-pass (wound strings darker), open-string decay time, string gain,
pick position and pickup position as *absolute* distances from the bridge. Because the effective string length is
L0 * 2**(-fret/12), the same pitch on a lower string at a higher fret has a different pick/pickup comb, a darker loop
filter and a different decay: the timbre carries the string, which matters for the string/fret model too.

Per note: excitation = low-passed noise burst + impulse (pluck stiffness = cutoff), pick-position comb, strength,
+-3 cent detune; note-off damping (finger mute: loop gain and brightness drop for the rest of the note slot);
hammer-on / pull-off (period jump plus a small excitation), slide (log-linear glide into the note over 40-140 ms),
bend (rise of 1-2 semitones after the attack, optional release), vibrato (5-7 Hz, 10-35 cents), palm mute (fast
decay, dark). The loop delay is compensated for the phase delay of the loss and dispersion filters at the note's
fundamental, so the rendered pitch matches the label (checked in tests to within a few cents).
Sympathetic ring: open strings that are not played get a faint drive from the bridge signal.
Strums: notes that start together are spread over 8-45 ms (down- or up-stroke); a pinch (fingerstyle) 0-6 ms.
Labels are exact by construction: onset = the time the excitation is injected (after the strum spread), offset =
the note-off damping time, pitch = the sounding pitch at the onset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:
    from numba import njit
except Exception:  # noqa: BLE001  (numba missing: plain python, slow but correct)
    def njit(*a, **k):
        def deco(f):
            return f
        return deco(a[0]) if a and callable(a[0]) else deco

SR = 16000
STD_OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
BUF = 4096          # delay-line buffer (> longest period: MIDI 20 at 16 kHz is 616 samples)


def midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


# --------------------------------------------------------------------------- the waveguide loop
@njit(cache=True, fastmath=False)
def _voice(delay, exc, gain, lp, ap, n_ap):
    """One string. delay[i]: read delay (samples, fractional, compensated); exc[i]: injected excitation;
    gain[i]: loop gain; lp[i]: one-pole loop low-pass coefficient; ap: dispersion all-pass coefficient (< 0 =
    stiff), n_ap stages. The fractional part of the delay is a first-order Thiran all-pass (unit magnitude, so the
    decay is set by the loss filter alone). Returns the signal leaving the loop (bridge)."""
    n = delay.shape[0]
    buf = np.zeros(BUF)
    out = np.zeros(n)
    w = 0
    ylp = 0.0
    fy = 0.0
    x1 = np.zeros(4)
    y1 = np.zeros(4)
    for i in range(n):
        d = delay[i]
        K = int(math.floor(d - 0.5))
        phi = d - K                      # in [0.5, 1.5)
        eta = (1.0 - phi) / (1.0 + phi)
        k0 = w - K
        if k0 < 0:
            k0 += BUF
        k1 = k0 - 1
        if k1 < 0:
            k1 += BUF
        s = eta * buf[k0] + buf[k1] - eta * fy
        fy = s
        # loss: one-pole low-pass and gain
        ylp = (1.0 - lp[i]) * s + lp[i] * ylp
        v = gain[i] * ylp
        # dispersion: first-order all-pass stages H = (c + z^-1) / (1 + c z^-1)
        for j in range(n_ap):
            yj = ap * v + x1[j] - ap * y1[j]
            x1[j] = v
            y1[j] = yj
            v = yj
        v += exc[i]
        buf[w] = v
        out[i] = v
        w += 1
        if w >= BUF:
            w = 0
    return out


@njit(cache=True)
def _var_comb(y, dly, depth):
    """y[n] - depth * y[n - dly[n]] with a time-varying fractional delay (pickup position comb)."""
    n = y.shape[0]
    out = np.empty(n)
    for i in range(n):
        r = i - dly[i]
        if r < 0:
            out[i] = y[i]
            continue
        k = int(r)
        f = r - k
        v = y[k] * (1.0 - f) + (y[k + 1] * f if k + 1 < n else 0.0)
        out[i] = y[i] - depth * v
    return out


def _lp_phase_delay(a, w):
    """Phase delay (samples) of y = (1-a) x + a y[-1] at radian frequency w."""
    h = (1 - a) / (1 - a * np.exp(-1j * w))
    return -np.angle(h) / w


def _ap_phase_delay(c, w):
    h = (c + np.exp(-1j * w)) / (1 + c * np.exp(-1j * w))
    ph = np.unwrap(np.atleast_1d(np.angle(h)))
    return -ph / w


def _lp_cap(w, q):
    """Largest one-pole coefficient a whose magnitude at w is >= q."""
    c = math.cos(w)
    A = 1 - q * q
    B = 1 - q * q * c
    disc = max(0.0, B * B - A * A)
    return float((B - math.sqrt(disc)) / A)


def _lp_mag(a, w):
    return np.abs((1 - a) / (1 - a * np.exp(-1j * w)))


# --------------------------------------------------------------------------- instrument parameters
@dataclass
class GuitarParams:
    """One instrument instance (drawn per render by `random_guitar`)."""
    kind: str = "acoustic"                 # acoustic | nylon | electric
    open_midi: dict = field(default_factory=lambda: dict(STD_OPEN))
    capo: int = 0                          # unplayed (sympathetic) strings ring at open + capo
    tuning_cents: float = 0.0              # whole-instrument offset (out-of-tune / A != 440)
    lp: dict = field(default_factory=dict)          # loop low-pass per string (open string)
    lp_fret: float = 0.008                 # extra low-pass per fret (shorter string, darker per unit pitch)
    t60_open: dict = field(default_factory=dict)    # seconds, fundamental decay of the open string
    ap: dict = field(default_factory=dict)          # dispersion coefficient per string (open)
    n_ap: dict = field(default_factory=dict)
    gain: dict = field(default_factory=dict)
    pick_pos: float = 0.12                 # fraction of the open-string length from the bridge
    pickup_pos: float = 0.0                # 0 = no pickup comb (acoustic); else fraction from the bridge
    pickup_depth: float = 0.9
    pluck_cut: float = 3000.0              # Hz, excitation low-pass (pick stiffness / finger)
    pluck_cut_sd: float = 0.25
    sympathetic: float = 0.0               # bridge-coupling gain into unplayed open strings
    strum_ms: tuple = (8.0, 45.0)
    damp_t60: float = 0.08                 # note-off: decay time after the finger mutes
    detune_cents: float = 3.0


def random_guitar(rng: np.random.Generator, kind: str | None = None) -> GuitarParams:
    kind = kind or str(rng.choice(["acoustic", "nylon", "electric"], p=[0.4, 0.15, 0.45]))
    g = GuitarParams(kind=kind)
    g.tuning_cents = float(rng.normal(0, 6)) if rng.random() < 0.7 else float(rng.uniform(-30, 30))
    bright = rng.uniform(-1, 1)
    for s in range(1, 7):
        wound = s >= (4 if kind == "nylon" else 3 if kind == "acoustic" else 4)
        base_lp = (0.18 if wound else 0.07) + (0.05 * (s - 1) / 5)
        if kind == "nylon":
            base_lp += 0.15
        if kind == "electric":
            base_lp -= 0.03
        g.lp[s] = float(np.clip(base_lp + 0.06 * bright + rng.normal(0, 0.02), 0.01, 0.6))
        t60 = {"acoustic": 4.5, "nylon": 3.0, "electric": 7.0}[kind] * (1.0 + 0.12 * (s - 1)) * rng.uniform(0.6, 1.4)
        g.t60_open[s] = float(t60)
        # stiffness: plain strings (thin, high tension) stretch partials more than wound ones at the same length
        g.ap[s] = float(-rng.uniform(0.05, 0.25) if not wound else -rng.uniform(0.02, 0.10))
        g.n_ap[s] = int(rng.integers(1, 3))
        g.gain[s] = float(10 ** (rng.normal(0, 1.5) / 20))
    g.pick_pos = float(rng.uniform(0.06, 0.25))
    if kind == "electric":
        g.pickup_pos = float(rng.choice([0.07, 0.11, 0.18, 0.25]) * rng.uniform(0.9, 1.1))
        g.pickup_depth = float(rng.uniform(0.6, 1.0))
    g.pluck_cut = float({"acoustic": 5000, "nylon": 2000, "electric": 4000}[kind] * np.exp(rng.normal(0, 0.35)))
    # sympathetic ring: audible on acoustics; on electrics players mute it and amp gain would blow it up
    if kind == "electric":
        g.sympathetic = float(10 ** (rng.uniform(-80, -60) / 20)) if rng.random() < 0.3 else 0.0
    else:
        g.sympathetic = float(10 ** (rng.uniform(-60, -38) / 20)) if rng.random() < 0.7 else 0.0
    g.damp_t60 = float(rng.uniform(0.04, 0.2))
    return g


# --------------------------------------------------------------------------- note preparation
def _strum(notes: list[dict], rng: np.random.Generator, g: GuitarParams, pinch_p: float = 0.3) -> list[dict]:
    """Spread notes that start within 15 ms of each other: down-strokes start on the lowest string."""
    notes = sorted(notes, key=lambda n: n["t"])
    out, i = [], 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and notes[j]["t"] - notes[i]["t"] <= 0.015:
            j += 1
        grp = notes[i:j]
        if len(grp) >= 2:
            if rng.random() < pinch_p:
                spread = rng.uniform(0.0, 0.006)
            else:
                spread = rng.uniform(*g.strum_ms) / 1000.0
            down = rng.random() < 0.7
            grp = sorted(grp, key=lambda n: -n["string"] if down else n["string"])
            k = len(grp)
            t0 = min(n["t"] for n in grp)
            for q, n in enumerate(grp):
                frac = q / max(1, k - 1)
                jit = rng.normal(0, 0.0015)
                out.append(dict(n, t=t0 + frac * spread + abs(jit), vel=n.get("vel", 0.7) * (1 - 0.15 * frac if down else 1)))
        else:
            out.extend(grp)
        i = j
    return sorted(out, key=lambda n: n["t"])


def _excitation(P: float, vel: float, cut: float, pick_beta: float, rng: np.random.Generator, legato: bool = False):
    """Pluck excitation for a string with period P samples: one period of low-passed noise + an impulse-like
    displacement, then the pick-position comb (notch at harmonics ~1/beta)."""
    n = int(max(4, round(P)))
    from scipy.signal import lfilter
    e = rng.standard_normal(n) * 0.6
    tri = 1 - np.abs(np.linspace(-1, 1, n))
    e = e + tri * rng.uniform(0.5, 1.5)
    a = math.exp(-2 * math.pi * min(cut, 7000.0) / SR)       # one-pole low-pass, once (legato) or twice
    e = np.concatenate([e, np.zeros(n)])
    for _ in range(1 if legato else 2):
        e = lfilter([1 - a], [1, -a], e)
    d = int(round(pick_beta * P))
    if 1 <= d < len(e):
        e[d:] = e[d:] - e[:-d]
    e = e / (np.max(np.abs(e)) + 1e-9)
    return e * vel


def render_guitar(notes: list[dict], dur_s: float, rng: np.random.Generator, g: GuitarParams | None = None,
                  strum: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Dry guitar signal (bridge/pickup, before body/amp) and the exact labels {t, dur, pitch, string, fret, tech}
    of every note that was rendered (times after the strum spread; onset = injection time, end = mute time)."""
    g = g or random_guitar(rng)
    n = int(round(dur_s * SR))
    notes = [dict(x) for x in notes if 0 <= x["t"] < dur_s and x.get("tech") != "tied"]
    if strum:
        notes = _strum(notes, rng, g, pinch_p=0.6 if g.kind == "nylon" else 0.3)
        notes = [x for x in notes if x["t"] < dur_s - 0.01]
    by_s = {s: [] for s in range(1, 7)}
    for x in notes:
        by_s[int(x["string"])].append(x)
    tune = 2 ** (g.tuning_cents / 1200)
    out = np.zeros(n)
    labels = []
    bridge = np.zeros(n)
    for s in range(1, 7):
        ns = sorted(by_s[s], key=lambda x: x["t"])
        f_open = float(midi_hz(g.open_midi[s])) * tune
        # per-sample state, default: resting (damped) open string
        freq = np.full(n, f_open)
        gain = np.full(n, 0.0)
        lpv = np.full(n, min(0.9, g.lp[s] + 0.3))
        exc = np.zeros(n)
        if not ns:
            if g.sympathetic > 0:
                # an unplayed open string (at the capo), lightly damped, rings in sympathy
                fs = f_open * 2 ** (g.capo / 12)
                lpo = min(g.lp[s] + g.lp_fret * g.capo, _lp_cap(2 * math.pi * fs / SR, 0.99))
                w0 = 2 * math.pi * fs / SR
                gg = 10 ** (-3 / (fs * g.t60_open[s])) / _lp_mag(lpo, w0)
                lpv[:] = lpo
                gain[:] = min(gg, 0.9999)
                d = _comp_delay(fs, lpo, g.ap[s], g.n_ap[s])
                by_s[s] = ("sym", d, gain.copy(), lpv.copy())      # rendered after the bridge sum is known
            continue
        for q, x in enumerate(ns):
            i0 = int(round(x["t"] * SR))
            nxt = ns[q + 1]["t"] if q + 1 < len(ns) else dur_s
            end_t = min(x["t"] + max(0.03, x.get("dur", 1.0)), nxt)
            i1 = min(n, int(round(end_t * SR)))
            i2 = min(n, int(round(nxt * SR)))
            if i0 >= n:
                break
            fret = int(x["fret"])
            ratio = 2.0 ** (fret / 12.0)
            det = 2 ** (rng.normal(0, g.detune_cents) / 1200)
            f0 = float(midi_hz(x["pitch"])) * tune * det
            tech = x.get("tech")
            lpn = float(np.clip(g.lp[s] + g.lp_fret * fret, 0.0, 0.85))
            if tech == "mute":
                lpn = min(0.9, lpn + 0.3)
            t60 = g.t60_open[s] * (f_open / f0) ** 0.6
            if tech == "mute":
                t60 = rng.uniform(0.08, 0.25)
            w0 = 2 * math.pi * f0 / SR
            rho = 10 ** (-3 / (f0 * t60))           # loop magnitude per period at f0 for the decay asked for
            lpn = min(lpn, _lp_cap(w0, min(0.99999, max(0.985, rho / 0.9998))))   # keeps the loop gain <= 1
            gg = rho / _lp_mag(lpn, w0)
            seg = slice(i0, i2)
            freq[seg] = f0
            gain[seg] = gg
            lpv[seg] = lpn
            # techniques
            legato = tech in ("hammer", "pull", "slide") and q > 0 and ns[q - 1]["t"] + ns[q - 1].get("dur", 1) >= x["t"] - 0.05
            if tech == "slide" and q > 0:
                f_prev = float(midi_hz(ns[q - 1]["pitch"])) * tune
                gl = int(rng.uniform(0.04, 0.14) * SR)
                a0 = max(int(round(ns[q - 1]["t"] * SR)) + 1, i0 - gl)
                if a0 < i0:
                    k = np.linspace(0, 1, i0 - a0)
                    freq[a0:i0] = np.exp(np.log(f_prev) * (1 - k) + np.log(f0) * k)
                    gain[a0:i0] = np.maximum(gain[a0:i0], gg)
            if tech == "bend":
                amt = float(rng.choice([1, 2, 2, 3])) if x.get("bend") is None else float(x["bend"])
                b0 = i0 + int(rng.uniform(0.04, 0.12) * SR)
                b1 = b0 + int(rng.uniform(0.08, 0.25) * SR)
                b0, b1 = min(b0, i2), min(b1, i2)
                if b1 > b0:
                    k = np.linspace(0, 1, b1 - b0)
                    freq[b0:b1] = f0 * 2 ** (amt * (0.5 - 0.5 * np.cos(np.pi * k)) / 12)
                    freq[b1:i2] = f0 * 2 ** (amt / 12)
                    if rng.random() < 0.4:      # release back down before the end
                        r0 = b1 + int(rng.uniform(0.1, 0.4) * SR)
                        r1 = r0 + int(rng.uniform(0.08, 0.2) * SR)
                        if r1 < i2:
                            k = np.linspace(1, 0, r1 - r0)
                            freq[r0:r1] = f0 * 2 ** (amt * (0.5 - 0.5 * np.cos(np.pi * k)) / 12)
                            freq[r1:i2] = f0
                # the fretted pitch is heard for the attack only: label sustain until the bend leaves it
                x = dict(x, dur=max(0.03, (b0 - i0) / SR + 0.3 * (b1 - b0) / SR))
            if tech == "vibrato" or (tech is None and g.kind == "electric" and rng.random() < 0.1):
                L = i2 - i0
                if L > 0:
                    tt = np.arange(L) / SR
                    depth = rng.uniform(10, 35) * np.clip((tt - 0.15) / 0.3, 0, 1)
                    freq[i0:i2] *= 2 ** (depth * np.sin(2 * np.pi * rng.uniform(5, 7) * tt) / 1200)
            # note-off damping
            if i1 < i2:
                gd = min(0.9999, 10 ** (-3 / (f0 * g.damp_t60)) / _lp_mag(min(0.9, lpn + 0.3), w0))
                gain[i1:i2] = gd
                lpv[i1:i2] = min(0.9, lpn + 0.3)
            # excitation
            P = SR / f0
            beta = min(0.45, g.pick_pos * ratio)
            vel = float(x.get("vel", 0.7))
            if legato:
                e = _excitation(P, vel * (0.25 if tech == "hammer" else 0.4 if tech == "pull" else 0.05), g.pluck_cut * 1.5,
                                beta, rng, legato=True)
            else:
                cut = g.pluck_cut * np.exp(rng.normal(0, g.pluck_cut_sd)) * (0.6 + 0.8 * vel)
                e = _excitation(P, vel, cut, beta, rng)
                # the pick / finger touches a ringing string: brief damping just before the injection
                pre = int(0.004 * SR)
                gain[max(0, i0 - pre):i0] = np.minimum(gain[max(0, i0 - pre):i0], 0.7)
            m = min(len(e), n - i0)
            exc[i0:i0 + m] += e[:m]
            lab_dur = (min(i1, i2) - i0) / SR
            if tech == "bend":
                lab_dur = min(lab_dur, x["dur"])
            labels.append({"t": round(i0 / SR, 5), "dur": round(max(0.02, lab_dur), 5), "pitch": int(x["pitch"]),
                           "string": s, "fret": fret, "tech": tech, "vel": round(vel, 3)})
        d, mag = _comp_delay_curve(freq, lpv, g.ap[s], g.n_ap[s])
        y = _voice(d, exc, np.minimum(gain / mag, 0.9999), lpv, g.ap[s], g.n_ap[s])
        if g.pickup_pos > 0:
            y = _var_comb(y, g.pickup_pos * (SR / f_open) * np.ones(n), g.pickup_depth)   # fixed point on the string: delay set by the open length
        y = y * g.gain[s]
        out += y
        bridge += y
    # sympathetic strings, driven by the bridge signal
    for s in range(1, 7):
        if isinstance(by_s[s], tuple) and by_s[s][0] == "sym":
            _, d, gain, lpv = by_s[s]
            y = _voice(np.full(n, d), bridge * g.sympathetic, gain, lpv, g.ap[s], g.n_ap[s])
            out += y * g.gain[s]
    labels.sort(key=lambda z: (z["t"], z["pitch"]))
    return out.astype(np.float32), labels


def _comp_delay(f0, lp, ap, n_ap):
    return float(_delay_one(float(f0), float(lp), float(ap), int(n_ap))[0])


@njit(cache=True)
def _delay_one(f, lp, ap, n_ap):
    """Read delay (samples) for loop frequency f: SR/f minus the phase delays of the loss low-pass and the all-pass
    stages at f, with the linear-interpolation fraction solved so that its own phase delay is accounted for."""
    w = 2.0 * math.pi * f / SR
    lpd = math.atan2(lp * math.sin(w), 1.0 - lp * math.cos(w)) / w
    an = math.atan2(-math.sin(w), ap + math.cos(w))
    ad = math.atan2(-ap * math.sin(w), 1.0 + ap * math.cos(w))
    apd = -(an - ad) / w
    while apd < 0:
        apd += 2.0 * math.pi / w
    target = SR / f - lpd - n_ap * apd
    if target < 2.5:
        target = 2.5
    # Thiran all-pass: delay = K + tau(phi), with buf[w-K] read; K = floor(target - 0.5)
    K = math.floor(target - 0.5)
    want = target - K
    lo, hi = 0.2, 1.8
    for _ in range(30):            # phase delay of the Thiran all-pass is monotonic in phi
        ph = 0.5 * (lo + hi)
        eta = (1.0 - ph) / (1.0 + ph)
        an2 = math.atan2(-math.sin(w), eta + math.cos(w))
        ad2 = math.atan2(-eta * math.sin(w), 1.0 + eta * math.cos(w))
        tau = -(an2 - ad2) / w
        if tau < 0:
            tau += 2.0 * math.pi / w
        if tau < want:
            lo = ph
        else:
            hi = ph
    ph = 0.5 * (lo + hi)
    return K + ph, 1.0


@njit(cache=True)
def _comp_delay_curve_nb(freq, lpv, ap, n_ap):
    n = freq.shape[0]
    out = np.empty(n)
    mags = np.empty(n)
    pf, pl, pd, pm = -1.0, -1.0, 0.0, 1.0
    for i in range(n):
        if freq[i] != pf or lpv[i] != pl:
            pf, pl = freq[i], lpv[i]
            pd, pm = _delay_one(pf, pl, ap, n_ap)
        out[i] = pd
        mags[i] = pm
    return out, mags


def _comp_delay_curve(freq, lpv, ap, n_ap):
    """Compensated read delay per sample (freq and lp vary only at note boundaries and glides) and the
    linear interpolator's magnitude at the loop frequency (the loop gain is divided by it, so the decay time at the
    fundamental is the one asked for)."""
    d, m = _comp_delay_curve_nb(np.ascontiguousarray(freq, np.float64), np.ascontiguousarray(lpv, np.float64), float(ap), int(n_ap))
    return np.clip(d, 2.0, BUF - 2), m
