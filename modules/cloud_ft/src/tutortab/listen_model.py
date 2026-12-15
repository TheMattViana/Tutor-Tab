"""Listening model (note detection), model side: CQT front end (torch, runs on MPS), an onsets-and-frames style
network, the loss with tolerance windows and masks, inference over long files, and decoding to note events.

Front end: constant-Q magnitude, 36 bins per octave from MIDI 32.67 (bin 3*(p-33)+1 is centred on MIDI p), 249 bins,
computed as |K @ STFT(x)| with librosa's CQT kernels (rectangular 16384-sample frames, hop 256 at 16 kHz). Log
magnitude in dB relative to the 99th percentile of the chunk, clipped to [-80, +10] dB and scaled by 1/40.
Harmonic stack (as in Basic Pitch): 5 channels = the CQT shifted by harmonics 0.5, 1, 2, 3, 4, keeping the bins of
MIDI 33..90 (174 bins). (Round 1: from MIDI 35.67, 240 bins, kept MIDI 38..90, outputs MIDI 40..88.)

Network: conv(5->32, 3x3) - conv(32->32, 3x3) - maxpool over the 3 bins of each semitone - conv(32->48, 3x3) -
conv(48->48, 3x7) -> per-frame features of the 56 output pitches (MIDI 33..88) flattened -> two heads:
  onset: Linear -> BiGRU(128) -> Linear(56)
  frame: Linear -> concat(sigmoid(onset logits), not back-propagated) -> BiGRU(128) -> Linear(56)
Each head also has a pitch-shared local path (Conv2d over the 48 per-pitch channels, 5 frames) added to its logits,
so every pitch's detector learns from every pitch's examples (faster training with little data).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .listen_data import FPS, HOP, MIDI_LO, N_PITCH, SR

BPO = 36
N_BINS = 249
CQT_MIDI0 = 33          # bin 3*(p-33)+1 is centred on MIDI p
HARMONICS = (0.5, 1, 2, 3, 4)
KEEP_LO, KEEP_HI = 3 * (33 - CQT_MIDI0), 3 * (91 - CQT_MIDI0)   # bins of MIDI 33..90 (semitone-aligned)
N_FFT = 16384


def harmonic_offsets():
    return [int(round(BPO * math.log2(h))) for h in HARMONICS]


class CQT(nn.Module):
    def __init__(self):
        super().__init__()
        import librosa
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fil, _ = librosa.filters.constant_q(sr=SR, fmin=librosa.midi_to_hz(CQT_MIDI0 - 1.0 / 3), n_bins=N_BINS,
                                                bins_per_octave=BPO, filter_scale=1, norm=1, pad_fft=True)
        n = fil.shape[1]
        assert n == N_FFT, n
        K = np.conj(np.fft.fft(fil, n=n, axis=1)[:, : n // 2 + 1]) / n
        self.register_buffer("Kr", torch.tensor(K.real, dtype=torch.float32))
        self.register_buffer("Ki", torch.tensor(K.imag, dtype=torch.float32))
        self.register_buffer("win", torch.ones(N_FFT))

    def forward(self, x):            # x (B, samples) -> (B, T, N_BINS) magnitude; frame f centred on f*HOP
        S = torch.stft(x, n_fft=N_FFT, hop_length=HOP, window=self.win, center=True, return_complex=True)
        re = torch.einsum("kf,bft->btk", self.Kr, S.real) - torch.einsum("kf,bft->btk", self.Ki, S.imag)
        im = torch.einsum("kf,bft->btk", self.Kr, S.imag) + torch.einsum("kf,bft->btk", self.Ki, S.real)
        return torch.sqrt(re * re + im * im + 1e-12)


def log_norm(C):
    """dB re the 99th percentile of each example, clipped to [-80, 10], scaled by 1/40."""
    db = 20 * torch.log10(C + 1e-7)
    v = db.flatten(1)[:, ::7].sort(dim=1).values
    ref = v[:, int(0.99 * (v.shape[1] - 1))].view(-1, 1, 1)
    return (db - ref).clamp(-80, 10) / 40.0


def harmonic_stack(L):
    """(B, T, N_BINS) -> (B, len(HARMONICS), T, KEEP_HI-KEEP_LO), padding with the floor value."""
    chans = []
    for off in harmonic_offsets():
        lo, hi = KEEP_LO + off, KEEP_HI + off
        pad_lo, pad_hi = max(0, -lo), max(0, hi - N_BINS)
        seg = L[:, :, max(0, lo): min(N_BINS, hi)]
        if pad_lo or pad_hi:
            seg = F.pad(seg, (pad_lo, pad_hi), value=-2.0)
        chans.append(seg)
    return torch.stack(chans, 1)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=(3, 3)):
        super().__init__()
        self.c = nn.Conv2d(cin, cout, k, padding=(k[0] // 2, k[1] // 2))
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.c(x)))


class ListenNet(nn.Module):
    def __init__(self, ch=(32, 32, 48, 48), lin=256, hidden=128, dropout=0.25, harmonics=None):
        super().__init__()
        self.cfg = dict(ch=list(ch), lin=lin, hidden=hidden, dropout=dropout, harmonics=harmonics)
        self.front = CQT()
        # harmonics: indices into HARMONICS fed to the network (None = all five; [1] = plain CQT, no harmonic stack)
        self.harm = list(harmonics) if harmonics is not None else None
        c1, c2, c3, c4 = ch
        self.b1 = ConvBlock(len(self.harm) if self.harm is not None else len(HARMONICS), c1)
        self.b2 = ConvBlock(c1, c2)
        self.b3 = ConvBlock(c2, c3)
        self.b4 = ConvBlock(c3, c4, (3, 7))
        n_semi = (KEEP_HI - KEEP_LO) // 3       # MIDI 33..90 -> 58 semitones
        self.p0 = MIDI_LO - (CQT_MIDI0 + KEEP_LO // 3)   # first output pitch inside the kept semitones
        feat = c4 * N_PITCH
        self.drop = nn.Dropout(dropout)
        self.on_lin = nn.Linear(feat, lin)
        self.on_rnn = nn.GRU(lin, hidden, batch_first=True, bidirectional=True)
        self.on_out = nn.Linear(2 * hidden, N_PITCH)
        self.fr_lin = nn.Linear(feat, lin)
        self.fr_rnn = nn.GRU(lin + N_PITCH, hidden, batch_first=True, bidirectional=True)
        self.fr_out = nn.Linear(2 * hidden, N_PITCH)
        # pitch-equivariant local paths (shared over pitch, like Basic Pitch), added to the recurrent heads
        self.on_local = nn.Conv2d(c4, 1, (5, 1), padding=(2, 0))
        self.fr_local = nn.Conv2d(c4, 1, (5, 1), padding=(2, 0))
        self.n_semi = n_semi

    def features(self, wav):
        with torch.no_grad():
            L = log_norm(self.front(wav))
            X = harmonic_stack(L)
        return X

    def forward(self, wav=None, X=None):
        if X is None:
            X = self.features(wav)
        if self.harm is not None:
            X = X[:, self.harm]
        h = self.b2(self.b1(X))
        B, C, T, Fq = h.shape
        h = F.max_pool2d(h, (1, 3))                         # semitone resolution
        h = self.b4(self.b3(h))
        h4 = h[:, :, :, self.p0: self.p0 + N_PITCH]         # (B, C, T, N_PITCH)
        h = h4.permute(0, 2, 1, 3).reshape(B, T, -1)
        h = self.drop(h)
        o, _ = self.on_rnn(F.relu(self.on_lin(h)))
        on = self.on_out(self.drop(o)) + self.on_local(h4)[:, 0]
        z = torch.cat([F.relu(self.fr_lin(h)), torch.sigmoid(on).detach()], -1)
        f, _ = self.fr_rnn(z)
        fr = self.fr_out(self.drop(f)) + self.fr_local(h4)[:, 0]
        return on, fr


# --------------------------------------------------------------------------- loss
def listen_loss(on_logit, fr_logit, tg: dict, pos_weight: float = 1.0, w_frame: float = 1.0) -> dict:
    """Onset: tolerance windows as multiple-instance positives (the max of the onset probability over the label's
    window of half-width w frames should be 1), BCE negatives on `onset_neg` frames. Frame: masked BCE."""
    p_on = torch.sigmoid(on_logit)
    eps = 1e-6
    neg = tg["onset_neg"]
    l_neg = -(neg * torch.log(1 - p_on + eps)).sum()
    l_pos = on_logit.new_zeros(())
    n_pos = on_logit.new_zeros(())
    for w in sorted(int(v) for v in torch.unique(tg["onset_w"]).tolist() if v > 0):
        cmask = tg["onset_c"] * (tg["onset_w"] == w).float()
        if cmask.sum() == 0:
            continue
        mp = F.max_pool1d(p_on.transpose(1, 2), 2 * w + 1, stride=1, padding=w).transpose(1, 2)
        l_pos = l_pos - (cmask * torch.log(mp + eps)).sum()
        n_pos = n_pos + cmask.sum()
    n_on = neg.sum() + n_pos
    l_on = (pos_weight * l_pos + l_neg) / n_on.clamp(min=1)
    fm = tg["frame_mask"]
    l_fr = (F.binary_cross_entropy_with_logits(fr_logit, tg["frame"], reduction="none") * fm).sum() / fm.sum().clamp(min=1)
    return {"loss": l_on + w_frame * l_fr, "onset": l_on.detach(), "frame": l_fr.detach()}


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def infer(model: ListenNet, x: np.ndarray, device: str, chunk_s: float = 10.0, overlap_s: float = 1.0,
          batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Onset and frame probabilities (T, N_PITCH) for a whole file, in overlapping chunks (centres kept)."""
    model.eval()
    T = int(len(x) // HOP) + 1
    cf, of = int(chunk_s * FPS), int(overlap_s * FPS)
    step = cf - 2 * of
    starts = list(range(0, max(1, T - 2 * of), step)) or [0]
    P_on = np.zeros((T, N_PITCH), np.float32)
    P_fr = np.zeros((T, N_PITCH), np.float32)
    clips = []
    n = cf * HOP
    for s in starts:
        a = (s - of) * HOP
        seg = np.zeros(n, np.float32)
        lo, hi = max(0, a), min(len(x), a + n)
        if hi > lo:
            seg[lo - a: hi - a] = x[lo:hi]
        clips.append((s, seg))
    for b in range(0, len(clips), batch):
        grp = clips[b:b + batch]
        wav = torch.tensor(np.stack([g[1] for g in grp]), device=device)
        on, fr = model(wav)
        on, fr = torch.sigmoid(on).cpu().numpy(), torch.sigmoid(fr).cpu().numpy()
        for (s, _), o, f in zip(grp, on, fr):
            lo, hi = s, min(T, s + step)
            if hi > lo:
                P_on[lo:hi] = o[of: of + hi - lo]
                P_fr[lo:hi] = f[of: of + hi - lo]
    return P_on, P_fr


def decode(P_on: np.ndarray, P_fr: np.ndarray, onset_thr: float = 0.5, frame_thr: float = 0.3,
           min_gap_frames: int = 3, min_frames: int = 1) -> list[dict]:
    """Note events from onset/frame probabilities.

    An onset is a local maximum of a pitch's onset probability above `onset_thr` that is the largest within
    +-`min_gap_frames` (ties: the first). Its time is refined by a parabola through the peak and its neighbours.
    The note lasts while the frame probability stays above `frame_thr` (at least `min_frames`), and ends at the
    next onset of the same pitch at the latest. Velocity = 127 * onset peak."""
    T, P = P_on.shape
    out = []
    for i in range(P):
        p = P_on[:, i]
        cand = np.where(p >= onset_thr)[0]
        peaks = []
        for t in cand:
            lo, hi = max(0, t - min_gap_frames), min(T, t + min_gap_frames + 1)
            if p[t] >= p[lo:hi].max() and not (peaks and t - peaks[-1] <= min_gap_frames):
                peaks.append(int(t))
        for k, t in enumerate(peaks):
            d = 0.0
            if 0 < t < T - 1:
                a, b, c = p[t - 1], p[t], p[t + 1]
                den = a - 2 * b + c
                if den < 0:
                    d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
            nxt = peaks[k + 1] if k + 1 < len(peaks) else T
            e = t + 1
            while e < nxt and P_fr[e, i] >= frame_thr:
                e += 1
            e = max(e, t + min_frames)
            out.append({"t": round((t + d) / FPS, 4), "pitch": MIDI_LO + i, "dur": round((e - t - d) / FPS, 4),
                        "velocity": int(round(127 * float(p[t])))})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


def write_notes_csv(notes: list[dict], path) -> None:
    """Same columns as Basic Pitch's note-events CSV (start_time_s,end_time_s,pitch_midi,velocity,pitch_bend)."""
    import csv
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_time_s", "end_time_s", "pitch_midi", "velocity", "pitch_bend"])
        for n in notes:
            w.writerow([n["t"], round(n["t"] + (n.get("dur") or 0.0), 4), n["pitch"], n.get("velocity", 64)])


def save(model, path, **meta):
    torch.save({"cfg": model.cfg, "state_dict": {k: v for k, v in model.state_dict().items()
                                                 if not k.startswith("front.")}, **meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ListenNet(**ck["cfg"])
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    assert all(k.startswith("front.") for k in missing) and not unexpected, (missing, unexpected)
    return m.to(device).eval(), ck


def detect_file(audio_path, run_dir, device: str = "cpu") -> list[dict]:
    """Note detector entry point: any audio file -> notes {t, pitch, dur, velocity} with the run's dev-tuned
    thresholds (models/listening/<run>/best.pt + thresholds.json)."""
    import json
    from pathlib import Path
    from .listen_data import decode as decode_audio
    run_dir = Path(run_dir)
    th = json.loads((run_dir / "thresholds.json").read_text())
    model = load(run_dir / "best.pt", device)[0]
    on, fr = infer(model, decode_audio(Path(audio_path)), device)
    return decode(on, fr, th["onset_thr"], th["frame_thr"])
