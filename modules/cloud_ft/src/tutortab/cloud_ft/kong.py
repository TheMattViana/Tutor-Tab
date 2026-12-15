"""Clean PyTorch reimplementation of the Kong et al. (2021) high-resolution piano transcription note model
("High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times", IEEE/ACM TASLP 2021),
written so that it loads the published MAESTRO checkpoint and can be fine-tuned on guitar.

Architecture as published in the reference code (github.com/qiuqiangkong/piano_transcription_inference, MIT licence,
Copyright (c) Qiuqiang Kong): 16 kHz input, 2048-point Hann STFT, hop 160 (100 frames/s), 229 log-mel bins
(30 Hz - 8 kHz), BatchNorm over mel bins, then four identical CRNN acoustic models (4 conv blocks 48-64-96-128 with
frequency-only average pooling, Linear 1792->768, 2-layer BiGRU 256) for frame, onset regression, offset regression and
velocity, and two fusion BiGRUs (onset <- onset + sqrt(onset) * velocity; frame <- frame + onset + offset).
Weights: zenodo.org/records/4034264 (CC BY 4.0), file CRNN_note_F1=0.9677_pedal_F1=0.9186.pth (md5 below).

Differences from the reference code (none change the function of the loaded weights):
  * the STFT is torch.stft instead of torchlibrosa's conv STFT (same Hann window, centre, reflect padding, power 2);
  * every head returns logits (sigmoid applied by the caller / inside the fusion exactly where the original applies
    it), so the training loss can use BCE-with-logits under mixed precision;
  * the pedal model is not built (its keys are ignored when loading).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
FPS = 100
HOP = SR // FPS
N_FFT = 2048
MEL_BINS = 229
FMIN, FMAX = 30.0, SR / 2
CLASSES = 88
BEGIN_NOTE = 21                 # key 0 = MIDI 21 (A0)
CKPT_URL = "https://zenodo.org/records/4034264/files/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth?download=1"
CKPT_MD5 = "22b961b77c1878239fec963362097045"
CKPT_NAME = "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"


# --------------------------------------------------------------------------- mel filterbank (Slaney, as librosa)
def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=MEL_BINS, fmin=FMIN, fmax=FMAX) -> np.ndarray:
    """(n_fft // 2 + 1, n_mels) Slaney-style, Slaney-normalised mel weights (= librosa.filters.mel(...).T)."""
    fftfreqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.T.astype(np.float32)


class LogMel(nn.Module):
    """Waveform (B, L) -> log-mel (B, 1, T, 229), T = L // 160 + 1. Always computed in float32."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True), persistent=False)
        self.register_buffer("melW", torch.from_numpy(mel_filterbank()))     # key matches the checkpoint's

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            S = torch.stft(x, N_FFT, hop_length=HOP, win_length=N_FFT, window=self.window, center=True,
                           pad_mode="reflect", return_complex=True)
            P = S.real ** 2 + S.imag ** 2                       # (B, F, T)
            mel = torch.matmul(P.transpose(1, 2), self.melW.float())   # (B, T, 229)
            return (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, None]


# --------------------------------------------------------------------------- network
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, momentum):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout, momentum=momentum)
        self.bn2 = nn.BatchNorm2d(cout, momentum=momentum)
        for c in (self.conv1, self.conv2):
            nn.init.xavier_uniform_(c.weight)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=(1, 2))


class AcousticModel(nn.Module):
    """AcousticModelCRnn8Dropout: conv x4 -> Linear 1792->768 -> BiGRU(2 x 256) -> Linear 512->88 (logits)."""

    def __init__(self, classes=CLASSES, midfeat=1792, momentum=0.01):
        super().__init__()
        self.conv_block1 = ConvBlock(1, 48, momentum)
        self.conv_block2 = ConvBlock(48, 64, momentum)
        self.conv_block3 = ConvBlock(64, 96, momentum)
        self.conv_block4 = ConvBlock(96, 128, momentum)
        self.fc5 = nn.Linear(midfeat, 768, bias=False)
        self.bn5 = nn.BatchNorm1d(768, momentum=momentum)
        self.gru = nn.GRU(768, 256, num_layers=2, bias=True, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, classes, bias=True)

    def forward(self, x):
        for blk in (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4):
            x = F.dropout(blk(x), p=0.2, training=self.training)
        x = x.transpose(1, 2).flatten(2)                       # (B, T, C * F)
        x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
        x = F.dropout(x, p=0.5, training=self.training)
        x, _ = self.gru(x)
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc(x)                                      # logits (B, T, 88)


class KongNoteModel(nn.Module):
    """Regress_onset_offset_frame_velocity_CRNN with logit outputs. forward(wav (B, L)) -> dict of (B, T, 88) logits:
    onset (fused regression onset), offset, frame (fused), velocity."""

    def __init__(self, momentum=0.01):
        super().__init__()
        self.logmel_extractor = LogMel()
        self.bn0 = nn.BatchNorm2d(MEL_BINS, momentum=momentum)
        self.frame_model = AcousticModel(momentum=momentum)
        self.reg_onset_model = AcousticModel(momentum=momentum)
        self.reg_offset_model = AcousticModel(momentum=momentum)
        self.velocity_model = AcousticModel(momentum=momentum)
        self.reg_onset_gru = nn.GRU(CLASSES * 2, 256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, CLASSES, bias=True)
        self.frame_gru = nn.GRU(CLASSES * 3, 256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.frame_fc = nn.Linear(512, CLASSES, bias=True)

    def forward(self, wav):
        x = self.logmel_extractor(wav)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        frame_p = torch.sigmoid(self.frame_model(x))
        onset_p = torch.sigmoid(self.reg_onset_model(x))
        offset_l = self.reg_offset_model(x)
        velocity_l = self.velocity_model(x)
        velocity_p = torch.sigmoid(velocity_l)
        h = torch.cat((onset_p, (onset_p ** 0.5) * velocity_p.detach()), dim=2)
        h, _ = self.reg_onset_gru(h)
        onset_l = self.reg_onset_fc(F.dropout(h, p=0.5, training=self.training))
        h = torch.cat((frame_p, torch.sigmoid(onset_l).detach(), torch.sigmoid(offset_l).detach()), dim=2)
        h, _ = self.frame_gru(h)
        frame_l = self.frame_fc(F.dropout(h, p=0.5, training=self.training))
        return {"onset": onset_l, "offset": offset_l, "frame": frame_l, "velocity": velocity_l}

    # ----------------------------------------------------------------- parameter groups for fine-tuning
    HEAD_PREFIXES = ("reg_onset_gru", "reg_onset_fc", "frame_gru", "frame_fc", "frame_model.fc", "reg_onset_model.fc",
                     "reg_offset_model.fc")

    def param_groups(self, lr_backbone: float, lr_head: float, freeze_velocity: bool = True):
        """Two groups: the output layers (heads) at lr_head, everything else at lr_backbone. The velocity model has
        no guitar targets; with freeze_velocity it keeps its (pretrained or initial) weights."""
        head, back = [], []
        for n, p in self.named_parameters():
            if n.startswith("velocity_model"):
                p.requires_grad_(not freeze_velocity)
                if freeze_velocity:
                    continue
            (head if n.startswith(self.HEAD_PREFIXES) else back).append(p)
        return [{"params": back, "lr": lr_backbone, "name": "backbone", "base_lr": lr_backbone},
                {"params": head, "lr": lr_head, "name": "head", "base_lr": lr_head}]

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.velocity_model.parameters()):
            self.velocity_model.eval()             # frozen branch: keep its BatchNorm statistics fixed
        return self


def note_state_dict(ck: dict) -> dict:
    """The note-model state dict from a published checkpoint ({'model': {'note_model': ..., 'pedal_model': ...}} or a
    flat 'note_model.'-prefixed dict). torchlibrosa's STFT kernels are dropped (recomputed with torch.stft)."""
    m = ck.get("model", ck)
    if "note_model" in m and isinstance(m["note_model"], dict):
        sd = dict(m["note_model"])
    else:
        sd = {k[len("note_model."):]: v for k, v in m.items() if k.startswith("note_model.")} or dict(m)
    return {k: v for k, v in sd.items() if not k.startswith("spectrogram_extractor.")}


def load_pretrained(model: KongNoteModel, path: str) -> dict:
    """Load the published weights into `model`; raises if any network weight is missing. Returns the counts and the
    ignored (unexpected) keys."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = note_state_dict(ck)
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]
    if missing:
        raise RuntimeError(f"checkpoint lacks {len(missing)} weights, e.g. {missing[:5]}")
    return {"missing": missing, "unexpected": list(res.unexpected_keys), "loaded": len(sd)}


def md5sum(path: str) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download_checkpoint(dest: str) -> str:
    """Download the published checkpoint (Zenodo) to `dest` once, verified by md5. Used inside Colab only."""
    import os
    import urllib.request
    if os.path.exists(dest) and md5sum(dest) == CKPT_MD5:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    urllib.request.urlretrieve(CKPT_URL, tmp)
    got = md5sum(tmp)
    if got != CKPT_MD5:
        raise RuntimeError(f"checkpoint md5 {got} != {CKPT_MD5}")
    os.replace(tmp, dest)
    return dest


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def frames_of(n_samples: int) -> int:
    return n_samples // HOP + 1


def key_range(midi_lo: int, midi_hi: int) -> slice:
    return slice(midi_lo - BEGIN_NOTE, midi_hi - BEGIN_NOTE + 1)

