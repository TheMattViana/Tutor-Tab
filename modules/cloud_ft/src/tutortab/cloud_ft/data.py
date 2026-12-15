"""Pack reading, training crops and targets for fine-tuning the Kong note model on guitar (no repo access needed).

Pack layout (written by scripts/cloud_pack.py):
  items.jsonl           one item per line: id, kind (lesson | guitarset), split (train | dev), grade, channel, style,
                        audio (relative path), segments [[t0, t1, sample_offset], ...] in original video time, spans
  labels/<id>.npz       t (training onset, s), t_ref (reference onset, s), pitch, dur (s, NaN = unknown),
                        tol_s (onset tolerance, s), ignore (bool)
  audio/<id>.flac       16 kHz mono: the item's segments concatenated
  backing/<id>/<stem>.flac + backing.json   train-side band-mix backing stems (optional)
After `prepare()` every FLAC is decoded once to audio_npy/<id>.npy (int16) on the local disk and read by memory map.

The sampling recipe mirrors scripts/train_listen.py (CropSampler, condition r6_cleanAB_big25_lab3): with probability
p_lesson a lesson crop (span-length weighted video, then span, crop centred around it; pitch shift +-1 w.p. .3 or
-5..-2 w.p. .15; EQ w.p. .4; random gain), otherwise a GuitarSet crop (shift -2..2 w.p. .6, else -7..-3 w.p. .35;
full augmentation chain without speech); then band mix w.p. p_bandmix for GuitarSet and grade-A lesson crops.
With a sep_bank in the pack, a sample is first drawn from the bank w.p. p_sep_bank (default p_bandmix), used as stored
unless sep_bank_aug is on (CropSampler.sep_bank_crop). Lesson frame supervision: build_targets / lesson_frame_mode.
With a MoisesDB pack (MoisesPack, --moises-pack) and p_moises > 0, a sample is first drawn from it w.p. p_moises:
guitar stem + same-song backing at a random level, clean-stem pseudo-labels as GuitarSet-style targets.
Every sample is a pure function of (seed, sample index), so a resumed run continues the same data stream.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from . import aug as la

SR = 16000


# --------------------------------------------------------------------------- pack
def read_items(pack: Path) -> list[dict]:
    return [json.loads(l) for l in (Path(pack) / "items.jsonl").read_text().splitlines() if l.strip()]


def load_labels(pack: Path, vid: str) -> list[dict]:
    z = np.load(Path(pack) / "labels" / f"{vid}.npz")
    out = []
    for t, tr, p, d, tol, ig in zip(z["t"], z["t_ref"], z["pitch"], z["dur"], z["tol_s"], z["ignore"]):
        n = {"t": float(t), "t_ref": float(tr), "pitch": int(p), "dur": None if np.isnan(d) else float(d)}
        if tol > 0:
            n["tol_s"] = float(tol)
        if ig:
            n["ignore"] = True
        out.append(n)
    return out


def prepare(pack: Path, work: Path, log=print) -> None:
    """Decode every FLAC in the pack to int16 .npy under `work` (once; skips files already decoded)."""
    import soundfile as sf
    pack, work = Path(pack), Path(work)
    srcs = sorted((pack / "audio").glob("*.flac")) + sorted((pack / "backing").glob("*/*.flac"))
    n_new = 0
    for i, f in enumerate(srcs):
        rel = f.relative_to(pack).with_suffix(".npy")
        out = work / "audio_npy" / rel
        if out.exists():
            continue
        x, sr = sf.read(f, dtype="int16", always_2d=False)
        assert sr == SR, (f, sr)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, x)
        os.replace(tmp, out)
        n_new += 1
        if n_new % 100 == 0:
            log(f"decoded {i + 1}/{len(srcs)}")
    log(f"audio ready: {len(srcs)} files ({n_new} decoded now)")


class Pack:
    """Items + labels + memory-mapped audio of a pack (after prepare)."""

    def __init__(self, pack: Path, work: Path):
        self.pack, self.work = Path(pack), Path(work)
        self.meta = json.loads((self.pack / "pack.json").read_text())
        self.items = read_items(self.pack)
        for it in self.items:
            it["notes"] = load_labels(self.pack, it["id"])
        self._mm = {}
        bj = self.pack / "backing" / "backing.json"
        self.backing = json.loads(bj.read_text())["sources"] if bj.exists() else []
        sb_go = self.pack / "sep_bank" / "go.npy"
        sb_meta = self.pack / "sep_bank" / "meta.jsonl"
        if sb_go.exists() and sb_meta.exists():
            self.sep_bank_meta = [json.loads(l) for l in sb_meta.read_text().splitlines() if l.strip()]
            self.sep_bank_go = np.load(sb_go, mmap_mode="r")
        else:
            self.sep_bank_meta = []
            self.sep_bank_go = None

    def audio(self, it) -> np.ndarray:
        k = it["id"]
        if k not in self._mm:
            self._mm[k] = np.load(self.work / "audio_npy" / Path(it["audio"]).with_suffix(".npy"), mmap_mode="r")
        return self._mm[k]

    def read(self, it, t0: float, n: int) -> np.ndarray:
        """n samples starting at original time t0 (float32 in [-1, 1]); zeros outside the stored segments."""
        x = self.audio(it)
        out = np.zeros(n, np.float32)
        a0 = int(round(t0 * SR))
        for s0, s1, off in it["segments"]:
            g0, g1 = int(round(s0 * SR)), int(round(s0 * SR)) + int(round((s1 - s0) * SR))
            lo, hi = max(a0, g0), min(a0 + n, g1)
            if hi > lo:
                src = off + (lo - g0)
                seg = np.asarray(x[src: src + (hi - lo)], np.float32) / 32768.0
                out[lo - a0: lo - a0 + len(seg)] = seg
        return out

    def stem(self, src: dict, name: str) -> np.ndarray:
        k = ("backing", src["id"], name)
        if k not in self._mm:
            self._mm[k] = np.load(self.work / "audio_npy" / "backing" / src["id"] / f"{name}.npy", mmap_mode="r")
        return self._mm[k]

    def split(self, split: str, kind: str | None = None) -> list[dict]:
        return [it for it in self.items if it["split"] == split and (kind is None or it["kind"] == kind)]


# --------------------------------------------------------------------------- targets
def crop_notes(notes, t0, length_s, a=1.0, semitones=0, margin_s=0.5):
    out = []
    for n in notes:
        t = (n["t"] - t0) / a
        if -margin_s <= t <= length_s:
            m = dict(n, t=t, pitch=n["pitch"] + semitones)
            if m.get("dur") is not None:
                m["dur"] = n["dur"] / a
            out.append(m)
    return out


def crop_spans(spans, t0, length_s, a=1.0):
    out = []
    for s0, s1 in spans:
        u0, u1 = (s0 - t0) / a, (s1 - t0) / a
        if u1 >= 0 and u0 <= length_s:
            out.append([max(0.0, u0), min(length_s, u1)])
    return out


LESSON_FRAME_MODES = ("onset_only", "neg_after_decay", "mask_until_next")


def resolve_lesson_frame_mode(lesson_frame_mode: str | None, lesson_neg_frame: bool) -> str:
    """None keeps the historical flag semantics: lesson_neg_frame=False -> onset_only, True -> neg_after_decay."""
    if lesson_frame_mode is None:
        return "neg_after_decay" if lesson_neg_frame else "onset_only"
    if lesson_frame_mode not in LESSON_FRAME_MODES:
        raise ValueError(f"lesson_frame_mode {lesson_frame_mode!r} not in {LESSON_FRAME_MODES}")
    return lesson_frame_mode


def build_targets(notes, spans, n_frames: int, kind: str, midi_lo: int, midi_hi: int, fps: float = 100.0,
                  J: int = 5, sustain_s: float = 0.05, lesson_neg_frame: bool = False,
                  decay_mask_s: float = 0.6, lesson_frame_mode: str | None = None,
                  lesson_sustain_cap_s: float = 3.0) -> dict:
    """Kong-style regression targets (T, P) with loss masks, P = midi_hi - midi_lo + 1.

    onset/offset: triangle 1 - |frame time - event time| / (J frames) (wider for labels with a larger tolerance);
    frame: 1 while the note sounds. GuitarSet: everything inside the crop counts. Lessons (printed-tab references
    without reliable note ends): onsets count inside the labelled spans; frame targets positive for `sustain_s` after
    each onset. Lesson frame supervision outside that window follows `lesson_frame_mode`
    (None = derived from `lesson_neg_frame`, see resolve_lesson_frame_mode):
      onset_only       frame loss only on the `sustain_s` positives (old default)
      neg_after_decay  non-sounding pitches/frames inside spans negative, masking only the `[sustain_s, decay_mask_s]`
                       tail after each onset (old `lesson_neg_frame=True`)
      mask_until_next  inside spans every pitch/frame is negative, except after each labelled onset of a pitch: the
                       frame loss is masked from the end of the positive window until the earliest of the next labelled
                       onset on that pitch, the note's `dur` end (when the label has one), `lesson_sustain_cap_s`, or
                       the end of the labelled span the note sounds in. `ignore` notes open the same masked window
                       (no positive). Positive windows of other onsets always stay supervised."""
    mode = resolve_lesson_frame_mode(lesson_frame_mode, lesson_neg_frame)
    if mode == "mask_until_next" and kind != "guitarset":
        return _build_targets_mask_until_next(notes, spans, n_frames, midi_lo, midi_hi, fps, J, sustain_s,
                                              lesson_sustain_cap_s)
    # (only GuitarSet reaches here in mask_until_next: it then masks the frame loss at ignore notes, as neg_after_decay)
    lesson_neg_frame = mode in ("neg_after_decay", "mask_until_next")
    T, P = n_frames, midi_hi - midi_lo + 1
    dt = 1.0 / fps
    inside = np.zeros(T, bool)
    for a, b in spans:
        inside[max(0, int(math.floor(a * fps))): min(T, int(math.ceil(b * fps)) + 1)] = True
    on_t = np.zeros((T, P), np.float32)
    off_t = np.zeros((T, P), np.float32)
    fr_t = np.zeros((T, P), np.float32)
    on_m = np.repeat(inside[:, None], P, axis=1).astype(np.float32)
    gs = kind == "guitarset"
    fr_m = on_m.copy() if (gs or lesson_neg_frame) else np.zeros((T, P), np.float32)
    off_m = on_m.copy() if gs else np.zeros((T, P), np.float32)
    frames = np.arange(T) * dt

    def tri(t, w_frames):
        lo, hi = max(0, int(math.floor(t * fps)) - w_frames), min(T, int(math.ceil(t * fps)) + w_frames + 1)
        if hi <= lo:
            return lo, hi, None
        return lo, hi, np.clip(1.0 - np.abs(frames[lo:hi] - t) / (w_frames * dt), 0.0, 1.0)

    for n in notes:
        i = n["pitch"] - midi_lo
        if not 0 <= i < P:
            continue
        w = max(J, int(math.ceil(n.get("tol_s", 0.0) * fps - 1e-9)))
        lo, hi, v = tri(n["t"], w)
        if n.get("ignore"):
            on_m[lo:hi, i] = 0.0
            if lesson_neg_frame:
                fr_m[lo:hi, i] = 0.0
            continue
        if v is not None:
            on_t[lo:hi, i] = np.maximum(on_t[lo:hi, i], v)
        c = int(round(n["t"] * fps))
        if gs:
            e = n["t"] + (n.get("dur") or 0.0)
            fr_t[max(0, c): max(0, min(T, max(int(round(e * fps)), c + 1))), i] = 1.0
            lo2, hi2, v2 = tri(e, J)
            if v2 is not None:
                off_t[lo2:hi2, i] = np.maximum(off_t[lo2:hi2, i], v2)
        else:
            lo2, hi2 = max(0, c), max(0, min(T, c + int(round(sustain_s * fps)) + 1))
            if lesson_neg_frame:
                # Mask ambiguous decay tail [hi2, c + decay_mask_s] unless another onset sets it positive
                dec_hi = max(hi2, min(T, c + int(round(decay_mask_s * fps)) + 1))
                fr_m[hi2:dec_hi, i] = np.where(fr_t[hi2:dec_hi, i] > 0.5, 1.0, 0.0)
            fr_t[lo2:hi2, i] = 1.0
            fr_m[lo2:hi2, i] = 1.0
    return {"onset": on_t, "onset_m": on_m, "offset": off_t, "offset_m": off_m, "frame": fr_t, "frame_m": fr_m}


def _build_targets_mask_until_next(notes, spans, n_frames, midi_lo, midi_hi, fps, J, sustain_s, cap_s) -> dict:
    """Lesson targets for lesson_frame_mode='mask_until_next' (see build_targets). Onset/offset targets and masks are
    identical to the other lesson modes; only the frame mask differs. Order independent: all masked windows are cut
    first, then every positive window is written (so a re-attack's 50 ms positives always stay supervised)."""
    T, P = n_frames, midi_hi - midi_lo + 1
    dt = 1.0 / fps
    inside = np.zeros(T, bool)
    for a, b in spans:
        inside[max(0, int(math.floor(a * fps))): min(T, int(math.ceil(b * fps)) + 1)] = True
    on_t = np.zeros((T, P), np.float32)
    off_t = np.zeros((T, P), np.float32)
    fr_t = np.zeros((T, P), np.float32)
    on_m = np.repeat(inside[:, None], P, axis=1).astype(np.float32)
    fr_m = on_m.copy()
    off_m = np.zeros((T, P), np.float32)
    frames = np.arange(T) * dt
    sus = int(round(sustain_s * fps))
    cap = int(round(cap_s * fps))

    def tri(t, w_frames):
        lo, hi = max(0, int(math.floor(t * fps)) - w_frames), min(T, int(math.ceil(t * fps)) + w_frames + 1)
        if hi <= lo:
            return lo, hi, None
        return lo, hi, np.clip(1.0 - np.abs(frames[lo:hi] - t) / (w_frames * dt), 0.0, 1.0)

    def span_end(c):
        """First frame at/after max(0, c) that leaves the labelled span the note sounds in (leading frames outside
        spans, e.g. a note just before a span starts, are skipped)."""
        f = max(0, c)
        while f < T and not inside[f]:
            f += 1
        while f < T and inside[f]:
            f += 1
        return f

    by_pitch: dict[int, list[int]] = {}
    for n in notes:
        i = n["pitch"] - midi_lo
        if 0 <= i < P:
            by_pitch.setdefault(i, []).append(int(round(n["t"] * fps)))
    for v in by_pitch.values():
        v.sort()
    pos = []
    for n in notes:
        i = n["pitch"] - midi_lo
        if not 0 <= i < P:
            continue
        w = max(J, int(math.ceil(n.get("tol_s", 0.0) * fps - 1e-9)))
        lo, hi, v = tri(n["t"], w)
        c = int(round(n["t"] * fps))
        ign = bool(n.get("ignore"))
        if ign:
            on_m[lo:hi, i] = 0.0
            fr_m[lo:hi, i] = 0.0
            m0 = max(0, c)
        else:
            if v is not None:
                on_t[lo:hi, i] = np.maximum(on_t[lo:hi, i], v)
            m0 = max(0, min(T, c + sus + 1))
            pos.append((i, max(0, c), max(0, min(T, c + sus + 1))))
        later = [x for x in by_pitch[i] if x > c]
        m1 = min(c + cap, span_end(c), T)
        if later:
            m1 = min(m1, later[0])
        if n.get("dur") is not None:
            m1 = min(m1, max(m0, int(round((n["t"] + n["dur"]) * fps))))
        if m1 > m0:
            fr_m[m0:m1, i] = 0.0
    for i, a, b in pos:
        fr_t[a:b, i] = 1.0
        fr_m[a:b, i] = 1.0
    return {"onset": on_t, "onset_m": on_m, "offset": off_t, "offset_m": off_m, "frame": fr_t, "frame_m": fr_m}


# --------------------------------------------------------------------------- sampler
DEFAULT_RECIPE = dict(crop_s=5.0, p_lesson=0.35, p_bandmix=0.25, bandmix_lo_db=-12.0, bandmix_hi_db=6.0,
                      stem_jitter_db=6.0, p_shift_gs=0.6, p_low_gs=0.35, p_shift_lesson=0.3, p_low_lesson=0.15,
                      J=5, sustain_s=0.05, lesson_neg_frame=False, decay_mask_s=0.6,
                      # added 2026-12-08; the defaults reproduce the earlier behaviour exactly
                      lesson_frame_mode=None,      # None: from lesson_neg_frame; else one of LESSON_FRAME_MODES
                      lesson_sustain_cap_s=3.0,    # mask_until_next: longest masked ring after a lesson onset
                      p_sep_bank=None,             # share of samples drawn from the sep_bank (None: p_bandmix)
                      sep_bank_aug=False,          # augment sep_bank clips (offset, pitch shift, EQ, gain)
                      sep_bank_shift_s=0.5,        # sep_bank_aug: offset range beyond the stored clip (zero padded)
                      sep_bank_p_shift=0.4,        # sep_bank_aug: probability of a pitch shift
                      sep_bank_semitones=(-2, -1, 1, 2),  # candidates; only those that fit the stored clip are used
                      sep_bank_p_eq=0.4,           # sep_bank_aug: probability of random_eq
                      # added 2026-12-09: MoisesDB real-band pack (MoisesPack); p_moises=0 keeps the earlier stream
                      p_moises=0.0,                # share of samples drawn from the MoisesDB pack (needs --moises-pack)
                      moises_lo_db=-14.0,          # guitar-to-backing level (active RMS), uniform in [lo, hi] dB
                      moises_hi_db=4.0,            # (natural MoisesDB level: median -8, p10 -13, p90 -4.5 dB)
                      moises_p_solo=0.1,           # MoisesDB crop with no backing (guitar stem alone)
                      moises_p_active=0.9,         # crop centred inside a guitar-active region (else anywhere)
                      moises_frame_mode="auto")    # full: GuitarSet rule (frames over the pseudo-label dur, offsets);
                                                   # onset: lesson mask_until_next with durations dropped (frame
                                                   # positives 50 ms, ring masked; no offsets); auto: full for
                                                   # tracks with dur_ok, onset for the others


# --------------------------------------------------------------------------- MoisesDB real-band pack
def prepare_moises(pack: Path, work: Path, log=print) -> None:
    """Decode a MoisesDB pack's FLACs (audio/, backing/) to int16 .npy under work/moises_npy/<pack name>/ (once)."""
    import soundfile as sf
    pack, work = Path(pack), Path(work)
    base = work / "moises_npy" / pack.name
    srcs = sorted((pack / "audio").glob("*.flac")) + sorted((pack / "backing").glob("*.flac"))
    n_new = 0
    for f in srcs:
        out = base / f.relative_to(pack).with_suffix(".npy")
        if out.exists():
            continue
        x, sr = sf.read(f, dtype="int16", always_2d=False)
        assert sr == SR, (f, sr)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, x)
        os.replace(tmp, out)
        n_new += 1
    log(f"moises audio ready: {len(srcs)} files ({n_new} decoded now)")


class MoisesPack:
    """MoisesDB real-band pack (scripts/moises_pack.py): per track a guitar-only stem, the same song's backing
    (all other stems) and pseudo-labels from the solo-path Kong teacher on the clean guitar stem. Only split=train
    tracks with train_ok are sampled; split=dev tracks are held out."""

    def __init__(self, pack: Path, work: Path, skip_short: bool = False):
        self.pack, self.work = Path(pack), Path(work)
        self.meta = json.loads((self.pack / "pack.json").read_text())
        self.items = [it for it in read_items(self.pack) if it["split"] == "train" and it.get("train_ok", True)
                      and not (skip_short and not it.get("dur_ok", True))]
        for it in self.items:
            it["notes"] = load_labels(self.pack, it["id"])
        self._mm = {}

    def wav(self, it, which: str) -> np.ndarray:
        k = (it["id"], which)
        if k not in self._mm:
            rel = Path(it["audio" if which == "audio" else "backing"]).with_suffix(".npy")
            self._mm[k] = np.load(self.work / "moises_npy" / self.pack.name / rel, mmap_mode="r")
        return self._mm[k]

    def read(self, it, which: str, t0: float, n: int) -> np.ndarray:
        x = self.wav(it, which)
        a0 = int(round(t0 * SR))
        out = np.zeros(n, np.float32)
        lo, hi = max(0, a0), min(len(x), a0 + n)
        if hi > lo:
            out[lo - a0: hi - a0] = np.asarray(x[lo:hi], np.float32) / 32768.0
        return out


class CropSampler:
    def __init__(self, pack: Pack, recipe: dict, midi_lo: int, midi_hi: int, seed: int, fps: float = 100.0,
                 moises: MoisesPack | None = None):
        self.p, self.r, self.seed = pack, dict(DEFAULT_RECIPE, **recipe), seed
        self.moises = moises if (moises is not None and moises.items and float(self.r["p_moises"]) > 0) else None
        if self.moises is not None:
            self._mo_w = np.array([max(1.0, it.get("active_s", it["duration_s"])) for it in self.moises.items], float)
        self.midi_lo, self.midi_hi, self.fps = midi_lo, midi_hi, fps
        self.les = pack.split("train", "lesson")
        self.gs = pack.split("train", "guitarset")
        self.L = int(self.r["crop_s"] * SR)
        self.n_frames = self.L // int(SR / fps) + 1
        self._les_w = np.array([sum(b - a for a, b in d["spans"]) for d in self.les], float)
        self._gs_w = np.array([d["duration_s"] for d in self.gs], float)
        self.backing = [b for b in pack.backing if b.get("side", "train") == "train"] if self.r["p_bandmix"] > 0 else []
        self.p_sep_bank = self.r["p_bandmix"] if self.r.get("p_sep_bank") is None else float(self.r["p_sep_bank"])
        self.use_sep_bank = bool(pack.sep_bank_meta) and self.p_sep_bank > 0

    def __len__(self):
        return 1 << 40

    def _targets(self, notes, spans, kind):
        r = self.r
        return build_targets(notes, spans, self.n_frames, kind, self.midi_lo, self.midi_hi, self.fps, r["J"],
                             r["sustain_s"], lesson_neg_frame=bool(r.get("lesson_neg_frame", False)),
                             decay_mask_s=float(r.get("decay_mask_s", 0.6)),
                             lesson_frame_mode=r.get("lesson_frame_mode"),
                             lesson_sustain_cap_s=float(r.get("lesson_sustain_cap_s", 3.0)))

    def sep_bank_crop(self, bi: int, rng) -> tuple[np.ndarray, list, list]:
        """sep_bank_aug: an augmented crop of bank clip `bi` -> (wav, notes, spans), labels moved with the audio.

        Pitch shift s (w.p. sep_bank_p_shift, drawn from the sep_bank_semitones that fit: reading crop * 2**(s/12)
        source seconds must not need more than the stored clip, so for clips of exactly the crop length only downward
        shifts qualify), then a source offset uniform in [-sep_bank_shift_s, stored - needed + sep_bank_shift_s]
        (zero padding outside the stored clip; spans are cut to the stored audio so padding is never supervised),
        then random_eq w.p. sep_bank_p_eq, then peak normalisation and random gain as for lesson crops."""
        r, crop = self.r, self.r["crop_s"]
        row = self.p.sep_bank_meta[bi]
        x = np.asarray(self.p.sep_bank_go[bi], np.float32)
        Ls = len(x)
        s = 0
        if rng.random() < r["sep_bank_p_shift"]:
            ok = [int(k) for k in r["sep_bank_semitones"] if int(k) != 0
                  and int(math.ceil(self.L * 2.0 ** (k / 12.0))) <= Ls]
            if ok:
                s = ok[int(rng.integers(len(ok)))]
        n_src = int(math.ceil(self.L * 2.0 ** (s / 12.0)))
        pad = int(round(float(r["sep_bank_shift_s"]) * SR))
        o = int(rng.integers(-pad, max(-pad, Ls - n_src + pad) + 1))
        seg = np.zeros(n_src, np.float32)
        lo, hi = max(0, o), min(Ls, o + n_src)
        if hi > lo:
            seg[lo - o: hi - o] = x[lo:hi]
        wav, fa = la.pitch_shift_crop(seg, 0, self.L, s)
        t0 = o / SR
        notes = crop_notes(row.get("notes") or [], t0, crop, fa, s)
        src_spans = [[max(0.0, a), min(Ls / SR, b)] for a, b in (row.get("spans") or [[0.0, Ls / SR]])]
        spans = crop_spans([sp for sp in src_spans if sp[1] > sp[0]], t0, crop, fa)
        if rng.random() < r["sep_bank_p_eq"]:
            wav = la.random_eq(wav, rng)
        wav = (wav / (np.max(np.abs(wav)) + 1e-9) * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
        return wav, notes, spans

    def moises_crop(self, rng) -> tuple[np.ndarray, list, list, dict]:
        """A MoisesDB crop -> (wav, notes, spans): track weighted by guitar-active seconds; t0 centred in an active
        region w.p. moises_p_active; the same pitch shift (w.p. .3, +-1/+-2) for guitar and backing, labels moved;
        guitar EQ w.p. .3; backing (same song, same time) EQ w.p. .5 at a guitar-to-backing level uniform in
        [moises_lo_db, moises_hi_db] (none w.p. moises_p_solo); bus w.p. .5; peak normalisation + random gain.
        Targets use the GuitarSet rule (onset, frame over the pseudo-label duration, offset; whole crop counts)."""
        r, crop, mp = self.r, self.r["crop_s"], self.moises
        it = mp.items[rng.choice(len(mp.items), p=self._mo_w / self._mo_w.sum())]
        s = int(rng.choice([-2, -1, 1, 2])) if rng.random() < 0.3 else 0
        a = 2.0 ** (s / 12.0)
        span_s = crop * a
        act = it.get("active") or []
        if act and rng.random() < r["moises_p_active"]:
            w = np.array([b - a0 for a0, b in act], float)
            a0, b = act[rng.choice(len(act), p=w / w.sum())]
            c = float(rng.uniform(a0, b))
            t0 = c - span_s * float(rng.uniform(0.2, 0.8))
        else:
            t0 = float(rng.uniform(0, max(0.0, it["duration_s"] - span_s)))
        t0 = max(0.0, min(t0, max(0.0, it["duration_s"] - span_s)))
        n_src = int(math.ceil(self.L * a))
        g, _ = la.pitch_shift_crop(mp.read(it, "audio", t0, n_src), 0, self.L, s)
        notes = crop_notes(it["notes"], t0, crop, a, s)
        spans = [[0.0, min(crop, (it["duration_s"] - t0) / a)]]
        if rng.random() < 0.3:
            g = la.random_eq(g, rng)
        y = g
        if rng.random() >= r["moises_p_solo"]:
            bk, _ = la.pitch_shift_crop(mp.read(it, "backing", t0, n_src), 0, self.L, s)
            if rng.random() < 0.5:
                bk = la.random_eq(bk, rng)
            L = float(rng.uniform(r["moises_lo_db"], r["moises_hi_db"]))
            gr, br = la.active_rms(g), la.active_rms(bk)
            if gr > 0 and br > 0:
                y = g + bk * (gr / br * 10 ** (-L / 20))
            elif gr <= 0:
                y = g + bk
        if rng.random() < 0.5:
            y = la.apply_bus(y, rng)
        y = (y / (np.max(np.abs(y)) + 1e-9) * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
        return y, notes, spans, it

    def sample(self, idx: int) -> dict:
        rng = np.random.default_rng([self.seed, int(idx)])
        r, crop = self.r, self.r["crop_s"]
        if self.moises is not None and rng.random() < float(r["p_moises"]):
            wav, notes, spans, it = self.moises_crop(rng)
            mode = r.get("moises_frame_mode", "auto")
            if mode == "auto":
                mode = "full" if it.get("dur_ok", True) else "onset"
            if mode == "onset":
                tg = build_targets([dict(n, dur=None) for n in notes], spans, self.n_frames, "lesson", self.midi_lo,
                                   self.midi_hi, self.fps, r["J"], r["sustain_s"], lesson_frame_mode="mask_until_next",
                                   lesson_sustain_cap_s=float(r.get("lesson_sustain_cap_s", 3.0)))
            elif mode == "full":
                tg = self._targets(notes, spans, "guitarset")
            else:
                raise ValueError(f"moises_frame_mode {mode!r} not in ('auto', 'full', 'onset')")
            tg["wav"] = wav.astype(np.float32)
            return tg
        if self.use_sep_bank and rng.random() < self.p_sep_bank:
            bi = int(rng.integers(len(self.p.sep_bank_meta)))
            row = self.p.sep_bank_meta[bi]
            kind = "guitarset" if row.get("kind") == "guitarset" else "lesson"
            if r.get("sep_bank_aug"):
                wav, notes, spans = self.sep_bank_crop(bi, rng)
            else:
                wav = np.asarray(self.p.sep_bank_go[bi], np.float32)
                if len(wav) < self.L:
                    wav = np.pad(wav, (0, self.L - len(wav)))
                else:
                    wav = wav[:self.L]
                notes = row.get("notes") or []
                spans = row.get("spans") or [[0.0, crop]]
            tg = self._targets(notes, spans, kind)
            tg["wav"] = wav.astype(np.float32)
            return tg
        use_les = bool(self.les) and (not self.gs or rng.random() < r["p_lesson"])
        if use_les:
            it = self.les[rng.choice(len(self.les), p=self._les_w / self._les_w.sum())]
            sw = np.array([b - a for a, b in it["spans"]])
            sp = it["spans"][rng.choice(len(it["spans"]), p=sw / sw.sum())]
            t0 = float(rng.uniform(sp[0] - crop * 0.5, max(sp[0] - crop * 0.5, sp[1] - crop * 0.5)))
            t0 = max(0.0, min(t0, it["duration_s"] - crop))
            s = int(rng.choice([-1, 1])) if rng.random() < r["p_shift_lesson"] else 0
            if rng.random() < r["p_low_lesson"]:
                s = int(rng.integers(-5, -1))
            wav, fa = self._shifted(it, t0, s)
            notes = crop_notes(it["notes"], t0, crop, fa, s)
            spans = crop_spans(it["spans"], t0, crop, fa)
            kind = "lesson"
            if rng.random() < 0.4:
                wav = la.random_eq(wav, rng)
            wav = (wav / (np.max(np.abs(wav)) + 1e-9) * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)
        else:
            it = self.gs[rng.choice(len(self.gs), p=self._gs_w / self._gs_w.sum())]
            s = int(rng.integers(-2, 3)) if rng.random() < r["p_shift_gs"] else 0
            if s == 0 and rng.random() < r["p_low_gs"]:
                s = int(rng.integers(-7, -2))
            fa = 2.0 ** (s / 12.0)
            t0 = float(rng.uniform(0, max(0.0, it["duration_s"] - crop * fa)))
            wav, fa = self._shifted(it, t0, s)
            notes = crop_notes(it["notes"], t0, crop, fa, s)
            spans = [[0.0, min(crop, (it["duration_s"] - t0) / fa)]]
            kind = "guitarset"
            wav, _ = la.augment(wav, rng, speech=None)
        if self.backing and (kind == "guitarset" or it.get("grade") == "A") and rng.random() < r["p_bandmix"]:
            wav = self.band_mix(wav, rng)
        tg = self._targets(notes, spans, kind)
        tg["wav"] = wav.astype(np.float32)
        return tg

    def _shifted(self, it, t0, s):
        a = 2.0 ** (s / 12.0)
        n_src = int(math.ceil(self.L * a))
        seg = self.p.read(it, t0, n_src)
        return la.pitch_shift_crop(seg, 0, self.L, s)

    def band_mix(self, wav, rng):
        """Crop + a train-side backing excerpt (each stem +-stem_jitter_db) at guitar-to-backing level uniform in
        [lo_db, hi_db] (active RMS), optional bus; labels unchanged. Same as train_listen.CropSampler.band_mix."""
        src = self.backing[int(rng.integers(len(self.backing)))]
        back = self._excerpt(src, len(wav), rng)
        if rng.random() < 0.5:
            back = la.random_eq(back, rng)
        L = float(rng.uniform(self.r["bandmix_lo_db"], self.r["bandmix_hi_db"]))
        gr, br = la.active_rms(wav), la.active_rms(back)
        if gr <= 0 or br <= 0:
            return wav
        y = wav + back * (gr / br * 10 ** (-L / 20))
        if rng.random() < 0.5:
            y = la.apply_bus(y, rng)
        return (y / (np.max(np.abs(y)) + 1e-9) * 10 ** (rng.uniform(-24, 0) / 20) * 0.9).astype(np.float32)

    def _excerpt(self, src, n, rng, tries=20):
        stems = {k: self.p.stem(src, k) for k in src["stems"]}
        Ls = min(len(v) for v in stems.values())
        n_src = n + 2048
        hi = max(0, Ls - n_src)
        start, best_r = 0, -1.0
        for _ in range(tries):                     # loud part: active RMS within 6 dB of the song's
            a = int(rng.uniform(0, hi)) if hi > 0 else 0
            tot = sum(np.asarray(v[a: a + n_src], np.float32) for v in stems.values()) / 32768.0
            rr = la.active_rms(tot)
            if rr >= src["rms"] * 0.5:
                start = a
                break
            if rr > best_r:
                start, best_r = a, rr
        jit = self.r["stem_jitter_db"]
        seg = sum(np.asarray(v[start: start + n], np.float32) / 32768.0 * float(10 ** (rng.uniform(-jit, jit) / 20))
                  for v in stems.values())
        if len(seg) < n:
            seg = np.tile(seg, int(np.ceil(n / max(1, len(seg)))))[:n]
        return seg.astype(np.float32)


class TorchDataset:
    """Map-style dataset over global sample indices (idx -> sample), for torch DataLoader."""

    def __init__(self, sampler: CropSampler):
        self.s = sampler

    def __len__(self):
        return 1 << 40

    def __getitem__(self, idx):
        import torch
        tg = self.s.sample(idx)
        return {k: torch.from_numpy(v) for k, v in tg.items()}
