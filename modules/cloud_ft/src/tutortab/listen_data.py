"""Listening model (note detection), data side: audio loading, label sources, label timing, frame targets.

Label sources (each yields notes {t, pitch, dur?} in *audio* time and audio pitch, plus the spans where the
labels are complete):

- GuitarSet (`guitarset_item`): exact notes from the hexaphonic pickup; the whole file is one labeled span,
  onsets and note ends are trusted.
- On-screen tab runs (`screen_item`): `fingering.screen_notes` (playhead-timed `tab_note` rows, ties and dead
  notes dropped, repeats within 30 ms dropped) -> `fingering.runs` (gaps <= 2 s, >= 8 notes). Moved to audio
  time with a per-video constant offset and tuning shift estimated against Basic Pitch (the rule of
  scripts/playing_model_screen.py). Only frames inside runs count; onsets are trusted after refinement, note
  ends are not (the sustain target is weak: only the first `SCREEN_SUSTAIN_FRAMES` after each onset).

Label timing (`refine_onsets`): every label is moved to the strongest pitch-specific onset of the audio within
+-`REFINE_WINDOW_S`, if that onset is clearly above the band's typical novelty (fixed rule, see the function);
otherwise it keeps its time and gets a wider onset tolerance in the loss. The shifts are reported per video.

Frame grid: 16 kHz audio, hop 256 samples (16 ms, 62.5 frames/s); frame f is centred on sample f * HOP.
Pitches: MIDI 40..88 (49 rows).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
HOP = 256
FPS = SR / HOP
MIDI_LO, MIDI_HI = 33, 88     # round 2: down to A1 (drop D, C#/C standard, down-tuned lessons); round 1 was 40
N_PITCH = MIDI_HI - MIDI_LO + 1

ROOT = Path(__file__).resolve().parents[2]
GH = ROOT.parent
GS_DIR = GH / "gta-features/data/guitarset"
SL_DIR = GH / "gta-printed/data/screen_labels"
GZ_SL_DIR = GH / "gta-video/data/screen_labels"      # GuitarZero2Hero lessons (cursor / red-highlight timed)
GZ_TIMING = ("cursor", "red_highlight")
GZ_MIN_CONF = 0.6
AUDIO_DIRS = [GH / "gta-features/data/audio"]
VIDEO_DIRS = [GH / "gta-video/data/video"]
BP_DIRS = [GH / "gta-printed/data/notes", GH / "gta-data/data/notes", GH / "gta-features/data/notes", ROOT / "outputs/cache/listening/bp_notes"]
GS_BP_DIR = GH / "gta-eval/outputs/cache/tab_eval/guitarset_notes"
CACHE = ROOT / "outputs/cache/listening"


def tagged(name: str) -> str:
    """Cache sub-directory name; with LISTEN_CACHE_TAG=<t> probabilities and decoded notes go to <name>_<t>, so a round on
    other label times (other windows around the labelled spans) never reuses another round's caches."""
    import os
    t = os.environ.get("LISTEN_CACHE_TAG")
    return f"{name}_{t}" if t else name

RUN_GAP_S, MIN_RUN = 2.0, 8
REFINE_WINDOW_S = 0.10
SCREEN_SUSTAIN_FRAMES = 3


def frame_of(t: float) -> int:
    return int(round(t * FPS))


def time_of(f: float) -> float:
    return f / FPS


# --------------------------------------------------------------------------- audio
def audio_source(vid: str) -> Path | None:
    """Lesson audio (m4a/webm) or, failing that, the downloaded video (mp4) of a video id."""
    for d in AUDIO_DIRS:
        for ext in (".m4a", ".webm", ".wav"):
            if (d / f"{vid}{ext}").exists():
                return d / f"{vid}{ext}"
    for d in VIDEO_DIRS:
        for ext in (".mp4", ".webm", ".mkv"):
            if (d / f"{vid}{ext}").exists() and has_audio_stream(d / f"{vid}{ext}"):
                return d / f"{vid}{ext}"
    return None


def has_audio_stream(path: Path) -> bool:
    """True if ffprobe finds an audio stream (gta-video downloads are often video-only)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "audio" in r.stdout


def decode(src: Path, sr: int = SR) -> np.ndarray:
    """Any audio/video file -> mono float32 at `sr` (ffmpeg)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def cached_audio(key: str, src: Path) -> np.ndarray:
    """Decoded 16 kHz audio, cached as float16 .npy under outputs/cache/listening/audio/ (gitignored)."""
    f = CACHE / "audio" / f"{key}.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    x = decode(src)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npy")
    np.save(tmp, x.astype(np.float16))
    tmp.rename(f)
    return x


def audio_mmap(key: str, src: Path) -> np.ndarray:
    """The cached float16 audio as a read-only memory map (decoded and cached first if needed): crops are read on
    demand and the OS page cache is shared between training processes, instead of every process holding all audio."""
    f = CACHE / "audio" / f"{key}.npy"
    if not f.exists():
        cached_audio(key, src)
    return np.load(f, mmap_mode="r")


# --------------------------------------------------------------------------- label sources
def guitarset_files() -> list[Path]:
    return sorted((GS_DIR / "annotation").glob("*.jams"))


def guitarset_item(jams: Path) -> dict:
    from .tab_io import from_guitarset_jams
    ref = from_guitarset_jams(jams)
    notes = [{"t": n["t"], "pitch": n["pitch"], "dur": n["dur"], "string": n["string"], "fret": n["fret"]}
             for n in ref["notes"]]
    dur = ref["meta"]["duration_s"]
    return {"id": jams.stem, "kind": "guitarset", "player": jams.stem[:2], "notes": notes, "spans": [[0.0, dur]],
            "duration_s": dur, "audio_src": str(GS_DIR / "audio_mono-mic" / f"{jams.stem}_mic.wav"),
            "trusted_offsets": True}


def channels() -> dict:
    import os
    if os.environ.get("LISTEN_SPLIT") == "v2":
        return channels_v2()
    ch = {}
    for line in (ROOT / "data/eval/sources/erik_eklund.tsv").read_text().splitlines():
        v = line.replace("\\t", "\t").split("\t")[0].strip()
        if v:
            ch[v] = "erik_eklund"
    for line in (ROOT / "data/eval/sources/three_kings.txt").read_text().splitlines():
        v = line.split("|")[0].strip()
        if v:
            ch[v] = "three_kings"
    return ch


SPLIT_V2 = GH / "gta-data/data/eval/split_v2.json"


def channels_v2() -> dict:
    """video id -> channel slug from the gta-data registry (three_kings, gz2h, erik_eklund kept as in v1)."""
    import csv
    import re
    f = (snapshot_dir() / "videos.csv") if snapshot_dir() else GH / "gta-data/data/registry/videos.csv"
    named = {"Three Kings of Blues": "three_kings", "GuitarZero2Hero": "gz2h", "GuitarZero2Hero Express": "gz2h",
             "Erik Eklund": "erik_eklund"}
    with open(f) as fh:
        return {r["video_id"]: named.get(r["channel"], re.sub(r"[^a-z0-9]+", "_", r["channel"].lower()).strip("_"))
                for r in csv.DictReader(fh)}


def sides() -> dict:
    """video id -> train | dev | test. Split v1 (data/eval/split.json) unless LISTEN_SPLIT=v2 (gta-data split_v2.json,
    version 2.1: song- and channel-disjoint)."""
    import os
    if os.environ.get("LISTEN_SPLIT") == "v2":
        return sides_v2()
    sp = json.loads((ROOT / "data/eval/split.json").read_text())
    return {v: k for k in ("test", "dev", "train") for v in sp[k]}


def snapshot_dir():
    """LISTEN_SNAPSHOT: a directory holding a frozen copy of the gta-data registry (videos.csv) and split_v2.json."""
    import os
    d = os.environ.get("LISTEN_SNAPSHOT")
    return Path(d) if d else None


def sides_v2() -> dict:
    f = (snapshot_dir() / "split_v2.json") if snapshot_dir() else SPLIT_V2
    return {v: d["side"] for v, d in json.loads(f.read_text())["videos"].items()}


def screen_ids() -> list[str]:
    return sorted(f.stem for f in SL_DIR.glob("*.jsonl"))


def bp_csv(vid: str) -> Path | None:
    for d in BP_DIRS:
        if (d / f"{vid}.csv").exists():
            return d / f"{vid}.csv"
    return None


def screen_runs(rows: list[dict]) -> list[list[dict]]:
    from . import fingering as fg
    return fg.runs(fg.screen_notes(rows), RUN_GAP_S, MIN_RUN)


def label_fix() -> dict:
    """LISTEN_LABEL_FIX: rule-(a) table (scripts/listen_label_fix.py) -> {video_id: row}; {} if unset."""
    import csv
    import os
    f = os.environ.get("LISTEN_LABEL_FIX")
    if not f:
        return {}
    with open(f) as fh:
        return {r["video_id"]: r for r in csv.DictReader(fh)}


SHIFT_MARGIN = 1.5     # a transposition k != 0 needs >= 1.5x the matches of k = 0 ...
SHIFT_MIN = 30         # ... and at least 30 matched notes (LISTEN_SHIFTS=wide)


def align_to_detector(true: list[dict], det: list[dict], shifts=(0, -1, -2)) -> tuple[int, float, dict]:
    """Tuning shift k (audio = tab pitch + k) and constant offset (audio = tab time + offset) that line the tab
    up with a detector's notes best (most same-pitch matches at +-50 ms within +-1 s; ties prefer k = 0)."""
    from .tab_eval import estimate_offset
    import os
    if os.environ.get("LISTEN_SHIFTS") == "wide":
        shifts = tuple(range(-5, 8))      # round 4: capo up to 7 and down-tunings to -5
    tune = {k: estimate_offset([dict(n, pitch=n["pitch"] + k) for n in true], det, max_offset=1.0, tol=0.05)
            for k in shifts}
    k = max(tune, key=lambda s: (tune[s]["matched_at_offset"], s == 0))
    if os.environ.get("LISTEN_SHIFTS") == "wide":
        m0, mk = tune[0]["matched_at_offset"], tune[k]["matched_at_offset"]
        if k != 0 and not (mk >= SHIFT_MARGIN * m0 and mk >= SHIFT_MIN):
            k = 0
    return k, tune[k]["offset_s"], {str(s): v["matched_at_offset"] for s, v in tune.items()}


def screen_item(vid: str) -> dict | None:
    """One on-screen tab video as a training/eval item (audio pitch, audio time), or None if unusable."""
    import os
    from .tab_io import notes_from_basic_pitch_csv
    rows = [json.loads(l) for l in (SL_DIR / f"{vid}.jsonl").read_text().splitlines() if l.strip()]
    rr = screen_runs(rows)
    src = audio_source(vid)
    bpf = bp_csv(vid)
    rec = {"id": vid, "kind": "screen", "channel": channels().get(vid, "other"), "side": sides().get(vid, "train"),
           "n_runs": len(rr), "n_notes": sum(len(r) for r in rr), "audio_src": str(src) if src else None,
           "bp_csv": str(bpf) if bpf else None, "trusted_offsets": False}
    if not rr or src is None or bpf is None:
        rec["usable"] = False
        return rec
    true = [n for r in rr for n in r]
    bp = notes_from_basic_pitch_csv(bpf)
    fix = label_fix().get(vid)
    if fix and fix["action"] in ("keep", "transpose"):      # rule (a) table: transposition fixed at label level
        from .tab_eval import estimate_offset
        shift = int(fix["k"])
        est = estimate_offset([dict(n, pitch=n["pitch"] + shift) for n in true], bp, max_offset=1.0, tol=0.05)
        off, check = est["offset_s"], {str(shift): est["matched_at_offset"], "label_fix": fix["action"]}
    elif os.environ.get("LISTEN_READER_SHIFT") and (SL_DIR / f"{vid}.meta.json").exists():
        from .tab_eval import estimate_offset           # r5: the printed reader's own pitch_offset (capo / tuning)
        shift = int(json.loads((SL_DIR / f"{vid}.meta.json").read_text()).get("pitch_offset") or 0)
        est = estimate_offset([dict(n, pitch=n["pitch"] + shift) for n in true], bp, max_offset=1.0, tol=0.05)
        off, check = est["offset_s"], {str(shift): est["matched_at_offset"], "reader_shift": shift}
    else:
        shift, off, check = align_to_detector(true, bp)
    notes = [{"t": round(n["t"] + off, 4), "pitch": n["pitch"] + shift, "tab_pitch": n["pitch"],
              "string": n["string"], "fret": n["fret"]} for n in true]
    spans = [[round(r[0]["t"] + off - 0.1, 4), round(r[-1]["t"] + off + 0.1, 4)] for r in rr]
    rec.update(usable=True, notes=notes, spans=spans, tuning_shift=shift, offset_s=off, tuning_check=check,
               duration_s=spans[-1][1])
    return rec


def gz_ids() -> list[str]:
    return sorted(f.stem for f in GZ_SL_DIR.glob("*.jsonl"))


def gz_notes(rows: list[dict], dedupe_s: float = 0.03) -> list[dict]:
    """gta-video screen-reader rows -> attacked notes {t, pitch, tab_pitch, string, fret}: `tab_note` rows with
    conf >= 0.6 and timing_source in (cursor, red_highlight); tied notes dropped; repeats of a string/fret within 30 ms
    dropped. Audio pitch = open + fret + tab_shift of the `tuning` row covering t (its speech capo when the shift is
    unknown); `tab_pitch` (for the playing model) = open + fret + capo-free shift (frets as written, standard neck)."""
    from .tab_eval import OPEN_MIDI
    tun = sorted((r for r in rows if r.get("kind") == "tuning"), key=lambda r: r["t"])

    def shift_at(t):
        for r in tun:
            if r["t"] - 1e-6 <= t <= r.get("t_end", 1e9) + 1e-6:
                sh = r.get("tab_shift")
                return int(sh if sh is not None else (r.get("speech_capo") or 0))
        return 0
    out, last = [], {}
    for r in sorted((r for r in rows if r.get("kind") == "tab_note"), key=lambda r: r["t"]):
        if (r.get("conf") or 0) < GZ_MIN_CONF or r.get("timing_source") not in GZ_TIMING:
            continue
        s_, f_ = r.get("string"), r.get("fret")
        if s_ is None or f_ is None or int(s_) not in OPEN_MIDI or r.get("technique") == "tied":
            continue
        k = (int(s_), int(f_))
        if k in last and r["t"] - last[k] <= dedupe_s:
            continue
        last[k] = r["t"]
        sh = shift_at(r["t"])
        p = OPEN_MIDI[int(s_)] + int(f_) + sh
        out.append({"t": float(r["t"]), "pitch": p, "tab_shift": sh, "string": int(s_), "fret": int(f_) + max(sh, 0),
                    "tab_pitch": p - min(sh, 0)})
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    return out


def gz_item(vid: str) -> dict:
    """One GuitarZero2Hero lesson as an item. Pitches already carry the reader's per-section tuning/capo shift, so
    only a constant time offset is estimated against Basic Pitch (+-1 s). Runs as for the other on-screen tabs."""
    from .tab_eval import estimate_offset
    from .tab_io import notes_from_basic_pitch_csv
    rows = [json.loads(l) for l in (GZ_SL_DIR / f"{vid}.jsonl").read_text().splitlines() if l.strip()]
    from . import fingering as fg
    rr = fg.runs(gz_notes(rows), RUN_GAP_S, MIN_RUN)
    src = audio_source(vid)
    bpf = bp_csv(vid)
    rec = {"id": vid, "kind": "screen", "channel": "gz2h", "side": sides().get(vid, "train"), "n_runs": len(rr),
           "n_notes": sum(len(r) for r in rr), "audio_src": str(src) if src else None, "bp_csv": str(bpf) if bpf else None,
           "trusted_offsets": False, "drop_unrefined": True}
    if not rr or src is None or bpf is None:
        rec["usable"] = False
        return rec
    true = [n for r in rr for n in r]
    est = estimate_offset(true, notes_from_basic_pitch_csv(bpf), max_offset=1.0, tol=0.05)
    off = est["offset_s"]
    notes = [dict(n, t=round(n["t"] + off, 4)) for n in true]
    spans = [[round(r[0]["t"] + off - 0.1, 4), round(r[-1]["t"] + off + 0.1, 4)] for r in rr]
    from collections import Counter
    down = Counter(min(n["tab_shift"], 0) for n in true).most_common(1)[0][0]   # down-tuning, for the playing model
    rec.update(usable=True, notes=notes, spans=spans, tuning_shift=int(down), offset_s=off,
               tuning_check={"matched_at_offset": est["matched_at_offset"], "of": len(true)},
               shifts_used=sorted({n["tab_shift"] for n in true}), duration_s=spans[-1][1])
    return rec


# --------------------------------------------------------------------------- label timing
NOV_NFFT = 1024   # 64 ms symmetric Hann window: short and unbiased in time (the CQT's low-pitch kernels are ~0.8 s)


def onset_novelty(x: np.ndarray, n_harm: int = 4) -> np.ndarray:
    """Per-pitch onset novelty (T, N_PITCH) on the model's frame grid from 16 kHz audio: STFT (Hann, NOV_NFFT,
    hop HOP, centred), log magnitude, half-wave rectified frame difference, summed over the bins (+-1) of the
    pitch's first `n_harm` harmonics."""
    from scipy.signal import stft
    _, _, Z = stft(x, fs=SR, window="hann", nperseg=NOV_NFFT, noverlap=NOV_NFFT - HOP, boundary="even", padded=True)
    L = np.log(np.abs(Z).T + 1e-6)                       # (T, NOV_NFFT//2+1)
    d = np.maximum(0.0, np.diff(L, axis=0, prepend=L[:1]))
    T, B = d.shape
    hz = SR / NOV_NFFT
    out = np.zeros((T, N_PITCH), dtype=np.float32)
    for i in range(N_PITCH):
        f0 = 440.0 * 2 ** ((MIDI_LO + i - 69) / 12)
        bins = set()
        for h in range(1, n_harm + 1):
            c = int(round(h * f0 / hz))
            bins.update(k for k in (c - 1, c, c + 1) if 0 < k < B)
        out[:, i] = d[:, sorted(bins)].sum(1)
    return out[: len(x) // HOP + 1]


def refine_onsets(notes: list[dict], nov: np.ndarray, spans, window_s: float = REFINE_WINDOW_S, z: float = 3.0) -> dict:
    """Move each label to the novelty peak of its pitch within +-window_s, if the peak is clear.

    Rule (fixed, not tuned): for each pitch, the reference level is the median and MAD of that pitch's novelty
    over all frames inside the labeled spans; the label moves to the window's argmax when that peak exceeds
    median + z * 1.4826 * MAD. Labels are modified in place: `t_label` keeps the original time, `refined` says
    whether it moved. Returns per-video stats of the shifts (seconds)."""
    T = nov.shape[0]
    inside = np.zeros(T, dtype=bool)
    for a, b in spans:
        inside[max(0, frame_of(a)): min(T, frame_of(b) + 1)] = True
    med = np.median(nov[inside], axis=0) if inside.any() else np.median(nov, axis=0)
    mad = np.median(np.abs(nov[inside] - med), axis=0) if inside.any() else np.median(np.abs(nov - med), axis=0)
    thr = med + z * 1.4826 * mad + 1e-6
    w = int(round(window_s * FPS))
    shifts = []
    for n in notes:
        n["t_label"] = n["t"]
        n["refined"] = False
        i = n["pitch"] - MIDI_LO
        if not 0 <= i < N_PITCH:
            continue
        c = frame_of(n["t"])
        lo, hi = max(0, c - w), min(T, c + w + 1)
        if lo >= hi:
            continue
        seg = nov[lo:hi, i]
        j = int(np.argmax(seg))
        if seg[j] > thr[i]:
            n["t"] = round(time_of(lo + j), 4)
            n["refined"] = True
            shifts.append(n["t"] - n["t_label"])
    return timing_stats(shifts, len(notes))


def timing_stats(shifts: list[float], n_total: int) -> dict:
    a = np.abs(np.asarray(shifts, dtype=float))
    if not len(a):
        return {"n_labels": n_total, "n_refined": 0}
    return {"n_labels": n_total, "n_refined": int(len(a)), "share_refined": round(len(a) / max(n_total, 1), 4),
            "median_abs_ms": round(1000 * float(np.median(a)), 1), "p90_abs_ms": round(1000 * float(np.percentile(a, 90)), 1),
            "mean_signed_ms": round(1000 * float(np.mean(shifts)), 1),
            "share_abs_gt_50ms": round(float((a > 0.05).mean()), 4), "share_abs_gt_32ms": round(float((a > 0.032).mean()), 4)}


def detector_residual_values(notes: list[dict], det: list[dict], window_s: float = 0.2, key: str = "t") -> list[float]:
    from bisect import bisect_left
    from collections import defaultdict
    by = defaultdict(list)
    for n in det:
        by[n["pitch"]].append(n["t"])
    for v in by.values():
        v.sort()
    res = []
    for n in notes:
        ts = by.get(n["pitch"])
        if not ts:
            continue
        k = bisect_left(ts, n[key])
        d = min((ts[j] - n[key] for j in (k - 1, k) if 0 <= j < len(ts)), key=abs)
        if abs(d) <= window_s:
            res.append(d)
    return res


def detector_residuals(notes: list[dict], det: list[dict], window_s: float = 0.2, key: str = "t") -> dict:
    """Independent timing check: for each label, the nearest same-pitch detector onset within +-window_s
    (residual = detector - label). Reports the share with a detector onset in the window and the spread."""
    res = detector_residual_values(notes, det, window_s, key)
    out = timing_stats(res, len(notes))
    out = {k.replace("refined", "with_detector_onset"): v for k, v in out.items()}
    return out


# --------------------------------------------------------------------------- crops
def crop_notes(notes: list[dict], t0: float, length_s: float, a: float = 1.0, semitones: int = 0,
               margin_s: float = 0.5) -> list[dict]:
    """Notes of a crop starting at source time t0, after a resampling pitch shift (source time s -> (s - t0) / a,
    pitch + semitones). Notes starting up to `margin_s` before the crop are kept (their sustain reaches in)."""
    out = []
    for n in notes:
        t = (n["t"] - t0) / a
        if -margin_s <= t <= length_s:
            m = dict(n, t=t, pitch=n["pitch"] + semitones)
            if m.get("dur") is not None:
                m["dur"] = n["dur"] / a
            out.append(m)
    return out


def crop_spans(spans, t0: float, length_s: float, a: float = 1.0) -> list[list[float]]:
    out = []
    for s0, s1 in spans:
        u0, u1 = (s0 - t0) / a, (s1 - t0) / a
        if u1 >= 0 and u0 <= length_s:
            out.append([max(0.0, u0), min(length_s, u1)])
    return out


def crop_targets(notes, spans, n_frames: int, kind: str) -> dict:
    """Targets for a crop (crop-relative note times). Onsets before the crop (t < 0) contribute their sustain
    (GuitarSet) and mask onset negatives near frame 0, but no onset positive."""
    return build_targets(notes, spans, n_frames, kind=kind)


# --------------------------------------------------------------------------- targets
def build_targets(notes: list[dict], spans, n_frames: int, *, kind: str, tol_frames_refined: int = 1,
                  tol_frames_unrefined: int = 3) -> dict:
    """Frame targets for one item over frames [0, n_frames).

    onset_c   (T, P) 1 at each label's frame (the centre of its tolerance window)
    onset_w   (T, P) tolerance half-width in frames at those centres (0 elsewhere)
    onset_neg (T, P) 1 where a frame counts as an onset negative: inside spans, outside every label's window
    frame     (T, P) sustain target; frame_mask (T, P) where it counts
    GuitarSet: tolerance 1 frame, sustain from onset to note end, everything inside the file counts.
    Screen: tolerance 1 frame for refined labels, `tol_frames_unrefined` otherwise; sustain only for the first
    SCREEN_SUSTAIN_FRAMES frames after each onset (positive), masked elsewhere."""
    T, P = n_frames, N_PITCH
    inside = np.zeros(T, dtype=bool)
    for a, b in spans:
        inside[max(0, frame_of(a)): min(T, frame_of(b) + 1)] = True
    onset_c = np.zeros((T, P), np.float32)
    onset_w = np.zeros((T, P), np.float32)
    neg = np.repeat(inside[:, None], P, axis=1).astype(np.float32)
    frame = np.zeros((T, P), np.float32)
    fmask = np.zeros((T, P), np.float32)
    if kind == "guitarset":
        fmask[:] = inside[:, None]
    for n in notes:
        i = n["pitch"] - MIDI_LO
        if not 0 <= i < P:
            continue
        c = frame_of(n["t"])
        if n.get("tol") is not None:  # per-label tolerance (GuitarZero2Hero: kept at the label time, +-2 frames)
            w = int(n["tol"])
        elif kind == "guitarset":
            w = tol_frames_refined
        else:
            w = tol_frames_refined if n.get("refined") else tol_frames_unrefined
        if n.get("ignore"):          # dropped label: neither positive nor negative around it
            neg[max(0, c - tol_frames_unrefined): max(0, min(T, c + tol_frames_unrefined + 1)), i] = 0.0
            continue
        if 0 <= c < T:
            onset_c[c, i] = 1.0
            onset_w[c, i] = max(onset_w[c, i], w)
        neg[max(0, c - w): max(0, min(T, c + w + 1)), i] = 0.0
        if kind == "guitarset":
            e = frame_of(n["t"] + (n.get("dur") or 0.0))
            frame[max(0, c): max(0, min(T, max(e, c + 1))), i] = 1.0
        else:
            lo, hi = max(0, c), max(0, min(T, c + SCREEN_SUSTAIN_FRAMES + 1))
            frame[lo:hi, i] = 1.0
            fmask[lo:hi, i] = 1.0
    return {"onset_c": onset_c, "onset_w": onset_w, "onset_neg": neg, "frame": frame, "frame_mask": fmask,
            "inside": inside.astype(np.float32)}
