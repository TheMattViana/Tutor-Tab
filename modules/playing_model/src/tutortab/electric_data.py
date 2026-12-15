"""Copied from gta-electric (branch claude/electric-data, 3b1a16f), our own code; split and offsets files are read
in place from that worktree (ELEC_ROOT). Open electric-guitar datasets with exact labels -> detector items (GuitarSet note-event format) and string/fret notes.

All datasets live outside the repo (untrusted data: parsed here, never executed), under
`../gta-features/data/external/<name>/extracted/` (each folder has a SOURCE.json with the licence). Nothing of them is
committed. Every item is a dict in the GuitarSet item shape of `listen_data.guitarset_item`:

    {id, dataset, kind="electric", piece, player, channel, notes:[{t, pitch, dur, string, fret}], spans, duration_s,
     audio_src, licence, real_performance}

String 1 = high E (repo convention), pitch = open_midi[string] + fret, standard tuning for every set used.

* guitar_techs (CC BY 4.0; Guitar-TECHS, ICASSP 2025, Zenodo 14963133). Electric guitar, three players; per-string
  MIDI from a Fishman TriplePlay Connect pickup (one track per string, named e B G D A E). Audio channels used:
  `directinput` and `micamp` (48 kHz stereo -> mono). Categories P1/P2: chords, scales, singlenotes, techniques;
  P3: 12 musical excerpts (solos). MIDI glitches of the pickup's pitch tracker (very short, very quiet notes)
  are removed by `GT_MIN_DUR` / `GT_MIN_VEL` (checked by the evidence probe, scripts/electric_data.py audit).
* egset12 (CC BY 4.0; EGSet12, Pedroza et al. 2024, arXiv 2405.14679): 12 solo pieces, one player, Telecaster
  through a miked amp; .jams in GuitarSet's layout (note_midi per string, data_source 0 = low E).
* egfxset (CC BY 4.0; EGFxSet, ISMIR 2022 LBD, Zenodo 7044411): 690 single notes (6 strings x frets 0-22, five pickup
  positions) of a Stratocaster, each 5 s, clean and through 12 hardware effects. Files are `<string>-<fret>.wav`;
  there is no onset time in the dataset, so the onset is estimated from the audio (`onset_of`), and the note end
  is the end of the file's energy. Delay effects (repeated onsets) are not used for the detector.
* egdb_biasfx2 (CC BY 4.0, Zenodo 12674910): EGDB's 240 DI clips re-rendered through BIAS FX2 presets. The
  download holds audio only (no labels: EGDB's `audio_label` MIDI is a separate download), so it is not usable here.
* idmt (IDMT-SMT-Guitar V2, CC BY-NC-ND 4.0: RESEARCH ONLY): read through gta-synth's bank in place; never mixed into
  the CC BY rows.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

GH = Path(__file__).resolve().parents[3]
EXT = GH / "gta-features/data/external"
ROOT = Path(__file__).resolve().parents[2]
ELEC_ROOT = GH / "gta-electric"   # data/electric/split.json and offsets.json (read only)
CACHE = ROOT / "outputs/cache/electric"
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
GT_TRACK_STRING = {"e": 1, "B": 2, "G": 3, "D": 4, "A": 5, "E": 6}
GT_MIN_DUR = 0.04         # s: TriplePlay glitches are a few ms long
GT_MIN_VEL = 16
GT_CHANNELS = ("directinput", "micamp")
EGFX_DETECTOR_EFFECTS = ("Clean", "BluesDriver", "TubeScreamer", "RAT", "Chorus", "Flanger", "Phaser",
                         "Hall Reverb", "Plate Reverb", "Spring Reverb")     # delays (repeated onsets) left out
LICENCE = {"guitar_techs": "CC BY 4.0", "egset12": "CC BY 4.0", "egfxset": "CC BY 4.0", "egdb_biasfx2": "CC BY 4.0",
           "idmt": "CC BY-NC-ND 4.0 (research only)"}


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _item(dataset, iid, piece, player, channel, notes, dur, src, real):
    notes = sorted(notes, key=lambda n: (n["t"], n["pitch"]))
    return {"id": iid, "dataset": dataset, "kind": "electric", "piece": piece, "player": player, "channel": channel,
            "notes": notes, "spans": [[0.0, float(dur)]], "duration_s": float(dur), "audio_src": str(src),
            "licence": LICENCE[dataset], "real_performance": bool(real), "trusted_offsets": True}


def _wav_dur(path) -> float:
    import soundfile as sf
    return float(sf.info(str(path)).duration)


# --------------------------------------------------------------------------- Guitar-TECHS
def gt_midi_notes(mid: Path, min_dur=GT_MIN_DUR, min_vel=GT_MIN_VEL) -> tuple[list[dict], dict]:
    """Per-string MIDI -> notes (seconds via the file's tempo map). Returns (notes, stats of what was dropped)."""
    import mido
    m = mido.MidiFile(str(mid))
    notes, st = [], {"raw": 0, "short": 0, "quiet": 0, "bad_fret": 0, "unclosed": 0}
    # tempo map from track 0 (every file has one tempo; handle several anyway)
    tempos = [(0, 500000)]
    for tr in m.tracks:
        t = 0
        for x in tr:
            t += x.time
            if x.type == "set_tempo":
                tempos.append((t, x.tempo))
    tempos.sort()

    def sec(tick):
        s, last_t, last_tempo = 0.0, 0, tempos[0][1]
        for tt, tempo in tempos[1:]:
            if tt >= tick:
                break
            s += (tt - last_t) * last_tempo / 1e6 / m.ticks_per_beat
            last_t, last_tempo = tt, tempo
        return s + (tick - last_t) * last_tempo / 1e6 / m.ticks_per_beat

    for tr in m.tracks:
        s = GT_TRACK_STRING.get(tr.name.strip())
        if s is None:
            continue
        t, on = 0, {}
        for x in tr:
            t += x.time
            if x.type == "note_on" and x.velocity > 0:
                if x.note in on:                         # re-trigger without note-off: close the open note
                    t0, v = on.pop(x.note)
                    notes.append((s, x.note, t0, t, v))
                on[x.note] = (t, x.velocity)
            elif x.type in ("note_off", "note_on") and x.note in on:
                t0, v = on.pop(x.note)
                notes.append((s, x.note, t0, t, v))
        st["unclosed"] += len(on)
    out = []
    for s, p, a, b, v in notes:
        st["raw"] += 1
        t0, t1 = sec(a), sec(b)
        f = p - OPEN_MIDI[s]
        if not 0 <= f <= 24:
            st["bad_fret"] += 1
            continue
        if t1 - t0 < min_dur:
            st["short"] += 1
            continue
        if v < min_vel:
            st["quiet"] += 1
            continue
        out.append({"t": round(t0, 5), "pitch": int(p), "dur": round(t1 - t0, 5), "string": s, "fret": int(f),
                    "vel": int(v)})
    return out, st


def guitar_techs_items(channels=GT_CHANNELS, **kw) -> list[dict]:
    base = EXT / "guitar_techs/extracted"
    out = []
    for part in sorted(base.glob("P*_*")):
        player, cat = part.name.split("_", 1)
        for mid in sorted((part / "midi").glob("midi_*.mid")):
            name = mid.stem[len("midi_"):]
            notes, st = gt_midi_notes(mid, **kw)
            for ch in channels:
                wav = part / "audio" / ch / f"{ch}_{name}.wav"
                if not wav.exists():
                    continue
                it = _item("guitar_techs", f"gt/{player}/{cat}/{name}/{ch}", f"{player}/{cat}/{name}", player, ch,
                           notes, _wav_dur(wav), wav, real=(cat == "music"))
                it["category"], it["midi_stats"] = cat, st
                out.append(it)
    return out


# --------------------------------------------------------------------------- EGSet12
def egset12_items() -> list[dict]:
    from .tab_io import from_guitarset_jams
    base = EXT / "egset12"
    out = []
    for j in sorted(base.glob("[0-9][0-9].jams")):
        wav = base / f"{j.stem}.wav"
        if not wav.exists():
            continue
        ref = from_guitarset_jams(j)
        notes = [{"t": n["t"], "pitch": n["pitch"], "dur": n["dur"], "string": n["string"], "fret": n["fret"]}
                 for n in ref["notes"] if 0 <= n["fret"] <= 24]
        it = _item("egset12", f"egset12/{j.stem}", f"egset12/{j.stem}", "egset12_p1", "mic", notes, _wav_dur(wav), wav,
                   real=True)
        it["category"] = "music"
        out.append(it)
    return out


# --------------------------------------------------------------------------- EGFxSet
def onset_of(x: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """(onset, end) of a single-note file: onset = first 10 ms frame within 30 dB of the peak frame energy after
    the largest energy rise; end = last frame within 45 dB of the peak."""
    hop = sr // 100
    n = len(x) // hop
    if n < 3:
        return 0.0, len(x) / sr
    e = np.array([np.sum(x[i * hop:(i + 1) * hop].astype(np.float64) ** 2) for i in range(n)]) + 1e-12
    db = 10 * np.log10(e)
    pk = int(np.argmax(db))
    above = np.where(db[: pk + 1] >= db[pk] - 30)[0]
    on = int(above[0]) if len(above) else pk
    tail = np.where(db >= db[pk] - 45)[0]
    end = int(tail[-1]) + 1 if len(tail) else n
    return on * hop / sr, end * hop / sr


def egfxset_files(effects=EGFX_DETECTOR_EFFECTS):
    base = EXT / "egfxset/extracted"
    for eff in effects:
        d = base / eff
        for pu in sorted(p for p in d.iterdir() if p.is_dir()):
            for w in sorted(pu.glob("*-*.wav")):
                try:
                    s, f = (int(v) for v in w.stem.split("-"))
                except ValueError:
                    continue
                yield eff, pu.name, s, f, w


def egfxset_items(effects=EGFX_DETECTOR_EFFECTS, decode=None) -> list[dict]:
    """One item per file; onset / end estimated from the clean file of the same pickup / string / fret (effects
    smear the envelope; the recordings are the same takes re-amped, so the clean onset holds for every effect)."""
    from . import listen_data as ld
    cache = CACHE / "egfx_onsets.json"
    ons = json.loads(cache.read_text()) if cache.exists() else {}
    base = EXT / "egfxset/extracted"
    changed = False
    out = []
    for eff, pu, s, f, w in egfxset_files(effects):
        key = f"{pu}/{s}-{f}"
        if key not in ons:
            src = base / "Clean" / pu / f"{s}-{f}.wav"
            x = (decode or ld.decode)(src if src.exists() else w)     # a few effect folders hold extra frets
            ons[key] = [round(v, 3) for v in onset_of(x)]
            changed = True
        t0, t1 = ons[key]
        note = {"t": t0, "pitch": OPEN_MIDI[s] + f, "dur": max(0.05, t1 - t0), "string": s, "fret": f}
        it = _item("egfxset", f"egfx/{eff}/{key}", f"egfx/{pu}/{s}-{f}", "egfx_p1", eff, [note], 5.0, w, real=False)
        it["category"], it["pickup"] = "single_note", pu
        out.append(it)
    if changed:
        CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(ons))
    return out


# --------------------------------------------------------------------------- EGDB (audio only)
def egdb_files() -> list[Path]:
    return sorted((EXT / "egdb_biasfx2/extracted/EGDB_BIAS_FX2_random").rglob("*.wav"))


# --------------------------------------------------------------------------- audio
def audio(it: dict, mmap: bool = True) -> np.ndarray:
    """16 kHz mono float16 cache under outputs/cache/electric/audio/ (gitignored)."""
    from . import listen_data as ld
    f = CACHE / "audio" / (it["id"].replace("/", "__") + ".npy")
    if not f.exists():
        x = ld.decode(Path(it["audio_src"]))
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, x.astype(np.float16))
        tmp.rename(f)
    return np.load(f, mmap_mode="r") if mmap else np.load(f).astype(np.float32)


# --------------------------------------------------------------------------- split
SPLIT_FILE = ELEC_ROOT / "data/electric/split.json"


def make_split(items: list[dict], n_dev: dict) -> dict:
    """DEV by piece (never by crop): for each real-performance dataset, the `n_dev[dataset]` pieces with the smallest
    sha256('electric-dev:<piece>') are dev, every channel / effect of a dev piece included."""
    out = {"rule": "dev = pieces with smallest sha256('electric-dev:<piece>') per dataset; all channels of a piece "
                   "go together; no test set (the project test set is fixed elsewhere)", "dev": {}, "train": {}}
    for ds in sorted({i["dataset"] for i in items}):
        pieces = sorted({i["piece"] for i in items if i["dataset"] == ds and i["real_performance"]},
                        key=lambda p: _h("electric-dev:" + p))
        dev = set(pieces[: n_dev.get(ds, 0)])
        out["dev"][ds] = sorted(dev)
        out["train"][ds] = sorted({i["piece"] for i in items if i["dataset"] == ds and i["piece"] not in dev})
    return out


@lru_cache(maxsize=1)
def split() -> dict:
    return json.loads(SPLIT_FILE.read_text())


def role(it: dict) -> str:
    return "dev" if it["piece"] in set(split()["dev"].get(it["dataset"], [])) else "train"


# --------------------------------------------------------------------------- audit fixes
OFFSETS_FILE = ELEC_ROOT / "data/electric/offsets.json"


def fix_keys(it: dict) -> list[str]:
    """Most specific first: dataset/piece (one recording), dataset/player/category, dataset."""
    return [f"{it['dataset']}/{it['piece']}", f"{it['dataset']}/{it['player']}/{it.get('category')}", it["dataset"]]


def apply_fix(it: dict, fix: dict | None = None) -> dict | None:
    """The audit's decision for an item (data/electric/offsets.json): None if its subset is dropped, else the item
    with every label moved by the subset's constant offset (audio time = label time + offset)."""
    fix = fix if fix is not None else json.loads(OFFSETS_FILE.read_text())
    keys = fix_keys(it)
    if any(k in fix["drop"] for k in keys):
        return None
    off = next((float(fix["offset_s"][k]) for k in keys if k in fix["offset_s"]), 0.0)
    return dict(it, notes=[dict(n, t=round(n["t"] + off, 5)) for n in it["notes"]], label_offset_s=off)
