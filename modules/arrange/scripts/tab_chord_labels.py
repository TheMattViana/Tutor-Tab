"""Chord labels from play-along tab over the recording (tutortab.tab_chords), for every read video of a kept
non-lesson channel.

    PYTHONPATH=src .venv/bin/python scripts/tab_chord_labels.py      # rerun as the data engine reads more videos

Videos: ../gta-data/data/registry/videos.csv rows with reader=printed, a label file in
../gta-printed/data/screen_labels, audio on disk, and a channel whose decision is keep in channels.csv; lesson
channels (GuitarZero2Hero, Three Kings of Blues, swiftlessons) are left out (they are lessons, not the recording).
Split: ../gta-data/data/eval/split_v2.json (held-out channels are test). Writes outputs/cache/chords/tablabels/
tab_<id>.json (spans; gitignored) and results/tab-chord-labels.json (counts by channel).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import tab_chords as tc  # noqa: E402
import weak_labels as wl  # noqa: E402

GH = ROOT.parent
LABELS = GH / "gta-printed/data/screen_labels"
OUT = cd.CACHE / "tablabels"
LESSON_CHANNELS = {"GuitarZero2Hero", "Three Kings of Blues", "swiftlessons", "GuitarZero2Hero Express"}
FULLBAND_STYLES = {"riff", "lead", "blues_lead", "open_chord", "mixed"}


def main() -> int:
    reg = list(csv.DictReader(open(GH / "gta-data/data/registry/videos.csv")))
    chans = {r["channel"]: r for r in csv.DictReader(open(GH / "gta-data/data/registry/channels.csv"))}
    v2 = json.loads((GH / "gta-data/data/eval/split_v2.json").read_text())["videos"]
    OUT.mkdir(parents=True, exist_ok=True)
    by = defaultdict(lambda: {"videos": 0, "audio_min": 0.0, "labelled_min": 0.0, "split": defaultdict(float), "style": None})
    rows = {}
    for r in reg:
        vid, ch = r["video_id"], r["channel"]
        if r.get("reader") != "printed" or ch in LESSON_CHANNELS or (chans.get(ch) or {}).get("decision") != "keep":
            continue
        lp = LABELS / f"{vid}.jsonl"
        audio = cd.audio_for(vid)
        if not lp.exists() or audio is None:
            continue
        out = OUT / f"tab_{vid}.json"
        if out.exists() and out.stat().st_mtime > lp.stat().st_mtime:
            d = json.loads(out.read_text())
            side = (v2.get(vid) or {}).get("side") or r.get("split")
            if d.get("split") != side:        # the split file was revised (v2.1): the video's side follows it
                print(vid, "side", d.get("split"), "->", side, flush=True)
                d["split"] = side
                out.write_text(json.dumps(d))
        else:
            notes = tc.tab_notes(lp)
            if len(notes) < 50:
                continue
            key = f"tab_{vid}"
            C = cd.features(key, audio)
            dur = len(C) / cd.FPS
            beats = wl.beats_for(key, audio)
            if len(beats) < 8:
                continue
            sh = tc.choose_shift(notes, beats, C, dur)
            labs = tc.beat_labels(notes, beats, sh["shift"])
            spans = tc.spans_from_beats(labs, beats, dur)
            side = (v2.get(vid) or {}).get("side") or r.get("split")
            d = {"id": vid, "kind": "tab", "channel": ch, "style": chans[ch].get("style"), "split": side,
                 "duration": dur, "shift": sh, "n_beats": len(beats), "labelled_beats": sum(c is not None for c in labs),
                 "spans": [[a, b, list(c)] for a, b, c in spans]}
            out.write_text(json.dumps(d))
        lab_s = sum(b - a for a, b, _ in d["spans"])
        g = by[ch]
        g["videos"] += 1
        g["audio_min"] += d["duration"] / 60
        g["labelled_min"] += lab_s / 60
        g["split"][d["split"]] += lab_s / 60
        g["style"] = d["style"]
        rows[vid] = {"channel": ch, "split": d["split"], "labelled_min": round(lab_s / 60, 2), "shift": d["shift"]["shift"],
                     "shift_margin": d["shift"]["margin"], "fit": d["shift"]["fit"]}
        print(vid, rows[vid], flush=True)
    summary = {"rule": tc.__doc__.strip().split("\n\n")[1], "by_channel": {}, "videos": rows}
    for ch, g in by.items():
        summary["by_channel"][ch] = {"style": g["style"], "full_band_style": g["style"] in FULLBAND_STYLES, "videos": g["videos"],
                                     "audio_min": round(g["audio_min"], 1), "labelled_min": round(g["labelled_min"], 1),
                                     "labelled_min_by_split": {k: round(v, 1) for k, v in g["split"].items()}}
    tot = defaultdict(float)
    for g in summary["by_channel"].values():
        for k, v in g["labelled_min_by_split"].items():
            tot[k] += v
    summary["labelled_min_by_split"] = {k: round(v, 1) for k, v in tot.items()}
    (ROOT / "results/tab-chord-labels.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["by_channel"], indent=1), dict(tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
