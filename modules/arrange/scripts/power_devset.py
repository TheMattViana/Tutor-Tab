"""Round 5: a dev set for power chord vs triad, from dev-side sources only, widened (if small) with train-side tab
videos held out of chord training by song -> results/power-devset.json (frozen list) + an exclude file for training.

    PYTHONPATH=src .venv/bin/python scripts/power_devset.py

Spans: held tab-rule labels (>= 1.5 beats, chord_data.held_spans) with quality maj, min or 5, from tab channel
videos over the recording (outputs/cache/chords/tablabels), and on-screen chord names of GZ2H dev lessons (>= 1 s).
Widening (when the dev side has < MIN_POWER held power-chord spans): train-side tab videos whose title shares no song
with any chord-training item (GZ2H train lessons via the manifest's song_id, the full-band originals of the current
chord model via data/registry/song_pairs.csv), every second one by a hash of the video id. Those videos are then
kept out of every round-5 training set (outputs/cache/runlogs/power_dev_exclude.txt) and out of the third check's
training data.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

GD = ROOT.parent / "gta-data/data"
MIN_POWER = 200
PQ = ("maj", "min", "5")
OUT = ROOT / "results/power-devset.json"                  # keys and counts only (committed)
SPANS = cd.CACHE / "power_devset_spans.json"              # the label spans (cache, never committed)
EXCL = ROOT / "outputs/cache/runlogs/power_dev_exclude.txt"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def song_titles():
    t = {}
    for r in csv.DictReader(open(GD / "songs.csv")):
        t[r["song_id"]] = norm(r["title"])
    for r in csv.DictReader(open(GD / "registry/song_pairs.csv")):
        t[f"pair:{norm(r['artist'])}:{norm(r['title'])}"] = norm(r["title"])
    return {k: v for k, v in t.items() if len(v) >= 5}


def songs_in(title, titles):
    n = norm(title)
    return {v for v in titles.values() if v in n}


def training_songs(titles):
    man = {r["video_id"]: r for r in csv.DictReader(open(GD / "manifest.csv"))}
    sides = cd.splits()
    s = set()
    for vid in cd.used_ids():
        if sides.get(vid) == "train" and vid in man and man[vid]["song_id"] in titles:
            s.add(titles[man[vid]["song_id"]])
    run = tx.load_config()["chord_model_run"]
    full = json.loads((ROOT / run / "log.json").read_text())["meta"].get("full_sources") or {}
    origs = {k[4:] for k in full if k.startswith("rec_")}
    for r in csv.DictReader(open(GD / "registry/song_pairs.csv")):
        if r["original_id"] in origs or r["lesson_id"] in origs:
            if len(norm(r["title"])) >= 5:
                s.add(norm(r["title"]))
    return s


def tab_spans(j):
    return [(a, b, c) for a, b, c in cd.held_spans(j) if c[1] in PQ and c[0] is not None]


def main():
    reg = {r["video_id"]: r for r in csv.DictReader(open(GD / "registry/videos.csv"))}
    titles = song_titles()
    train_songs = training_songs(titles)
    files = {}
    counts = defaultdict(Counter)
    for p in sorted((cd.CACHE / "tablabels").glob("tab_*.json")):
        j = json.loads(p.read_text())
        if j.get("split") != "dev" or not j["spans"] or cd.audio_for(j["id"]) is None:
            continue
        sp = tab_spans(j)
        if sp:
            files[p.stem] = {"source": "tab_dev", "channel": j["channel"], "spans": sp}
            counts[("tab_dev", j["channel"])].update(c[1] for _, _, c in sp)
    sides = cd.splits()
    for vid in cd.used_ids():
        if sides.get(vid) != "dev":
            continue
        lf = cd.CACHE / "labels" / f"lesson_{vid}.json"      # sounding chords (capo applied), kept segments
        if not lf.exists():
            continue
        sp = [(r["t"], r["t_end"], tuple(r["chord"])) for r in json.loads(lf.read_text())["spans"]
              if r["chord"][0] is not None and r["chord"][1] in PQ and r["t_end"] - r["t"] >= 1.0]
        counts[("gz2h_dev", "GuitarZero2Hero")].update(c[1] for *_, c in sp)
        if sp:      # GZ2H dev has no power chords; its triads stay in as negatives (clean guitar)
            files[f"lesson_{vid}"] = {"source": "gz2h_dev", "channel": "GuitarZero2Hero", "spans": sp}
    dev_power = sum(c["5"] for c in counts.values())
    widened, excluded_song = [], []
    if dev_power < MIN_POWER:
        cands = []
        for p in sorted((cd.CACHE / "tablabels").glob("tab_*.json")):
            j = json.loads(p.read_text())
            if j.get("split") != "train" or not j["spans"] or cd.audio_for(j["id"]) is None:
                continue
            sg = songs_in((reg.get(j["id"]) or {}).get("title", ""), titles)
            if sg & train_songs:
                excluded_song.append(p.stem)
                continue
            sp = tab_spans(j)
            if any(c[1] == "5" for *_, c in sp):
                cands.append((hashlib.md5(j["id"].encode()).hexdigest(), p.stem, j, sp))
        for k, (_, key, j, sp) in enumerate(sorted(cands)):
            if k % 2 == 0:
                widened.append(key)
                files[key] = {"source": "tab_train_heldout", "channel": j["channel"], "spans": sp}
                counts[("tab_train_heldout", j["channel"])].update(c[1] for _, _, c in sp)
    tot = Counter()
    for c in counts.values():
        tot.update(c)
    out = {"what": __doc__.strip().split("\n\n")[0], "min_power": MIN_POWER, "dev_side_power_spans": dev_power,
           "widened": bool(widened), "widened_files": widened,
           "train_tab_videos_sharing_a_song_with_chord_training": len(excluded_song),
           "by_source_channel": {f"{s} | {ch}": dict(v) for (s, ch), v in sorted(counts.items())},
           "by_source": {s: dict(sum((v for (s2, _), v in counts.items() if s2 == s), Counter()))
                         for s in sorted({s for s, _ in counts})},
           "total": dict(tot), "files": {k: {"source": v["source"], "channel": v["channel"], "spans": len(v["spans"]),
                                              "power": sum(c[1] == "5" for *_, c in v["spans"])} for k, v in files.items()}}
    OUT.write_text(json.dumps(out, indent=1))
    SPANS.write_text(json.dumps({k: {**v, "spans": [[a, b, list(c)] for a, b, c in v["spans"]]} for k, v in files.items()}))
    EXCL.write_text("\n".join(widened) + "\n")
    print(json.dumps({k: out[k] for k in ("dev_side_power_spans", "widened", "by_source", "total",
                                          "train_tab_videos_sharing_a_song_with_chord_training")}))
    print(len(widened), "widened files")


if __name__ == "__main__":
    main()
