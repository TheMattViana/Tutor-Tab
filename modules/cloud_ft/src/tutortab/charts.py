"""Play-along answer keys: timed chord charts for original recordings.

The tutorials say WHICH chords a song uses (chord mentions extracted by the LLM systems); the
original's beat-synced chroma says WHEN. Per beat we score each vocabulary chord's pitch-class
template against the chroma, then a Viterbi pass picks a chord sequence that changes rarely
(songs hold chords for beats or bars). All 12 transpositions of the vocabulary are tried, because
records are often tuned or capoed differently from the lessons (e.g. half-step-down tuning).

python -m tutortab.charts  ->  app/charts/<song_id>.json  (+ app/charts/index.json)
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .ground import chord_pitch_classes

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "fewshot"
CHANGE_PENALTY = 0.35   # cost of switching chord between beats (in cosine-similarity units)
MIN_MENTIONS = 2
MAX_VOCAB = 8
NOTE = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def pcs(name: str) -> set[int] | None:
    """Pitch classes of a chord name; slash bass ignored; power chords (X5) = root + fifth."""
    base = name.split("/")[0]
    got = chord_pitch_classes(base)
    if got is None and base.endswith("5") and len(base) >= 2:
        acc = base[1:2] if base[1:2] in ("#", "b") else ""
        if base[0] in "CDEFGAB" and base[1 + len(acc):] == "5":
            root = (NOTE.index(base[0]) + (1 if acc == "#" else -1 if acc == "b" else 0)) % 12
            return {root, (root + 7) % 12}
    return got


def template(name: str, shift: int = 0) -> np.ndarray | None:
    p = pcs(name)
    if not p:
        return None
    t = np.zeros(12)
    root = (NOTE.index(name[0]) + (1 if name[1:2] == "#" else -1 if name[1:2] == "b" else 0)) % 12
    for pc in p:
        t[(pc + shift) % 12] = 1.0
    t[(root + shift) % 12] = 1.3      # roots tend to be loudest
    return t / np.linalg.norm(t)


def transpose_name(name: str, k: int) -> str:
    if k == 0:
        return name
    def shift_root(r: str) -> str:
        acc = r[1:2] if r[1:2] in ("#", "b") else ""
        base = (NOTE.index(r[0]) + (1 if acc == "#" else -1 if acc == "b" else 0) + k) % 12
        return NOTE[base] + r[1 + len(acc):]
    parts = name.split("/")
    return "/".join([shift_root(parts[0])] + [shift_root(p) for p in parts[1:]])


def viterbi(scores: np.ndarray, penalty: float) -> list[int]:
    """scores: (states, beats) similarity; maximize sum(score) - penalty * changes."""
    s, n = scores.shape
    acc = scores[:, 0].copy()
    back = np.zeros((s, n), dtype=int)
    for t in range(1, n):
        stay = acc
        best_prev = acc.argmax()
        switch = acc[best_prev] - penalty
        choose_switch = switch > stay
        back[:, t] = np.where(choose_switch, best_prev, np.arange(s))
        acc = np.where(choose_switch, switch, stay) + scores[:, t]
    path = [int(acc.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[path[-1], t]))
    return path[::-1]


def chart_for(chroma: np.ndarray, beat_times: np.ndarray, vocab: list[str]) -> dict:
    c = chroma.astype(float)
    energy = np.linalg.norm(c, axis=0)
    cn = c / np.maximum(energy, 1e-9)
    best = None
    for k in range(12):
        temps = [(name, template(name, k)) for name in vocab]
        temps = [(n, t) for n, t in temps if t is not None]
        T = np.array([t for _, t in temps])
        sim = T @ cn                                            # (chords, beats)
        quiet = energy < 0.15 * np.median(energy)
        sim[:, quiet] = 0.0
        path = viterbi(sim, CHANGE_PENALTY)
        total = float(sum(sim[p, i] for i, p in enumerate(path)))
        if best is None or total > best[0]:
            best = (total, k, [n for n, _ in temps], path, sim)
    total, k, names, path, sim = best
    segs = []
    for i, p in enumerate(path):
        if segs and segs[-1]["chord"] == names[p]:
            segs[-1]["end_beat"] = i + 1
        else:
            segs.append({"chord": names[p], "start_beat": i, "end_beat": i + 1})
    # librosa.util.sync gives len(beats)+1 columns: column 0 is the audio before the first beat,
    # column i (i >= 1) starts at beat i-1.
    col_start = lambda i: 0.0 if i == 0 else float(beat_times[min(i - 1, len(beat_times) - 1)])  # noqa: E731
    for s in segs:
        s["start"] = round(col_start(s["start_beat"]), 3)
        s["fit"] = round(float(np.mean([sim[names.index(s["chord"]), b] for b in range(s["start_beat"], s["end_beat"])])), 3)
    # bar lines: chords mostly change on the first beat of a bar, so pick the 4-beat phase that puts
    # the most (length-weighted) chord changes on bar starts. Column c >= 1 is beat c-1.
    phase_score = [sum((s["end_beat"] - s["start_beat"]) for s in segs[1:] if (s["start_beat"] - 1 - p) % 4 == 0)
                   for p in range(4)]
    bar_offset = int(np.argmax(phase_score))
    on_bar = phase_score[bar_offset] / max(sum(s["end_beat"] - s["start_beat"] for s in segs[1:]), 1)
    return {"transpose": k, "sounding_names": [transpose_name(n, k) for n in names],
            "bar_offset": bar_offset, "changes_on_bar": round(float(on_bar), 3),
            "mean_fit": round(total / len(path), 3), "segments": segs}


def main() -> None:
    man = list(csv.DictReader(open(ROOT / "data/manifest.csv")))
    by_vid = {r["video_id"]: r for r in man}
    vocab: dict[str, Counter] = {}
    for f in (ROOT / "outputs/extractions" / SYSTEM).glob("*.jsonl"):
        song = by_vid.get(f.stem, {}).get("song_id")
        for line in f.read_text().splitlines():
            e = json.loads(line)
            if e.get("chord") and pcs(e["chord"]["name"]):
                vocab.setdefault(song, Counter())[e["chord"]["name"]] += 1
    songs = {r["song_id"]: r for r in csv.DictReader(open(ROOT / "data/songs.csv"))}
    out_dir = ROOT / "app/charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for r in man:
        if r["kind"] != "original" or r["status"] != "features":
            continue
        song = r["song_id"]
        v = [c for c, n in vocab.get(song, Counter()).most_common(MAX_VOCAB) if n >= MIN_MENTIONS]
        if len(v) < 2:
            print(f"{song}: too few chords named in its lessons ({v}), skipped")
            continue
        d = np.load(ROOT / f"data/chroma/{r['video_id']}.npz")
        ch = chart_for(d["chroma"], d["beat_times"].astype(float), v)
        info = songs.get(song, {})
        chart = {"song_id": song, "title": info.get("title", song), "artist": info.get("artist", ""),
                 "recording": r["video_id"], "recording_title": r["title"], "tempo": round(float(d["tempo"]), 1),
                 "beat_times": [round(float(t), 3) for t in d["beat_times"]], "duration": round(float(d["duration"]), 1),
                 "vocabulary": v, **ch}
        (out_dir / f"{song}.json").write_text(json.dumps(chart))
        seq = " ".join(s["chord"] for s in ch["segments"][:16])
        print(f"{song[:40]:40} key shift {ch['transpose']:>2}  fit {ch['mean_fit']:.2f}  {len(ch['segments'])} segs | {seq}")
        index.append({"song_id": song, "title": chart["title"], "artist": chart["artist"], "tempo": chart["tempo"],
                      "mean_fit": ch["mean_fit"], "transpose": ch["transpose"], "chords": v})
    (out_dir / "index.json").write_text(json.dumps(sorted(index, key=lambda x: x["title"]), indent=1))


if __name__ == "__main__":
    main()
