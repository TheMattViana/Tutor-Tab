"""CLOUD. Build a proposed wave of songs + videos from screened, identified candidates.

Reproducible record of selection decisions (Claude Code). Writes `proposed` rows to
data/songs.csv and data/manifest.csv, and a review table to docs/reports/proposal-<wave>.md.
The human approves by moving rows to `todo`.

python scripts/propose_wave.py clapton-w1 [--originals]

Original recordings are off by default: automatic picks were often the wrong version or
artist (2022 "Unplugged... 30 years later" remakes, Tracy Chapman, Blues Brothers), so originals
get a separate, checked pass.
"""
import csv
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab.check_data import COLUMNS, SONG_COLUMNS  # noqa: E402

WAVES = {
    "clapton-w1": {
        "tag": "clapton",
        # identifier naming duplicates -> one song id (same recording)
        "merge": {
            "crossroads-live-cream": "crossroads-cream",
            "layla-eric-clapton": "layla-electric-derek-and-the-dominos",
            "nobody-knows-when-you-re-down-and-out-eric-clapton": "nobody-knows-you-when-you-re-down-and-out-unplugged-eric-clapton",
            "nobody-knows-you-when-you-re-down-and-out-eric-clapton": "nobody-knows-you-when-you-re-down-and-out-unplugged-eric-clapton",
            "lay-down-sally-electric-eric-clapton": "lay-down-sally-eric-clapton",
            "old-love-derek-and-the-dominos": "old-love-unplugged-eric-clapton",
            "born-under-a-bad-sign-eric-clapton": "born-under-a-bad-sign-cream",
            "spoonful-live-cream": "spoonful-cream",
            "hey-hey-big-bill-broonzy": "hey-hey-unplugged-eric-clapton",
            "hey-hey-eric-clapton": "hey-hey-unplugged-eric-clapton",
        },
        # hand-picked: 10 songs, 7 channels, 6-16 min, chord + solo material (~2 h)
        "gold": ["JwNIReEjQAk", "nPgy-U6pG9M", "HoMsYFtKKE0", "xVFMSPlj3Nc", "AL0NDmLbRJ4",
                 "I4P47YlmQCA", "XxM_CCIN2Bc", "VhdtxoqM054", "MCjSR5wRZn0", "iLA1ySv92H8"],
        # few-shot sources: short/dense, songs NOT in gold
        "fewshot": ["UAUNxJXlOBs", "S5nITwkg1II", "MGRJ8PfMPw4", "IE5PmhENNB8"],
        "per_song": 3,
        "tags": ["clapton"],
        "min_position_per_min": 1.5,
        "min_duration_s": 180,
    }
}

WAVES["channels-w2"] = {
    # Scale-up wave (all silver): best position-talk lessons from the teaching channels, many artists.
    "tags": ["marty", "justin_songs", "gz2h"],
    "merge": {}, "gold": [], "fewshot": [],
    "per_song": 2, "min_position_per_min": 2.0, "min_duration_s": 300, "max_duration_s": 2100,
    "max_tutorials": 150,
}

SONG_NAME = {}  # song_id -> (artist, title, version), filled from identified.csv


def search(q: str, n: int = 6) -> list[dict]:
    res = subprocess.run(["yt-dlp", "--flat-playlist", "-J", "--no-warnings", f"ytsearch{n}:{q}"],
                         capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        return []
    return json.loads(res.stdout).get("entries") or []


def pick_original(artist: str, song: str, version: str) -> dict | None:
    """Prefer the artist's auto-generated '- Topic' upload whose title matches the song (and version)."""
    q = f"{artist} {song} {'unplugged' if version == 'unplugged' else ''} official audio".strip()
    hits = search(q)
    time.sleep(3)
    key = re.sub(r"[^a-z0-9]", "", song.lower())[:12]

    def ok(e):
        t = (e.get("title") or "").lower()
        if key not in re.sub(r"[^a-z0-9]", "", t):
            return False
        if any(x in t for x in ("lesson", "tutorial", "cover", "how to", "karaoke", "backing track", "reaction")):
            return False
        if version == "unplugged" and "unplugged" not in t and "acoustic" not in t:
            return False
        if version != "unplugged" and "unplugged" in t:
            return False
        return (e.get("duration") or 0) > 90

    good = [e for e in hits if ok(e)]
    good.sort(key=lambda e: (not (e.get("channel") or "").endswith("- Topic"), -(e.get("view_count") or 0)))
    return good[0] if good else None


def main() -> None:
    wave = sys.argv[1]
    with_originals = "--originals" in sys.argv
    cfg = WAVES[wave]
    V = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/candidates/videos.csv"))}
    ident = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/candidates/identified.csv"))}
    by_song = defaultdict(list)
    for vid, i in ident.items():
        v = V.get(vid)
        if v is None or v["tag"] not in cfg.get("tags", [v["tag"]]):
            continue
        sid = cfg["merge"].get(i["song_id"], i["song_id"])
        if not sid or i["scope"] not in ("full", "part"):
            continue
        if float(v["duration_s"] or 0) > cfg.get("max_duration_s", 1e9):
            continue
        if float(v["duration_s"] or 0) < cfg["min_duration_s"] or float(v["position_per_min"]) < cfg["min_position_per_min"]:
            continue
        by_song[sid].append(vid)
        SONG_NAME.setdefault(sid, (i["artist"], i["song"], i["version"], i["category"]))

    forced = set(cfg["gold"]) | set(cfg["fewshot"])
    chosen = {}
    for sid, vids in by_song.items():
        vids.sort(key=lambda x: -float(V[x]["score"]))
        picked = [v for v in vids if v in forced]
        seen_channels = {V[v]["channel"] for v in picked}
        for v in vids:  # distinct channels first, then fill
            if len(picked) >= cfg["per_song"]:
                break
            if v not in picked and V[v]["channel"] not in seen_channels:
                picked.append(v)
                seen_channels.add(V[v]["channel"])
        for v in vids:
            if len(picked) >= cfg["per_song"]:
                break
            if v not in picked:
                picked.append(v)
        chosen[sid] = picked

    # skip lessons already in the manifest, then cap the wave: best-scoring songs first
    have = {r["video_id"] for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}
    chosen = {sid: [v for v in vs if v not in have] for sid, vs in chosen.items()}
    chosen = {sid: vs for sid, vs in chosen.items() if vs}
    if cfg.get("max_tutorials"):
        kept, n = {}, 0
        for sid in sorted(chosen, key=lambda s: -max(float(V[v]["score"]) for v in chosen[s])):
            if n + len(chosen[sid]) > cfg["max_tutorials"]:
                continue
            kept[sid] = chosen[sid]
            n += len(chosen[sid])
        chosen = kept

    gold_songs = {s for s, vs in chosen.items() if any(v in cfg["gold"] for v in vs)}
    few_songs = {s for s, vs in chosen.items() if any(v in cfg["fewshot"] for v in vs)}
    assert not gold_songs & few_songs, f"few-shot songs overlap gold: {gold_songs & few_songs}"
    missing = forced - {v for vs in chosen.values() for v in vs}
    assert not missing, f"forced videos not eligible: {missing}"

    manifest, songs, review = [], [], []
    for sid in sorted(chosen, key=lambda s: (s not in gold_songs, s)):
        artist, title, version, category = SONG_NAME[sid]
        orig = pick_original(artist, title, version) if with_originals else None
        songs.append({"song_id": sid, "artist": artist, "title": title, "category": category, "tab_url": "",
                      "tab_file": "", "status": "proposed", "notes": f"wave {wave}; version={version or 'n/a'}"})
        for v in chosen[sid]:
            split = "gold" if v in cfg["gold"] else "fewshot" if v in cfg["fewshot"] else "silver"
            r = V[v]
            manifest.append({"video_id": v, "url": r["url"], "kind": "tutorial", "song_id": sid, "title": r["title"],
                             "channel": r["channel"], "category": ident[v]["category"] or category, "split": split,
                             "duration_s": r["duration_s"], "status": "proposed",
                             "notes": f"score={r['score']} pos/min={r['position_per_min']} scope={ident[v]['scope']}"})
            review.append((sid, split, v, r["channel"], round(float(r["duration_s"]) / 60), r["score"], r["title"]))
        if orig:
            manifest.append({"video_id": orig["id"], "url": f"https://www.youtube.com/watch?v={orig['id']}",
                             "kind": "original", "song_id": sid, "title": orig.get("title") or "",
                             "channel": orig.get("channel") or "", "category": category, "split": "",
                             "duration_s": int(orig.get("duration") or 0), "status": "proposed",
                             "notes": "auto-picked original recording: CHECK version"})
            review.append((sid, "original", orig["id"], orig.get("channel") or "", round((orig.get("duration") or 0) / 60),
                           "", orig.get("title") or ""))
        elif with_originals:
            review.append((sid, "original", "-", "", 0, "", "NOT FOUND: needs a manual pick"))
        print(f"{sid}: {len(chosen[sid])} tutorials, original={'yes' if orig else 'NO'}", flush=True)

    def merge_write(path, cols, new_rows, key):
        old = list(csv.DictReader(open(path))) if path.exists() else []
        have = {r[key] for r in old}
        rows = old + [r for r in new_rows if r[key] not in have]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    merge_write(ROOT / "data/songs.csv", SONG_COLUMNS, songs, "song_id")
    merge_write(ROOT / "data/manifest.csv", COLUMNS, manifest, "video_id")

    tut = [r for r in review if r[1] != "original"]
    mins = lambda s: sum(r[4] for r in tut if r[1] == s)  # noqa: E731
    lines = [f"# Proposal {wave}", "",
             f"{len(chosen)} songs, {len(tut)} tutorials ({sum(r[4] for r in tut)} min). "
             f"Gold {sum(r[1]=='gold' for r in tut)} ({mins('gold')} min), few-shot {sum(r[1]=='fewshot' for r in tut)}, "
             f"silver {sum(r[1]=='silver' for r in tut)}." + ("" if with_originals else " Original recordings: separate pass (not in this wave)."),
             "", "**To approve:** change `status` from `proposed` to `todo` in `data/manifest.csv` and `data/songs.csv` "
             "(or tell Claude Code which rows to approve).",
             "", "| song_id | split | video | channel | min | score | title |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {s} | {sp} | [{v}](https://www.youtube.com/watch?v={v}) | {c} | {m} | {sc} | {t[:70].replace('|', '/')} |"
              for s, sp, v, c, m, sc, t in review]
    out = ROOT / f"docs/reports/proposal-{wave}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
