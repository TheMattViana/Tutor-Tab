"""Identify the song, version and lesson scope behind messy tutorial titles (LLM, cached).

python -m tutortab.identify --tag clapton  ->  data/candidates/identified.csv (merged by video_id)
"""
import argparse
import csv
import json
from pathlib import Path

from .llm import cached_message, text_of

ROOT = Path(__file__).resolve().parents[2]
CAND = ROOT / "data/candidates/videos.csv"
OUT = ROOT / "data/candidates/identified.csv"
FIELDS = ["video_id", "artist", "song", "version", "scope", "category", "song_id"]
MODEL = "claude-haiku-5-5"

SYSTEM = """You label YouTube guitar lesson titles. For each title return:
- artist: performing artist of the song being taught (e.g. "Eric Clapton", "Cream", "Derek and the Dominos"); "" if it is not a specific song.
- song: canonical song title, no extra words ("Layla", "Tears in Heaven"); "" if not a specific song.
- version: which recording the lesson follows: "unplugged", "electric", "studio", "live", "acoustic", or "" if unclear. (Layla unplugged and Layla electric are different arrangements.)
- scope: "full" (whole song), "part" (intro / solo / riff / one section), "style" (licks, techniques, "in the style of", no single song), or "other".
- category: "open_chord" (strummed or fingerpicked chord accompaniment), "riff_solo" (single-note riffs, licks, solos), or "jazz_bossa".
Return ONLY a JSON object mapping each video_id to {"artist","song","version","scope","category"}."""


def slug(*parts: str) -> str:
    import re
    s = "-".join(p for p in parts if p).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def identify(rows: list[dict], batch: int = 30) -> dict[str, dict]:
    out = {}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        listing = "\n".join(f"{r['video_id']}\t{r['channel']}\t{r['title']}" for r in chunk)
        resp = cached_message(MODEL, [{"role": "user", "content": f"video_id\tchannel\ttitle\n{listing}"}],
                              system=SYSTEM, max_tokens=16000)
        text = text_of(resp)
        text = text[text.find("{"): text.rfind("}") + 1]
        out.update(json.loads(text))
        u = resp["usage"]
        print(f"batch {i // batch + 1}: {len(chunk)} titles, in={u['input_tokens']} out={u['output_tokens']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="tag or comma-separated tags")
    a = ap.parse_args()
    with open(CAND, newline="") as f:
        tags = set(a.tag.split(","))
        rows = [r for r in csv.DictReader(f) if r["tag"] in tags and r["screened"] == "1" and r["caption_kind"] in ("auto", "manual")
                and (r.get("lesson_title") == "1" or r["tag"] == "clapton")]
    existing = {}
    if OUT.exists():
        with open(OUT, newline="") as f:
            existing = {r["video_id"]: r for r in csv.DictReader(f)}
    todo = [r for r in rows if r["video_id"] not in existing]
    print(f"{len(rows)} screened rows, {len(todo)} to identify")
    got = identify(todo) if todo else {}
    for vid, d in got.items():
        d = {k: (d.get(k) or "") for k in ("artist", "song", "version", "scope", "category")}
        d["song_id"] = slug(d["song"], d["version"] if d["version"] in ("unplugged", "electric", "live") else "", d["artist"]) if d["song"] else ""
        existing[vid] = {"video_id": vid, **d}
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for vid in sorted(existing):
            w.writerow({k: existing[vid].get(k, "") for k in FIELDS})
    print(f"wrote {OUT.relative_to(ROOT)} ({len(existing)} rows)")


if __name__ == "__main__":
    main()
