"""Sanity-check a Whisper transcript against the YouTube captions for the same video.

Whisper sometimes collapses into repeated "Music" / "!" segments and drops all speech. Compare
real words per minute with the captions; if Whisper has far fewer, the transcript is degenerate.

Usage: python -m tutortab.asr_check <video_id>   (exit 0 = ok, 3 = degenerate)
"""
import json
import re
import sys
from pathlib import Path

from .captions import parse_vtt

JUNK = re.compile(r"^\W*(?:music|applause|laughter|silence)?\W*$", re.I)
MIN_RATIO = 0.5  # whisper must have at least half the caption word count


def whisper_words(path: Path) -> int:
    d = json.loads(path.read_text())
    n = 0
    for s in d.get("segments", []):
        for w in s.get("words", []):
            if not JUNK.match(w.get("word", "")):
                n += 1
    return n


def caption_words(vid: str, root: Path) -> int | None:
    files = sorted((root / "data/transcripts/youtube").glob(f"{vid}.*.vtt"))
    if not files:
        cand = root / f"data/candidates/captions/{vid}.tsv"
        if cand.exists():
            return sum(len(ln.split("\t", 1)[1].split()) for ln in cand.read_text().splitlines() if "\t" in ln)
        return None
    lines = parse_vtt(files[0].read_text(errors="replace"))
    return sum(len(s.split()) for _, s in lines if not JUNK.match(s))


def is_original(vid: str, root: Path) -> bool:
    import csv
    man = root / "data/manifest.csv"
    if not man.exists():
        return False
    return any(r["video_id"] == vid and r["kind"] == "original" for r in csv.DictReader(open(man)))


def check(vid: str, root: Path) -> tuple[bool, str]:
    w = whisper_words(root / f"data/transcripts/whisperx/{vid}.json")
    if is_original(vid, root):
        # original recordings are songs (often instrumental); only notes + chroma are used from them
        return True, f"original recording: transcript not required (whisper={w} words)"
    c = caption_words(vid, root)
    if c is None:
        ok = w >= 50
        return ok, f"whisper={w} words, no captions to compare (need >= 50)"
    ratio = w / max(c, 1)
    return ratio >= MIN_RATIO, f"whisper={w} captions={c} ratio={ratio:.2f} (need >= {MIN_RATIO})"


def main() -> None:
    root = Path.cwd()
    args = [a for a in sys.argv[1:] if a != "--"]
    ok, msg = check(args[0], root)
    print(("ASR OK: " if ok else "ASR DEGENERATE: ") + msg)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
