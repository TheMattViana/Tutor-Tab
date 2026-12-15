"""Cheap, deterministic screening of tutorial transcripts: does the teacher say positions out loud?

These counts only rank candidates. They are not extraction (that is RQ1) and they never decide
on their own; Claude Code + the human review the ranked list.
"""
import re

_NUM = (r"(?:open|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
        r"fourteen|fifteen|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
        r"eleventh|twelfth|\d{1,2}(?:st|nd|rd|th)?)")

PATTERNS = {
    # "third fret", "fret five", "5th fret"
    "fret": re.compile(rf"\b{_NUM}\s+fret\b|\bfret\s+(?:number\s+)?{_NUM}\b"),
    # "B string", "the high e string", "second string", "be string" (ASR)
    "string": re.compile(rf"\b(?:low\s+e|high\s+e|{_NUM}|[abdge]|be|gee)\s+string\b"),
    "finger": re.compile(r"\b(?:index|middle|ring|pinky|first|second|third|fourth|1st|2nd|3rd|4th)\s+finger\b"),
    "section": re.compile(r"\b(?:verse|chorus|pre-chorus|bridge|intro|outro|solo|riff|turnaround|lick)s?\b"),
}

LESSON_TITLE = re.compile(r"lesson|tutorial|how to play|learn|guitar\s+(?:lesson|tutorial)|easy\s+guitar", re.I)


def screen(text: str, duration_s: float | None) -> dict:
    t = text.lower()
    counts = {k: len(p.findall(t)) for k, p in PATTERNS.items()}
    minutes = max((duration_s or 0) / 60, 1.0)
    position = counts["fret"] + counts["string"]
    counts["position_per_min"] = round(position / minutes, 2)
    # Ranking score: position talk dominates, section talk is a bonus (needed for structure work)
    counts["score"] = round(counts["position_per_min"] + 0.2 * min(counts["section"], 30) / minutes * 10, 2)
    return counts
