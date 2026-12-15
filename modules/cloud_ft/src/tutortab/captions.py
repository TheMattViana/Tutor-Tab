"""Parse YouTube WebVTT captions (incl. rolling auto-captions) into timed plain-text lines."""
import re

_TS = re.compile(r"(\d+):(\d{2}):(\d{2})\.(\d{3})")
_TAG = re.compile(r"<[^>]+>")


def _secs(ts: str) -> float:
    h, m, s, ms = map(int, _TS.match(ts).groups())
    return h * 3600 + m * 60 + s + ms / 1000


def parse_vtt(text: str) -> list[tuple[float, str]]:
    """Return [(cue_start_seconds, line_text)], with auto-caption rolling duplicates removed."""
    out: list[tuple[float, str]] = []
    seen_recent: list[str] = []
    start = None
    for raw in text.splitlines():
        line = raw.strip()
        if "-->" in line:
            start = _secs(line.split("-->")[0].strip())
            continue
        if not line or start is None or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        clean = re.sub(r"\s+", " ", _TAG.sub("", line)).strip()
        if not clean or clean in seen_recent:
            continue
        out.append((start, clean))
        seen_recent = (seen_recent + [clean])[-3:]
    return out


def to_tsv(lines: list[tuple[float, str]]) -> str:
    return "".join(f"{t:.2f}\t{s}\n" for t, s in lines)


def from_tsv(text: str) -> list[tuple[float, str]]:
    rows = []
    for ln in text.splitlines():
        if "\t" in ln:
            t, s = ln.split("\t", 1)
            rows.append((float(t), s))
    return rows
