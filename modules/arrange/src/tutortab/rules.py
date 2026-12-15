"""RQ1 rule-based baseline: hand-written grammar over number words, string names and fret patterns.

Deliberately simple, as in the proposal: no resolution of relative references ("same shape, up
two"), no self-correction handling. Relative-sounding mentions are emitted with
reference.kind="relative" and empty positions so they count as misses, not as wrong guesses.

Input: a timed word list [(time_s, word)], built from WhisperX/MLX JSON or caption TSV.
Output: events matching schema/event.schema.json (source="rules").
"""
import json
import re
from pathlib import Path

ORD = {
    "open": 0, "zero": 0, "one": 1, "first": 1, "two": 2, "second": 2, "three": 3, "third": 3,
    "four": 4, "fourth": 4, "five": 5, "fifth": 5, "six": 6, "sixth": 6, "seven": 7, "seventh": 7,
    "eight": 8, "eighth": 8, "nine": 9, "ninth": 9, "ten": 10, "tenth": 10, "eleven": 11,
    "eleventh": 11, "twelve": 12, "twelfth": 12, "thirteen": 13, "thirteenth": 13, "fourteen": 14,
    "fourteenth": 14, "fifteen": 15, "fifteenth": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_NUMTOK = r"(?:\d{1,2}(?:st|nd|rd|th)?|" + "|".join(sorted(ORD, key=len, reverse=True)) + r")"

# string names -> string number (1 = high E)
STRING_NAMES = [
    (r"high\s+e|little\s+e|skinny(?:\s+e)?|thinnest", 1),
    (r"low\s+e|big\s+e|thick(?:est)?(?:\s+e)?|fat(?:test)?(?:\s+e)?", 6),
    (r"b|be|bee", 2), (r"g|gee", 3), (r"d|dee", 4), (r"a", 5),
]
FRET_RE = re.compile(rf"\b(?P<n>{_NUMTOK})\s+fret\b|\bfret\s+(?:number\s+)?(?P<n2>{_NUMTOK})\b|\b(?P<open>open)\s+(?=\w+\s+string)")
STRING_NUM_RE = re.compile(rf"\b(?P<n>{_NUMTOK})\s+string\b")
STRING_NAME_RE = re.compile(r"\b(?:the\s+)?(?P<name>" + "|".join(p for p, _ in STRING_NAMES) + r")\s+string\b")
FINGER_RE = re.compile(r"\b(?P<f>index|middle|ring|pinky|pinkie|thumb|first|second|third|fourth|1st|2nd|3rd|4th)\s+finger\b")
TECH_RE = {
    "hammer-on": re.compile(r"\bhammer(?:ing)?[\s-]*(?:on|it)\b|\bhammer\b"),
    "pull-off": re.compile(r"\bpull(?:ing)?[\s-]*off\b"),
    "slide": re.compile(r"\bslid(?:e|ing)\b"),
    "bend": re.compile(r"\bbend(?:ing)?\b"),
    "vibrato": re.compile(r"\bvibrato\b"),
    "mute": re.compile(r"\bmut(?:e|ing)\b|\bpalm\s+mute\b"),
}
# "second fret of the A", "third fret on the low E (string)": string named right after the fret,
# with or without the word "string". A bare "E" is ambiguous (high or low), so it is not resolved.
FRET_OF_RE = re.compile(rf"\b(?P<n>{_NUMTOK})\s+fret\s+(?:of|on)\s+the\s+(?P<name>high\s+e|low\s+e|little\s+e|big\s+e|b|be|bee|g|gee|d|dee|a|e)\b(?:\s+string)?")
CAPO_RE = re.compile(rf"\bcapo\s+(?:on\s+)?(?:the\s+)?{_NUMTOK}\s+fret\b|\b{_NUMTOK}\s+fret\s+capo\b")
CHORD_RE = re.compile(
    r"\b(?P<root>[a-g])(?P<acc>\s*(?:sharp|flat|#|b(?=\s)))?\s*(?P<qual>minor\s+seven(?:th)?|major\s+seven(?:th)?|"
    r"minor|major|seven(?:th)?|dominant\s+seven|m7|maj7|sus\s*[24]|add\s*9|diminished|dim|augmented|m)?\s+chord\b")
RELATIVE_RE = re.compile(r"\bsame\s+(?:thing|shape|pattern|note)\b|\bup\s+(?:two|one|three|a\s+fret|\d)\b|\bdown\s+(?:two|one|three|a\s+fret|\d)\b|\bone\s+fret\s+(?:higher|lower)\b")
FINGERS = {"index": "index", "first": "index", "1st": "index", "middle": "middle", "second": "middle",
           "2nd": "middle", "ring": "ring", "third": "ring", "3rd": "ring", "pinky": "pinky",
           "pinkie": "pinky", "fourth": "pinky", "4th": "pinky", "thumb": "thumb"}
WINDOW_WORDS = 12  # a fret and a string mention this close together are paired


def _num(tok: str) -> int | None:
    tok = tok.lower()
    if tok in ORD:
        return ORD[tok]
    m = re.match(r"(\d{1,2})", tok)
    return int(m.group(1)) if m else None


def _string_from_name(name: str) -> int:
    for pat, n in STRING_NAMES:
        if re.fullmatch(pat, name):
            return n
    raise ValueError(name)


def words_from_whisper(path: Path) -> list[tuple[float, str]]:
    d = json.loads(Path(path).read_text())
    return [(w["start"], w["word"].strip()) for s in d.get("segments", []) for w in s.get("words", []) if "start" in w]


def words_from_caption_tsv(text: str) -> list[tuple[float, str]]:
    """Caption lines have one start time each; spread words evenly until the next line."""
    lines = []
    for ln in text.splitlines():
        if "\t" in ln:
            t, s = ln.split("\t", 1)
            lines.append((float(t), s))
    out = []
    for i, (t, s) in enumerate(lines):
        toks = s.split()
        nxt = lines[i + 1][0] if i + 1 < len(lines) else t + 0.4 * len(toks)
        step = max(nxt - t, 0.1) / max(len(toks), 1)
        out += [(t + k * step, w) for k, w in enumerate(toks)]
    return out


def extract(words: list[tuple[float, str]], video_id: str) -> list[dict]:
    # Normalised text with a char-offset -> word-index map so regex hits get timestamps.
    text, starts = "", []
    for _, w in words:
        starts.append(len(text))
        text += re.sub(r"[^\w#'-]", " ", w.lower()) + " "

    def widx(char_pos: int) -> int:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= char_pos:
                lo = mid
            else:
                hi = mid - 1
        return lo

    capo_spans = [(m.start(), m.end()) for m in CAPO_RE.finditer(text)]
    frets, events, used_strings = [], [], set()
    for m in FRET_OF_RE.finditer(text):
        n = _num(m.group("n"))
        if n is not None and n <= 24:
            a, b = widx(m.start()), widx(m.end() - 1)
            name = m.group("name").strip()
            form = "bare_e" if name == "e" else "named"
            string = None if name == "e" else _string_from_name(name)
            events.append(_event(words, video_id, a, b, string=string, fret=n, string_form=form))
    covered = {i for e in events for i in range(e["_lo"], e["_hi"] + 1)}
    for m in FRET_RE.finditer(text):
        if any(c0 <= m.start() < c1 for c0, c1 in capo_spans) or widx(m.start()) in covered:
            continue
        n = 0 if m.group("open") else _num(m.group("n") or m.group("n2"))
        if n is not None and n <= 24:
            frets.append((widx(m.start()), widx(m.end() - 1), n))
    strings = []
    for m in STRING_NUM_RE.finditer(text):
        n = _num(m.group("n"))
        if n and 1 <= n <= 6 and widx(m.start()) not in covered:
            strings.append((widx(m.start()), widx(m.end() - 1), n, "ordinal"))
    for m in STRING_NAME_RE.finditer(text):
        if widx(m.start()) not in covered:
            strings.append((widx(m.start()), widx(m.end() - 1), _string_from_name(m.group("name").strip()), "named"))
    strings.sort()

    for f0, f1, fret in frets:
        best = None
        for si, (s0, s1, sn, form) in enumerate(strings):
            dist = min(abs(s0 - f1), abs(f0 - s1))
            if dist <= WINDOW_WORDS and si not in used_strings and (best is None or dist < best[0]):
                best = (dist, si, s0, s1, sn, form)
        lo, hi = f0, f1
        string = form = None
        if best:
            _, si, s0, s1, string, form = best
            used_strings.add(si)
            lo, hi = min(f0, s0), max(f1, s1)
        events.append(_event(words, video_id, lo, hi, string=string, fret=fret, string_form=form))
    # strings mentioned with no fret nearby (e.g. "open B string" handled above; "play the G string")
    for si, (s0, s1, sn, form) in enumerate(strings):
        if si not in used_strings:
            events.append(_event(words, video_id, s0, s1, string=sn, fret=None, string_form=form))
    for m in CHORD_RE.finditer(text):
        name = m.group("root").upper() + _acc(m.group("acc")) + _qual(m.group("qual"))
        a, b = widx(m.start()), widx(m.end() - 1)
        events.append(_event(words, video_id, a, b, chord={"name": name, "shape": None}))
    for m in RELATIVE_RE.finditer(text):
        a, b = widx(m.start()), widx(m.end() - 1)
        if not any(e["_lo"] <= a <= e["_hi"] for e in events):
            events.append(_event(words, video_id, a, b, relative=True))

    events.sort(key=lambda e: (e["utterance_start"], e["_lo"]))
    for i, e in enumerate(events):
        ctx = text_window(words, e["_lo"], e["_hi"], pad=6)
        fm = FINGER_RE.search(ctx.lower())
        if fm and e.get("fret") is not None:
            e["finger"] = FINGERS[fm.group("f")]
        for tech, rx in TECH_RE.items():
            if rx.search(ctx.lower()) and e.get("fret") is not None:
                e["technique"] = tech
                break
        e["event_id"] = f"{video_id}-r{i:04d}"
        del e["_lo"], e["_hi"]
    return events


def enrich(events: list[dict], words: list[tuple[float, str]], max_candidates: int = 12) -> list[dict]:
    """Attach the capo/tuning context in force at each event and its candidate readings."""
    from .context import context_at, extract_context
    from .pitch import candidates

    ctx = extract_context(words)
    for e in events:
        c = context_at(ctx, e["utterance_start"])
        e["context"] = c
        e["candidates"] = candidates(e, c)[:max_candidates]
    return events


def text_window(words, lo, hi, pad=0) -> str:
    return " ".join(w for _, w in words[max(lo - pad, 0): hi + 1 + pad])


def _acc(acc: str | None) -> str:
    if not acc:
        return ""
    acc = acc.strip()
    return "#" if acc in ("sharp", "#") else "b"


def _qual(q: str | None) -> str:
    if not q:
        return ""
    q = re.sub(r"\s+", " ", q.strip())
    table = {"minor": "m", "m": "m", "major": "", "seven": "7", "seventh": "7", "dominant seven": "7",
             "minor seven": "m7", "minor seventh": "m7", "m7": "m7", "major seven": "maj7",
             "major seventh": "maj7", "maj7": "maj7", "diminished": "dim", "dim": "dim", "augmented": "aug"}
    if q in table:
        return table[q]
    return q.replace(" ", "")


def _event(words, video_id, lo, hi, string=None, fret=None, chord=None, relative=False, string_form=None) -> dict:
    return {
        "video_id": video_id, "event_id": "", "_lo": lo, "_hi": hi,
        "utterance_start": round(words[lo][0], 2),
        "utterance_end": round(words[min(hi + 1, len(words) - 1)][0] if hi + 1 < len(words) else words[hi][0] + 0.5, 2),
        "text": text_window(words, lo, hi, pad=3),
        "string": string, "string_form": string_form, "fret": fret, "finger": None, "technique": None, "chord": chord,
        "reference": {"kind": "relative" if relative else "explicit", "antecedent": None},
        "played_time": None, "verified": None, "source": "rules",
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the rule baseline over transcripts.")
    ap.add_argument("ids", nargs="*", help="video ids (default: all available)")
    ap.add_argument("--from", dest="src", choices=["whisper", "captions"], default="whisper")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    if a.src == "whisper":
        files = {p.stem: p for p in (root / "data/transcripts/whisperx").glob("*.json")}
    else:
        files = {p.stem: p for p in (root / "data/candidates/captions").glob("*.tsv")}
    ids = a.ids or sorted(files)
    out_dir = root / "outputs/extractions" / ("rules" if a.src == "whisper" else "rules-captions")
    out_dir.mkdir(parents=True, exist_ok=True)
    for vid in ids:
        words = words_from_whisper(files[vid]) if a.src == "whisper" else words_from_caption_tsv(files[vid].read_text())
        evs = enrich(extract(words, vid), words)
        (out_dir / f"{vid}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
        print(f"{vid}: {len(evs)} events")


if __name__ == "__main__":
    main()
