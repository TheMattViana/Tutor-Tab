"""Video-level context from speech: capo position and tuning, time-stamped (they can change).

context_at(ctx, t) returns the capo/tuning active at time t. Unknown stays None; pitch.py turns
None into several candidate readings instead of guessing.
"""
import re

from .rules import _NUMTOK, _num

CAPO_PATTERNS = [
    re.compile(rf"\bcapo\s+(?:on\s+|at\s+|to\s+)?(?:the\s+)?(?P<n>{_NUMTOK})(?:\s+fret)?\b"),
    re.compile(rf"\b(?P<n>{_NUMTOK})\s+fret\s+capo\b"),
    re.compile(rf"\bmove\s+(?:the\s+|your\s+)?capo\s+(?:up\s+|down\s+)?to\s+(?:the\s+)?(?P<n>{_NUMTOK})"),
]
CAPO_OFF = re.compile(r"\b(?:no\s+capo|without\s+(?:a|the)\s+capo|take\s+(?:the\s+|your\s+)?capo\s+off|capo\s+off|remove\s+(?:the\s+)?capo)\b")
TUNING_PATTERNS = [
    ("half_step_down", re.compile(r"\b(?:half[\s-]step\s+down|down\s+a\s+half[\s-]step|tuned?\s+down\s+(?:a\s+)?half|e[\s-]?flat\s+(?:standard\s+)?tuning|eb\s+tuning)\b")),
    ("whole_step_down", re.compile(r"\b(?:whole[\s-]step\s+down|down\s+a\s+whole[\s-]step|d\s+standard)\b")),
    ("drop_d", re.compile(r"\bdrop(?:ped)?\s+d\b")),
    ("open_g", re.compile(r"\bopen\s+g\s+tuning\b")),
    ("open_d", re.compile(r"\bopen\s+d\s+tuning\b")),
    ("open_e", re.compile(r"\bopen\s+e\s+tuning\b")),
    ("dadgad", re.compile(r"\bd\s*a\s*d\s*g\s*a\s*d\b|\bdadgad\b")),
    ("standard", re.compile(r"\bstandard\s+tuning\b")),
]


def extract_context(words: list[tuple[float, str]]) -> list[dict]:
    """Return time-ordered context changes: {"time", "capo"} or {"time", "tuning"}, with the text."""
    text, starts = "", []
    for _, w in words:
        starts.append(len(text))
        text += re.sub(r"[^\w#'-]", " ", w.lower()) + " "

    def t_at(pos: int) -> float:
        i = max(k for k, s in enumerate(starts) if s <= pos) if starts else 0
        return words[i][0]

    out = []
    for rx in CAPO_PATTERNS:
        for m in rx.finditer(text):
            n = _num(m.group("n"))
            if n is not None and 0 < n <= 12:
                out.append({"time": t_at(m.start()), "capo": n, "text": text[m.start(): m.end()]})
    for m in CAPO_OFF.finditer(text):
        out.append({"time": t_at(m.start()), "capo": 0, "text": m.group(0)})
    for name, rx in TUNING_PATTERNS:
        for m in rx.finditer(text):
            out.append({"time": t_at(m.start()), "tuning": name, "text": m.group(0)})
    out.sort(key=lambda c: c["time"])
    return out


def context_at(ctx: list[dict], t: float) -> dict:
    """Capo/tuning in force at time t. A capo said within 30 s *after* t also counts when nothing
    came before (teachers often play first, then say "capo on 2")."""
    capo = tuning = None
    for c in ctx:
        if c["time"] <= t:
            capo = c.get("capo", capo)
            tuning = c.get("tuning", tuning)
    if capo is None:
        later = [c for c in ctx if "capo" in c and t < c["time"] <= t + 30]
        capo = later[0]["capo"] if later else None
    return {"capo": capo, "tuning": tuning}
