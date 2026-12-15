"""What the transcribe pipeline accepts as a source, checked before anything reaches a subprocess.

Standard library only and Python 3.9 compatible: `scripts/serve_app.py` (run with macOS /usr/bin/python3)
uses it to validate the YouTube box, and `scripts/transcribe.py` uses it for its argument.

    parse_youtube("https://youtu.be/Q_L-0Ryhmic")  -> "Q_L-0Ryhmic"
    parse_youtube("Q_L-0Ryhmic")                   -> "Q_L-0Ryhmic"
    parse_youtube("rm -rf /")                      -> None

Accepted: a bare 11-character id, or an http(s) URL on youtube.com / www. / m. / music. youtube.com,
youtube-nocookie.com or youtu.be in the forms watch?v=<id>, youtu.be/<id>, /shorts/<id>, /embed/<id>,
/live/<id>, /v/<id>. Anything else (other hosts, other schemes, playlists without v=, ids of another
length or alphabet, whitespace inside, more than 300 characters) is rejected. The id returned is the only
thing passed on; the user's text never is.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
         "youtube-nocookie.com", "www.youtube-nocookie.com"}
SHORT_HOSTS = {"youtu.be", "www.youtu.be"}
PATH_FORMS = ("shorts", "embed", "live", "v")
MAX_LEN = 300


def is_video_id(s) -> bool:
    return isinstance(s, str) and bool(ID_RE.match(s))


def parse_youtube(text) -> str | None:
    """The 11-character video id named by `text`, or None if `text` is not a YouTube video link or id."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s or len(s) > MAX_LEN or any(c.isspace() for c in s):
        return None
    if ID_RE.match(s):
        return s
    if "://" not in s:                      # "youtube.com/watch?v=..." typed without a scheme
        s = "https://" + s
    try:
        u = urlsplit(s)
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or u.username or u.password:
        return None
    try:
        host = (u.hostname or "").lower()
        if u.port not in (None, 80, 443):
            return None
    except ValueError:
        return None
    parts = [p for p in u.path.split("/") if p]
    cand = None
    if host in SHORT_HOSTS:
        cand = parts[0] if len(parts) == 1 else None
    elif host in HOSTS:
        if parts == ["watch"]:
            v = parse_qs(u.query).get("v", [])
            cand = v[0] if len(v) == 1 else None
        elif len(parts) == 2 and parts[0] in PATH_FORMS:
            cand = parts[1]
    return cand if cand is not None and ID_RE.match(cand) else None


def watch_url(video_id: str) -> str:
    if not is_video_id(video_id):
        raise ValueError(f"not a YouTube video id: {video_id!r}")
    return "https://www.youtube.com/watch?v=" + video_id


BOT_CHECK_MARKERS = ("Sign in to confirm you", "confirm you're not a bot", "confirm you’re not a bot")


def is_bot_check(stderr: str) -> bool:
    """Did yt-dlp fail because YouTube asked to confirm we are not a bot?"""
    s = stderr or ""
    return any(m in s for m in BOT_CHECK_MARKERS)
