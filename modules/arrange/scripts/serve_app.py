"""Serve the app locally: model transcriptions, their recordings, and the YouTube box's transcribe jobs.

    /usr/bin/python3 scripts/serve_app.py [--port 8010] [--audio-dir DIR ...] [--python PATH]

  /                         app/ (index.html is the built page; run app/build.sh first)
  /audio/<video_id>         the recording, from the audio dirs (data/audio, ../gta-features/data/audio),
                            extension found here, with HTTP Range support so the player can seek
  /transcriptions/<id>.json a model transcription (app/transcriptions/, made by scripts/transcribe.py)
  GET  /api/library         the transcriptions on this machine, one item per recording with its variants
                            (one per note detector: app/transcriptions/<id>.<detector>.json)
  POST /api/transcribe      {"url": "<YouTube link or 11-character id>", "detector"?: "basic_pitch" | "listening_model"}
                            -> job "<id>.<detector>" (default detector from config/transcribe.json; cached)
  GET  /api/jobs/<id>.<detector>  job state: queued / fetching / detecting / fingering / beats / chords / arranging / done / failed

The app lists only model output. Stored chord charts, practice progressions and lesson tabs stay in the
repo as data (training / test material) but are neither listed nor served.

Binds 127.0.0.1 only. Stdlib only (runs on macOS /usr/bin/python3, 3.9); the pipeline itself runs as a
subprocess in the main venv (--python, or $TUTORTAB_PYTHON). The YouTube box's text is checked by
tutortab.ytsource and only the 11-character id it yields is passed on, as one item of an argument list.

index.html is served with <meta name="tutortab-audio" content="audio/ <ids>">, the transcribed recordings
this machine has, so the player probes only those.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import jobs as jobslib  # noqa: E402  (stdlib only)
from tutortab import ytsource  # noqa: E402  (stdlib only)

APP_DIR = ROOT / "app"
DEFAULT_AUDIO_DIRS = [ROOT / "data" / "audio", ROOT.parent / "gta-features" / "data" / "audio"]
DEFAULT_AUDIO_DIR = DEFAULT_AUDIO_DIRS[-1]
STEM_DIR = ROOT / "outputs" / "cache" / "stems" / "htdemucs_6s"
ALLOWED_STEMS = ("guitar_plus_other", "drums_plus_bass")
TX_DIRNAME = "transcriptions"
SCHEMA = "tutortab.transcription/2"
PYTHON_CANDIDATES = [ROOT / ".venv/bin/python", ROOT.parent / "Guitar-Transcript-App/.venv/bin/python"]

AUDIO_TYPES = {
    ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".aac": "audio/aac", ".mp3": "audio/mpeg",
    ".webm": "audio/webm", ".weba": "audio/webm", ".opus": "audio/ogg", ".ogg": "audio/ogg",
    ".oga": "audio/ogg", ".wav": "audio/wav", ".flac": "audio/flac",
}
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CHUNK = 64 * 1024
MAX_BODY = 4096
# Hand-made or guessed song data that stays in the repo but is not product: never served.
HIDDEN = ("/charts/", "/progressions.json", "/lesson_tabs.json", "/audio_map.json", "/dist/")


def _dirs(audio_dir) -> list:
    if isinstance(audio_dir, (list, tuple)):
        return [Path(d) for d in audio_dir]
    return [Path(audio_dir)]


def find_audio(audio_dir, video_id: str) -> Path | None:
    """<dir>/<video_id>.<known ext> in the first audio dir that has it, or None. Rejects anything not a plain id."""
    if not VIDEO_ID.match(video_id):
        return None
    for d in _dirs(audio_dir):
        if not d.is_dir():
            continue
        base = d.resolve()
        for ext in AUDIO_TYPES:  # fixed preference order
            p = (base / (video_id + ext)).resolve()
            if p.parent == base and p.is_file():
                return p
    return None


_SHA256_CACHE: dict = {}


def sha256_file(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            h.update(buf)
    digest = h.hexdigest()
    _SHA256_CACHE[key] = digest
    return digest


def find_stem(audio_dir, video_id: str, stem: str, stem_dir: Path = STEM_DIR) -> Path | None:
    """Locate a cached Demucs stem WAV for video_id, strictly validated against ALLOWED_STEMS."""
    if stem not in ALLOWED_STEMS or not VIDEO_ID.match(video_id):
        return None
    if not stem_dir.is_dir():
        return None
    audio_path = find_audio(audio_dir, video_id)
    if audio_path is None:
        return None
    base = stem_dir.resolve()
    digest16 = sha256_file(audio_path)[:16]
    p = (base / digest16 / f"{stem}.wav").resolve()
    if p.parent.parent == base and p.is_file():
        return p
    return None


def available_stems(audio_dir, video_id: str, stem_dir: Path = STEM_DIR) -> list:
    if not VIDEO_ID.match(video_id) or not stem_dir.is_dir():
        return []
    audio_path = find_audio(audio_dir, video_id)
    if audio_path is None:
        return []
    base = stem_dir.resolve()
    digest16 = sha256_file(audio_path)[:16]
    folder = (base / digest16).resolve()
    if folder.parent != base or not folder.is_dir():
        return []
    return [s for s in ALLOWED_STEMS if (folder / f"{s}.wav").is_file()]


def parse_range(header: str | None, size: int):
    """Single byte range -> (start, end) inclusive; None = whole file; "bad" = unsatisfiable (416)."""
    if not header:
        return None
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header)
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return None  # malformed or multi-range: RFC 7233 lets us ignore it and send 200
    if m.group(1) == "":  # suffix: last N bytes
        n = int(m.group(2))
        if n == 0 or size == 0:
            return "bad"
        return max(0, size - n), size - 1
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else size - 1
    if start >= size or end < start:
        return "bad"
    return start, min(end, size - 1)


def sample_ids(app_dir: Path) -> list:
    try:
        return [s["id"] for s in json.loads((app_dir / "samples.json").read_text()).get("samples", [])]
    except (OSError, ValueError, KeyError, TypeError):
        return []


DETECTORS = ("basic_pitch", "listening_model", "kong")
CONFIG = ROOT / "config" / "transcribe.json"


def default_detector(config: Path = CONFIG) -> str:
    try:
        d = json.loads(config.read_text()).get("detector")
    except (OSError, ValueError):
        d = None
    return d if d in DETECTORS else DETECTORS[0]


def job_key(video_id: str, detector: str) -> str:
    return f"{video_id}.{detector}"


def split_key(key: str):
    """'<11-char id>.<detector>' -> (id, detector) or None."""
    vid, _, det = (key or "").rpartition(".")
    return (vid, det) if ytsource.is_video_id(vid) and det in DETECTORS else None


def tx_file(app_dir: Path, video_id: str, detector: str) -> Path:
    return app_dir / TX_DIRNAME / f"{video_id}.{detector}.json"


def library(app_dir: Path, audio_dir, default: str | None = None, stem_dir: Path = STEM_DIR) -> list:
    """Model transcriptions in app/transcriptions/ (<id>.<detector>.json, schema checked), one item per recording
    with its variants (one per note detector); samples first, then newest first."""
    d = app_dir / TX_DIRNAME
    samples = sample_ids(app_dir)
    default = default or default_detector()
    items = {}
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        vid, _, det = f.stem.rpartition(".")
        if not VIDEO_ID.match(vid) or det not in DETECTORS:
            continue
        try:
            tx = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(tx, dict) or tx.get("schema") != SCHEMA or tx.get("kind") != "model_output" or tx.get("video_id") != vid:
            continue
        pipe = tx.get("pipeline") or {}
        stage = (pipe.get("stages", {}).get("detector") or {})
        if stage.get("name") != det:
            continue                                   # file name and content must agree
        if vid not in items:
            items[vid] = {
                "id": vid,
                "title": tx.get("title") or vid,
                "sample": vid in samples,
                "duration": tx.get("duration"),
                "audio": find_audio(audio_dir, vid) is not None,
                "has_video": any((Path(ad) / f"{vid}.mp4").is_file() for ad in (audio_dir if isinstance(audio_dir, (list, tuple)) else [audio_dir])),
                "stems": available_stems(audio_dir, vid, stem_dir),
                "variants": [],
                "created": "",
            }
        it = items[vid]
        if it["title"] == vid and tx.get("title"):
            it["title"] = tx["title"]
        it["variants"].append({"detector": det, "pipeline": pipe.get("version"), "created": tx.get("created"),
                               "notes": len(tx.get("notes") or []), "url": f"{TX_DIRNAME}/{f.name}",
                               "checkpoint": stage.get("weights_sha256") or stage.get("version")})
        it["created"] = max(it["created"], str(tx.get("created") or ""))
    out = []
    for it in items.values():
        it["variants"].sort(key=lambda v: DETECTORS.index(v["detector"]))
        dets = [v["detector"] for v in it["variants"]]
        it["default"] = default if default in dets else dets[0]
        v = next(v for v in it["variants"] if v["detector"] == it["default"])
        it.update({"pipeline": v["pipeline"], "detector": v["detector"], "url": v["url"], "notes": v["notes"]})
        out.append(it)
    first = sorted((e for e in out if e["sample"]), key=lambda e: samples.index(e["id"]))
    rest = sorted((e for e in out if not e["sample"]), key=lambda e: e["created"], reverse=True)
    return first + rest


def available_ids(app_dir: Path, audio_dir) -> list:
    return sorted(e["id"] for e in library(app_dir, audio_dir) if e["audio"])


def pick_python(explicit=None) -> str:
    for c in [explicit, os.environ.get("TUTORTAB_PYTHON")] + [str(p) for p in PYTHON_CANDIDATES]:
        if c and Path(c).exists():
            return str(c)
    return sys.executable


def subprocess_runner(python: str, app_dir: Path):
    """runner(video_id, on_line) for tutortab.jobs: scripts/transcribe.py <id> --progress, argument list only."""
    def run(key: str, on_line):
        parts = split_key(key)
        if parts is None:
            return 2, "not a video id / detector"
        video_id, detector = parts
        out = tx_file(app_dir, video_id, detector)
        cmd = [python, str(ROOT / "scripts/transcribe.py"), video_id, "--detector", detector, "--progress", "--out", str(out)]
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
        tail = collections.deque(maxlen=12)
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, stdin=subprocess.DEVNULL)
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.strip():
                tail.append(line)
            on_line(line)
        return p.wait(), "\n".join(tail)
    return run


class Handler(SimpleHTTPRequestHandler):
    audio_dir = DEFAULT_AUDIO_DIRS
    app_dir: Path = APP_DIR
    stem_dir: Path = STEM_DIR
    jobs = None

    def log_message(self, fmt, *args):  # quieter: one short line per request
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _path(self) -> str:
        return unquote(urlsplit(self.path).path)

    def do_HEAD(self):
        self._route(head=True)

    def do_GET(self):
        self._route(head=False)

    def do_POST(self):
        path = self._path()
        if path != "/api/transcribe":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.jobs is None:
            return self._json({"error": "transcribing is off on this server"}, HTTPStatus.SERVICE_UNAVAILABLE)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            return self._json({"error": "request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        raw = self.rfile.read(n).decode("utf-8", "replace")
        text = det = None
        try:
            body = json.loads(raw) if raw.strip().startswith("{") else None
            if isinstance(body, dict):
                text, det = body.get("url"), body.get("detector")
        except ValueError:
            text = None
        if text is None:
            q = parse_qs(raw)
            text, det = (q.get("url") or [None])[0], (q.get("detector") or [None])[0]
        vid = ytsource.parse_youtube(text)
        if vid is None:
            return self._json({"error": "That is not a YouTube video link or 11-character video id."}, HTTPStatus.BAD_REQUEST)
        if det in (None, ""):
            det = default_detector()
        if det not in DETECTORS:
            return self._json({"error": "Unknown note detector."}, HTTPStatus.BAD_REQUEST)
        job = self.jobs.submit(job_key(vid, det))
        return self._json(job.to_dict(), HTTPStatus.ACCEPTED if job.state != "done" else HTTPStatus.OK)

    def _json(self, obj, status=HTTPStatus.OK, head=False):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _route(self, head: bool):
        path = self._path()
        if path == "/audio" or path.startswith("/audio/"):
            return self._audio(path[len("/audio/"):], head)
        if path == "/video" or path.startswith("/video/"):
            return self._video(path[len("/video/"):], head)
        if path == "/stem" or path.startswith("/stem/"):
            return self._stem(path[len("/stem/"):], head)
        if path in ("/", "/index.html"):
            return self._index(head)
        if path == "/api/library":
            return self._json({"items": library(self.app_dir, self.audio_dir, stem_dir=self.stem_dir), "transcribe": self.jobs is not None,
                               "detectors": list(DETECTORS), "default_detector": default_detector()}, head=head)
        if path.startswith("/api/jobs/"):
            key = path[len("/api/jobs/"):]
            job = self.jobs.get(key) if (self.jobs is not None and split_key(key)) else None
            if job is None:
                return self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND, head=head)
            return self._json(job.to_dict(), head=head)
        if path.startswith("/api/"):
            return self.send_error(HTTPStatus.NOT_FOUND)
        if any(path.startswith(h) or path == h.rstrip("/") for h in HIDDEN):
            return self.send_error(HTTPStatus.NOT_FOUND, "not served: the app shows model output only")
        return super().do_HEAD() if head else super().do_GET()

    def _index(self, head: bool):
        try:
            page = (self.app_dir / "index.html").read_text(encoding="utf-8")
        except OSError:
            return self.send_error(HTTPStatus.NOT_FOUND, "app/index.html missing: run app/build.sh")
        ids = available_ids(self.app_dir, self.audio_dir)
        tag = '<meta name="tutortab-audio" content="%s">' % html.escape(" ".join(["audio/"] + ids), quote=True)
        page = page.replace("<head>", "<head>" + tag, 1) if "<head>" in page else tag + page
        body = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _serve_file(self, f: Path, head: bool, content_type: str | None = None):
        size = f.stat().st_size
        rng = parse_range(self.headers.get("Range"), size)
        if rng == "bad":
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = rng if rng else (0, size - 1)
        length = max(0, end - start + 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if rng else HTTPStatus.OK)
        self.send_header("Content-Type", content_type or AUDIO_TYPES[f.suffix.lower()])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head or length == 0:
            return
        try:
            with open(f, "rb") as fh:
                fh.seek(start)
                left = length
                while left > 0:
                    buf = fh.read(min(CHUNK, left))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the player seeks by dropping the connection; that is normal

    def _audio(self, video_id: str, head: bool):
        f = find_audio(self.audio_dir, video_id)
        if f is None:
            return self.send_error(HTTPStatus.NOT_FOUND, "no such recording")
        return self._serve_file(f, head)

    def _video(self, video_id: str, head: bool):
        if not VIDEO_ID.match(video_id):
            return self.send_error(HTTPStatus.NOT_FOUND, "no such video")
        dirs = self.audio_dir if isinstance(self.audio_dir, (list, tuple)) else [self.audio_dir]
        for d in dirs:
            f = Path(d) / f"{video_id}.mp4"
            if f.is_file():
                return self._serve_file(f, head, content_type="video/mp4")
        return self.send_error(HTTPStatus.NOT_FOUND, "no such video")

    def _stem(self, rest: str, head: bool):
        parts = rest.split("/")
        if len(parts) != 2:
            return self.send_error(HTTPStatus.NOT_FOUND, "no such stem")
        video_id, stem = parts
        f = find_stem(self.audio_dir, video_id, stem, self.stem_dir)
        if f is None:
            return self.send_error(HTTPStatus.NOT_FOUND, "no such stem")
        return self._serve_file(f, head)


def make_server(port: int, audio_dir, app_dir: Path = APP_DIR, host: str = "127.0.0.1", jobs=None, stem_dir: Path = STEM_DIR) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"audio_dir": _dirs(audio_dir), "app_dir": Path(app_dir), "stem_dir": Path(stem_dir), "jobs": jobs})
    return ThreadingHTTPServer((host, port), partial(handler, directory=str(app_dir)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Serve app/ (model transcriptions only) on 127.0.0.1.")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--audio-dir", action="append", help="where recordings are (repeatable; default: data/audio and ../gta-features/data/audio)")
    ap.add_argument("--python", help="interpreter for the pipeline (default: $TUTORTAB_PYTHON or the main .venv)")
    ap.add_argument("--no-transcribe", action="store_true", help="serve only; the YouTube box is off")
    a = ap.parse_args(argv)
    audio_dirs = [Path(d).expanduser() for d in a.audio_dir] if a.audio_dir else DEFAULT_AUDIO_DIRS
    (ROOT / "data" / "audio").mkdir(parents=True, exist_ok=True)
    jobs = None
    if not a.no_transcribe:
        py = pick_python(a.python)
        jobs = jobslib.JobManager(subprocess_runner(py, APP_DIR),
                                  lambda key: bool(split_key(key)) and tx_file(APP_DIR, *split_key(key)).is_file())
    srv = make_server(a.port, audio_dirs, jobs=jobs)
    lib = library(APP_DIR, audio_dirs)
    print(f"serving {APP_DIR} at http://127.0.0.1:{a.port}/ ({len(lib)} model transcriptions; "
          f"transcribe {'on, pipeline python ' + pick_python(a.python) if jobs else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if jobs:
            jobs.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
