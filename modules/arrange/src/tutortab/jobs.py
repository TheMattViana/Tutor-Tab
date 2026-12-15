"""Background transcription jobs for the app's YouTube box (used by scripts/serve_app.py).

Standard library only, Python 3.9 compatible. One worker thread runs one job at a time (a transcription
already uses every core); further requests wait in the queue.

State machine (forward only; `failed` from any state that is not finished):

    queued -> fetching -> detecting -> fingering -> beats -> chords -> arranging -> done
       \\-----------\\------------\\------------\\---------\\--------\\-----------> failed (with a reason)

The pipeline (scripts/transcribe.py --progress) reports progress as lines on stdout:
    @stage <fetching|detecting|fingering|beats|chords|arranging> [detail]
    @error <code> <message>        code: bot_check | download | pipeline
    @done <path>
`parse_progress` turns one line into an event; anything else is ignored (it is just log output).

Jobs are keyed "<video id>.<detector>" (one transcription per note detector). Results are cached by that
key: a request for one that already has a transcription is `done` at once.
"""
from __future__ import annotations

import threading
import time
from collections import deque

STATES = ("queued", "fetching", "detecting", "fingering", "beats", "chords", "arranging", "done", "failed")
RUNNING = ("fetching", "detecting", "fingering", "beats", "chords", "arranging")
ORDER = {s: i for i, s in enumerate(STATES[:-1])}       # failed is outside the order
FINISHED = ("done", "failed")


class BadTransition(ValueError):
    pass


def can_move(old: str, new: str) -> bool:
    if old in FINISHED:
        return False
    if new == "failed":
        return True
    if new not in ORDER or old not in ORDER:
        return False
    return ORDER[new] > ORDER[old]


def parse_progress(line: str):
    """('stage', name, detail) | ('error', code, message) | ('done', path, '') | None."""
    s = (line or "").strip()
    if not s.startswith("@"):
        return None
    head, _, rest = s.partition(" ")
    if head == "@stage":
        name, _, detail = rest.partition(" ")
        return ("stage", name, detail.strip()) if name in RUNNING else None
    if head == "@error":
        code, _, msg = rest.partition(" ")
        return ("error", code or "pipeline", msg.strip())
    if head == "@done":
        return ("done", rest.strip(), "")
    return None


MESSAGES = {
    "queued": "Waiting for the transcriber",
    "fetching": "Fetching the audio from YouTube",
    "detecting": "Detecting notes",
    "fingering": "Choosing strings and frets",
    "beats": "Tracking beats and bars",
    "chords": "Deriving chord labels from the notes",
    "done": "Done",
}


class Job:
    def __init__(self, video_id: str):
        self.id = video_id
        self.state = "queued"
        self.detail = ""
        self.error_code = None
        self.error = None
        self.cached = False
        self.created = time.time()
        self.updated = self.created
        self.history = [("queued", self.created)]

    def move(self, new: str, detail: str = ""):
        if not can_move(self.state, new):
            raise BadTransition(f"{self.state} -> {new}")
        self.state, self.detail, self.updated = new, detail, time.time()
        self.history.append((new, self.updated))

    def fail(self, code: str, message: str):
        if self.state in FINISHED:
            return
        self.error_code, self.error = code, message
        self.move("failed", message)

    def to_dict(self) -> dict:
        vid, _, det = self.id.rpartition(".")
        return {"id": self.id, "video_id": vid or self.id, "detector": det if vid else None, "state": self.state, "message": self.error if self.state == "failed" else MESSAGES.get(self.state, ""),
                "detail": self.detail, "error_code": self.error_code, "cached": self.cached,
                "elapsed_s": round(self.updated - self.created, 1),
                "history": [[s, round(t - self.created, 2)] for s, t in self.history]}


class JobManager:
    """submit(video_id) -> Job. `runner(video_id, on_line) -> (returncode, tail_of_output)` runs the pipeline and
    calls on_line for every stdout line; `is_cached(video_id) -> bool` says whether a transcription exists."""

    def __init__(self, runner, is_cached, *, start: bool = True):
        self.runner, self.is_cached = runner, is_cached
        self.jobs: dict[str, Job] = {}
        self.queue: deque = deque()
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.stopped = False
        self.thread = None
        if start:
            self.thread = threading.Thread(target=self._loop, name="transcribe-worker", daemon=True)
            self.thread.start()

    def get(self, video_id: str):
        with self.lock:
            return self.jobs.get(video_id)

    def submit(self, video_id: str, *, force: bool = False) -> Job:
        with self.lock:
            old = self.jobs.get(video_id)
            if old is not None and old.state not in FINISHED:
                return old                                   # already queued or running
            job = Job(video_id)
            if not force and self.is_cached(video_id):
                job.cached = True
                job.move("done", "already transcribed")
                self.jobs[video_id] = job
                return job
            self.jobs[video_id] = job
            self.queue.append(job)
            self.wake.notify()
            return job

    def stop(self):
        with self.lock:
            self.stopped = True
            self.wake.notify_all()

    def run_one(self, job: Job):
        """Run one job to completion (the worker thread calls this; tests call it directly)."""
        def on_line(line):
            ev = parse_progress(line)
            if ev is None:
                return
            with self.lock:
                if ev[0] == "stage" and can_move(job.state, ev[1]):
                    job.move(ev[1], ev[2])
                elif ev[0] == "error":
                    job.fail(ev[1], ev[2])
        try:
            rc, tail = self.runner(job.id, on_line)
        except Exception as e:  # noqa: BLE001 - a crashed runner must still end the job
            rc, tail = -1, f"{type(e).__name__}: {e}"
        with self.lock:
            if job.state == "failed":
                return
            if rc == 0 and self.is_cached(job.id):
                job.move("done")
            else:
                job.fail("pipeline", (tail or f"transcriber exited with code {rc}").strip()[-500:])

    def _loop(self):
        while True:
            with self.lock:
                while not self.queue and not self.stopped:
                    self.wake.wait()
                if self.stopped:
                    return
                job = self.queue.popleft()
            self.run_one(job)
