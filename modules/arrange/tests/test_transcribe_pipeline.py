"""The transcribe pipeline (tutortab.transcribe), YouTube input checks (tutortab.ytsource), background jobs
(tutortab.jobs) and the app server's transcribe endpoints. No network, no audio models: the heavy stages are
replaced by registry entries that need nothing."""
import importlib.util
import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tutortab import jobs, transcribe as tx, ytsource
from tutortab.tab_eval import OPEN_MIDI

ROOT = Path(__file__).resolve().parents[1]

GOOD = {
    "Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://www.youtube.com/watch?v=Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://www.youtube.com/watch?v=Q_L-0Ryhmic&t=42s&list=PL123": "Q_L-0Ryhmic",
    "youtube.com/watch?v=Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://youtu.be/Q_L-0Ryhmic?si=abc": "Q_L-0Ryhmic",
    "https://m.youtube.com/watch?v=Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://music.youtube.com/watch?v=Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://www.youtube.com/shorts/Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "https://www.youtube.com/embed/Q_L-0Ryhmic": "Q_L-0Ryhmic",
    "  https://www.youtube.com/watch?v=Q_L-0Ryhmic  ": "Q_L-0Ryhmic",
}
BAD = ["", "Q_L-0Ryhmi", "Q_L-0Ryhmicc", "Q_L-0Ryhm;c", "https://evil.com/watch?v=Q_L-0Ryhmic",
       "https://www.youtube.com.evil.com/watch?v=Q_L-0Ryhmic", "ftp://www.youtube.com/watch?v=Q_L-0Ryhmic",
       "https://www.youtube.com/playlist?list=PL123", "https://www.youtube.com/watch?v=Q_L-0Ryhmic&v=fxAiUq8yn34",
       "https://user:pw@www.youtube.com/watch?v=Q_L-0Ryhmic", "https://www.youtube.com:8080/watch?v=Q_L-0Ryhmic",
       "Q_L-0Ryhmic; rm -rf /", "$(whoami)xxxxx", "https://youtu.be/Q_L-0Ryhmic/extra", "-o/tmp/x.m4a", None, 42,
       "https://www.youtube.com/watch?v=" + "x" * 400]


@pytest.mark.parametrize("text,vid", GOOD.items())
def test_accepts_youtube_links(text, vid):
    assert ytsource.parse_youtube(text) == vid


@pytest.mark.parametrize("text", BAD)
def test_rejects_everything_else(text):
    assert ytsource.parse_youtube(text) is None


def test_watch_url_only_from_ids():
    assert ytsource.watch_url("Q_L-0Ryhmic") == "https://www.youtube.com/watch?v=Q_L-0Ryhmic"
    with pytest.raises(ValueError):
        ytsource.watch_url("--exec=x")


# --------------------------------------------------------------------------- audio fetch
class FakeRun:
    def __init__(self, rc=0, stderr="", make=None):
        self.calls, self.rc, self.stderr, self.make = [], rc, stderr, make

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.make:
            self.make.write_bytes(b"audio")
        return type("R", (), {"returncode": self.rc, "stderr": self.stderr, "stdout": ""})()


def cfg_for(tmp_path, **kw):
    c = tx.load_config()
    c.update(audio_dirs=[str(tmp_path / "a")], download_dir=str(tmp_path / "dl"), out_dir=str(tmp_path / "out"),
             detector_input="mix")          # fake audio: no separation front end in these pipeline tests
    c.update(kw)
    return c


def test_fetch_uses_audio_on_disk(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "Q_L-0Ryhmic.m4a").write_bytes(b"x")
    run = FakeRun()
    p, info = tx.fetch_audio("Q_L-0Ryhmic", cfg_for(tmp_path), run=run)
    assert p.name == "Q_L-0Ryhmic.m4a" and info["name"] == "local_file" and run.calls == []


def test_fetch_runs_the_one_command_as_a_list(tmp_path):
    c = cfg_for(tmp_path)
    run = FakeRun(make=None)
    (tmp_path / "dl").mkdir()
    run.make = tmp_path / "dl" / "Q_L-0Ryhmic.m4a"
    p, info = tx.fetch_audio("Q_L-0Ryhmic", c, run=run)
    assert p == run.make and info["name"] == "yt_dlp"
    (cmd, kw), = run.calls
    assert isinstance(cmd, list) and "shell" not in kw
    assert cmd == [c["yt_dlp"], "--remote-components", "ejs:github", "-f",
                   "bestaudio[ext=m4a]/bestaudio", "-o", f"{tmp_path / 'dl'}/%(id)s.%(ext)s", "--no-progress",
                   "--print-to-file", "after_move:title", f"{tmp_path / 'dl'}/%(id)s.title.txt", "--",
                   "https://www.youtube.com/watch?v=Q_L-0Ryhmic"]


def test_bot_check_is_reported_and_nothing_else_tried(tmp_path):
    run = FakeRun(rc=1, stderr="ERROR: [youtube] Q_L-0Ryhmic: Sign in to confirm you're not a bot. Use --cookies-from-browser")
    with pytest.raises(tx.BotCheck) as e:
        tx.fetch_audio("Q_L-0Ryhmic", cfg_for(tmp_path), run=run)
    assert len(run.calls) == 1 and "bot check" in str(e.value)
    assert not any("cookies" in a for a in run.calls[0][0])


def test_download_failure_is_reported(tmp_path):
    run = FakeRun(rc=1, stderr="ERROR: Video unavailable")
    with pytest.raises(tx.DownloadError, match="Video unavailable"):
        tx.fetch_audio("Q_L-0Ryhmic", cfg_for(tmp_path), run=run)


def test_fetch_refuses_non_ids(tmp_path):
    with pytest.raises(tx.BadSource):
        tx.fetch_audio("--exec rm", cfg_for(tmp_path), run=FakeRun())


# --------------------------------------------------------------------------- registry + output
class FakeDetector:
    name = "fake_detector"

    def __init__(self, cfg):
        pass

    def info(self):
        return {"name": self.name, "version": "0"}

    def detect(self, audio, key):
        # A minor arpeggio, twice, plus one note no string can play
        ns = []
        for k, p in enumerate([45, 52, 57, 60, 64, 57, 52, 45] * 2):
            ns.append({"t": 0.5 + 0.5 * k, "pitch": p, "dur": 0.45, "confidence": 0.7})
        ns.append({"t": 9.0, "pitch": 100, "dur": 0.2, "confidence": 0.3})
        return ns


@pytest.fixture
def fake_registry(monkeypatch):
    monkeypatch.setitem(tx.DETECTORS, "fake_detector", FakeDetector)
    monkeypatch.setattr(tx, "audio_duration", lambda p: 10.0)


def test_detector_registry_names():
    assert {"basic_pitch", "listening_model"} <= set(tx.DETECTORS)
    with pytest.raises(KeyError):
        tx.get_detector("nope", {})


def test_config_picks_the_detector_in_one_line():
    cfg = json.loads((ROOT / "config/transcribe.json").read_text())
    assert cfg["detector"] in tx.DETECTORS
    assert tx.load_config(detector="listening_model")["detector"] == "listening_model"


def test_listening_runs_are_named_and_r6_is_the_default():
    cfg = tx.load_config()
    runs = cfg["listening_model_runs"]
    assert cfg["listening_model_run"] == runs["r6"] and runs["r6"].endswith("export/r6")
    assert tx.load_config(listening_run="r2-s0")["listening_model_run"] == runs["r2-s0"]
    assert tx.load_config(listening_run=None)["listening_model_run"] == runs["r6"]
    with pytest.raises(KeyError):
        tx.load_config(listening_run="r99")


def run_fake(tmp_path, **kw):
    audio = tmp_path / "localtake01.wav"
    audio.write_bytes(b"RIFF....")
    stages = []
    kw.setdefault("chords", "triad_rule")
    res = tx.transcribe(str(audio), cfg_for(tmp_path, detector="fake_detector", fingering="lowest_fret", beats="uniform", **kw),
                        progress=lambda s, d="": stages.append(s))
    return res, stages


def test_pipeline_output_schema(tmp_path, fake_registry):
    res, stages = run_fake(tmp_path)
    assert tx.validate(res) == []
    assert stages == ["detecting", "fingering", "beats", "chords"]
    assert res["schema"] == tx.SCHEMA and res["kind"] == "model_output" and res["video_id"] == "localtake01"
    st = res["pipeline"]["stages"]
    assert [st[k]["name"] for k in ("audio", "detector", "fingering", "beats", "chords")] == \
        ["local_file", "fake_detector", "lowest_fret", "uniform", "triad_rule"]
    assert res["pipeline"]["version"].startswith("tt-") and set(res["pipeline"]["timing_s"]) >= {"detector", "fingering", "beats", "total"}
    placed = [n for n in res["notes"] if n["string"] is not None]
    assert len(placed) == 16 and all(OPEN_MIDI[n["string"]] + n["fret"] == n["pitch"] for n in placed)
    assert [n for n in res["notes"] if n["string"] is None][0]["pitch"] == 100      # kept, unplaced
    assert all(set(n) == {"t", "dur", "pitch", "string", "fret", "confidence"} for n in res["notes"])
    assert res["raw_notes"] == res["notes"] and st["bars"]["name"] == "beat_this_downbeats" and st["arrangement"]["name"] == "none"
    assert res["bars"] and all(b["t_end"] > b["t"] for b in res["bars"])
    assert all(c["derived"] for c in res["chords"]) and any(c["name"] == "Am" for c in res["chords"])
    json.dumps(res)                                    # serialisable


def test_pipeline_version_changes_with_a_stage(tmp_path, fake_registry):
    a, _ = run_fake(tmp_path)
    b, _ = run_fake(tmp_path, chords="none")
    assert a["pipeline"]["version"] != b["pipeline"]["version"] and b["chords"] == []


def test_output_is_a_harness_tab(tmp_path, fake_registry):
    from tutortab import tab_eval
    res, _ = run_fake(tmp_path)
    r = tab_eval.evaluate(res, res, offset=0.0)
    assert r["end_to_end"]["recall"]["p"] == 1.0


def test_validate_rejects_hand_made_content(tmp_path, fake_registry):
    res, _ = run_fake(tmp_path)
    assert tx.validate(dict(res, segments=[["G", 1, 5]]))
    assert tx.validate(dict(res, kind="lesson_chart"))
    bad = json.loads(json.dumps(res))
    bad["notes"][0]["fret"] += 1
    assert any("does not sound" in e for e in tx.validate(bad))
    bad = json.loads(json.dumps(res))
    bad["chords"][0]["derived"] = False
    assert tx.validate(bad)


def test_chord_rule_is_fixed_and_simple():
    notes = [{"t": 0, "pitch": p, "dur": 1.0, "confidence": 1.0} for p in (43, 47, 50, 55)]     # G B D G
    assert tx.chord_for_span(notes, 0, 1) == "G"
    notes = [{"t": 0, "pitch": p, "dur": 1.0, "confidence": 1.0} for p in (40, 47, 52, 55)]     # E B E G
    assert tx.chord_for_span(notes, 0, 1) == "Em"
    assert tx.chord_for_span([], 0, 1) == "N.C."


def test_bars_follow_downbeats():
    beats = [0.5 * i for i in range(1, 13)]
    bars = tx.bars_from(beats, [0.5, 2.5, 4.5], 6.5)
    assert [b["t"] for b in bars] == [0.5, 2.5, 4.5] and [b["beats"] for b in bars] == [4, 4, 4]
    assert [b["t"] for b in tx.bars_from(beats, [], 6.5)] == [0.5, 2.5, 4.5]


def test_cli_rejects_bad_input_before_anything_runs(capsys):
    spec = importlib.util.spec_from_file_location("transcribe_cli", ROOT / "scripts/transcribe.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.main(["https://evil.com/watch?v=Q_L-0Ryhmic", "--progress"]) == 2
    assert "@error bad_source" in capsys.readouterr().out


# --------------------------------------------------------------------------- jobs
def test_state_machine_forward_only():
    assert jobs.can_move("queued", "fetching") and jobs.can_move("fetching", "fingering")
    assert not jobs.can_move("fingering", "detecting") and not jobs.can_move("done", "failed")
    assert jobs.can_move("beats", "failed") and not jobs.can_move("failed", "done")
    j = jobs.Job("Q_L-0Ryhmic")
    j.move("fetching")
    with pytest.raises(jobs.BadTransition):
        j.move("queued")


def test_parse_progress():
    assert jobs.parse_progress("@stage detecting basic_pitch") == ("stage", "detecting", "basic_pitch")
    assert jobs.parse_progress("@error bot_check YouTube blocked it") == ("error", "bot_check", "YouTube blocked it")
    assert jobs.parse_progress("@stage done") is None and jobs.parse_progress("log line") is None


def make_manager(lines, rc=0, cached=None):
    cached = cached if cached is not None else set()

    def runner(vid, on_line):
        for ln in lines:
            on_line(ln)
        if rc == 0:
            cached.add(vid)
        return rc, "tail"
    return jobs.JobManager(runner, lambda v: v in cached, start=False), cached


def test_job_runs_through_stages():
    m, _ = make_manager(["@stage fetching", "noise", "@stage detecting basic_pitch", "@stage fingering", "@stage beats",
                         "@stage chords", "@done /x.json"])
    job = m.submit("Q_L-0Ryhmic")
    assert job.state == "queued"
    m.run_one(m.queue.popleft())
    assert job.state == "done"
    assert [s for s, _ in job.history] == ["queued", "fetching", "detecting", "fingering", "beats", "chords", "done"]


def test_job_reports_bot_check():
    m, _ = make_manager(["@stage fetching", "@error bot_check YouTube blocked the download"], rc=3)
    job = m.submit("Q_L-0Ryhmic")
    m.run_one(m.queue.popleft())
    d = job.to_dict()
    assert d["state"] == "failed" and d["error_code"] == "bot_check" and "blocked" in d["message"]


def test_job_crash_fails_cleanly():
    m = jobs.JobManager(lambda v, f: (_ for _ in ()).throw(RuntimeError("boom")), lambda v: False, start=False)
    job = m.submit("Q_L-0Ryhmic")
    m.run_one(m.queue.popleft())
    assert job.state == "failed" and "boom" in job.error


def test_cached_by_video_id_and_no_duplicates():
    m, cached = make_manager([], cached={"Q_L-0Ryhmic"})
    j = m.submit("Q_L-0Ryhmic")
    assert j.state == "done" and j.cached and not m.queue
    a, b = m.submit("fxAiUq8yn34"), m.submit("fxAiUq8yn34")
    assert a is b and len(m.queue) == 1


# --------------------------------------------------------------------------- server endpoints
def load_server():
    spec = importlib.util.spec_from_file_location("serve_app_jobs", ROOT / "scripts/serve_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def post(url, body: bytes, ctype="application/json"):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_server_transcribe_endpoint(tmp_path):
    sa = load_server()
    app = tmp_path / "app"
    (app / "transcriptions").mkdir(parents=True)
    (app / "index.html").write_text("<html><head></head></html>")
    seen = []

    def runner(key, on_line):
        seen.append(key)
        vid, det = sa.split_key(key)
        for s in ("fetching", "detecting", "fingering", "beats", "chords"):
            on_line(f"@stage {s}")
        sa.tx_file(app, vid, det).write_text(json.dumps({
            "schema": "tutortab.transcription/2", "kind": "model_output", "video_id": vid, "title": vid, "duration": 1,
            "pipeline": {"version": "tt-x", "stages": {"detector": {"name": det}}}, "notes": [], "beats": [], "bars": [],
            "chords": []}))
        return 0, ""

    m = jobs.JobManager(runner, lambda k: sa.split_key(k) is not None and sa.tx_file(app, *sa.split_key(k)).exists())
    d = sa.default_detector()
    other = [x for x in sa.DETECTORS if x != d][0]
    srv = sa.make_server(0, tmp_path / "audio", app, jobs=m)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body = post(base + "/api/transcribe", b'{"url": "https://www.youtube.com/watch?v=Q_L-0Ryhmic; rm -rf /"}')
        assert st == 400 and seen == []
        st, body = post(base + "/api/transcribe", b"x" * 5000)
        assert st == 413
        st, body = post(base + "/api/transcribe", b'{"url": "https://youtu.be/Q_L-0Ryhmic"}')
        assert st in (200, 202) and body["id"] == f"Q_L-0Ryhmic.{d}"                 # the configured default

        def wait(key):
            for _ in range(100):
                with urllib.request.urlopen(base + "/api/jobs/" + key) as r:
                    job = json.loads(r.read())
                if job["state"] in ("done", "failed"):
                    return job
                time.sleep(0.05)
            return job
        job = wait(f"Q_L-0Ryhmic.{d}")
        assert job["state"] == "done" and job["video_id"] == "Q_L-0Ryhmic" and job["detector"] == d
        assert seen == [f"Q_L-0Ryhmic.{d}"]
        with urllib.request.urlopen(base + "/api/library") as r:
            items = json.loads(r.read())["items"]
        assert [e["id"] for e in items] == ["Q_L-0Ryhmic"] and [v["detector"] for v in items[0]["variants"]] == [d]
        st, body = post(base + "/api/transcribe", b"url=Q_L-0Ryhmic", "application/x-www-form-urlencoded")
        assert st == 200 and body["cached"] is True and len(seen) == 1                  # cached by id + detector
        st, body = post(base + "/api/transcribe", b'{"url": "Q_L-0Ryhmic", "detector": "crepe"}')
        assert st == 400 and len(seen) == 1
        st, body = post(base + "/api/transcribe", json.dumps({"url": "Q_L-0Ryhmic", "detector": other}).encode())
        assert st in (200, 202) and body["id"] == f"Q_L-0Ryhmic.{other}"               # re-run with the other detector
        assert wait(f"Q_L-0Ryhmic.{other}")["state"] == "done"
        with urllib.request.urlopen(base + "/api/library") as r:
            items = json.loads(r.read())["items"]
        assert sorted(v["detector"] for v in items[0]["variants"]) == sorted([d, other])
        try:
            urllib.request.urlopen(base + "/api/jobs/..%2Fetc")
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        assert code == 404
    finally:
        m.stop()
        srv.shutdown()
        srv.server_close()


def test_server_runner_uses_an_argument_list(tmp_path, monkeypatch):
    sa = load_server()
    calls = []

    class P:
        def __init__(self, cmd, **kw):
            calls.append((cmd, kw))
            self.stdout = iter(["@stage fetching\n"])

        def wait(self):
            return 0
    monkeypatch.setattr(sa.subprocess, "Popen", P)
    run = sa.subprocess_runner("/usr/bin/python3", tmp_path)
    assert run("not an id!", lambda l: None)[0] == 2 and calls == []
    assert run("Q_L-0Ryhmic", lambda l: None)[0] == 2 and calls == []          # a job key names its detector
    assert run("Q_L-0Ryhmic.crepe", lambda l: None)[0] == 2 and calls == []
    rc, _ = run("Q_L-0Ryhmic.listening_model", lambda l: None)
    (cmd, kw), = calls
    assert rc == 0 and isinstance(cmd, list) and kw.get("shell") is not True
    assert cmd[2] == "Q_L-0Ryhmic" and "--progress" in cmd
    assert cmd[cmd.index("--detector") + 1] == "listening_model"
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "transcriptions" / "Q_L-0Ryhmic.listening_model.json")


# --------------------------------------------------------------------------- listening model detector
def fake_listen(tmp_path, notes, onset=0.9, frame=0.2):
    run_dir, code = tmp_path / "run", tmp_path / "code"
    run_dir.mkdir()
    code.mkdir()
    (run_dir / "best.pt").write_bytes(b"weights v1")
    (run_dir / "thresholds.json").write_text(json.dumps({"onset_thr": onset, "frame_thr": frame,
                                                         "dev_ids": {"screen": ["AITckgMMddI"]}}))
    (code / "__init__.py").write_text("")
    (code / "listen_model.py").write_text(
        "import json, pathlib\n"
        "CALLS = []\n"
        "def detect_file(audio, run_dir, device):\n"
        "    CALLS.append((str(audio), str(run_dir), device))\n"
        f"    return {notes!r}\n")
    return run_dir, code


def test_listening_model_detects_records_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    notes = [{"t": 1.5, "pitch": 64, "dur": 0.25, "velocity": 127}, {"t": 0.5, "pitch": 52, "dur": 0.5, "velocity": 64}]
    run_dir, code = fake_listen(tmp_path, notes)
    det = tx.get_detector("listening_model", dict(tx.load_config(), listening_model_run=str(run_dir),
                                                  listening_model_code=str(code)))
    info = det.info()
    assert info["name"] == "listening_model" and info["run"] == "run" and info["checkpoint"] == "best.pt"
    assert info["weights_sha256"] == tx.sha256_file(run_dir / "best.pt")[:16] and len(info["weights_sha256"]) == 16
    assert (info["onset_thr"], info["frame_thr"]) == (0.9, 0.2) and info["midi_range"] == [33, 88]   # fallback: no listen_data
    assert info["threshold_dev_ids"] == ["AITckgMMddI"]
    got = det.detect(tmp_path / "x.m4a", "Q_L-0Ryhmic-abc")
    assert [(n["t"], n["pitch"]) for n in got] == [(0.5, 52), (1.5, 64)]                  # sorted, typed
    assert got[1]["confidence"] == 1.0 and got[0]["confidence"] == round(64 / 127, 3)
    mod = det._module()
    assert mod.CALLS == [(str(tmp_path / "x.m4a"), str(run_dir), "cpu")]
    cached = tmp_path / "cache" / "notes" / f"listening_model-{info['weights_sha256']}" / "Q_L-0Ryhmic-abc.json"
    assert cached.exists()
    det.detect(tmp_path / "x.m4a", "Q_L-0Ryhmic-abc")
    assert len(mod.CALLS) == 1                                                             # second run from cache
    (run_dir / "best.pt").write_bytes(b"weights v2")                                       # a new checkpoint
    det2 = tx.get_detector("listening_model", dict(tx.load_config(), listening_model_run=str(run_dir),
                                                   listening_model_code=str(code)))
    assert det2.weights_sha() != info["weights_sha256"]
    det2.detect(tmp_path / "x.m4a", "Q_L-0Ryhmic-abc")
    assert len(mod.CALLS) == 2                                                             # not served the old notes


def test_listening_operating_point_decodes_cached_probabilities(tmp_path, monkeypatch):
    """A pipeline operating point (config listening_model_operating_points[<run>]) decodes the network's cached
    probabilities with its own thresholds; the network runs once per audio; lead_conf_thr goes to the arrangement."""
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    run_dir, code = fake_listen(tmp_path, [])
    (code / "listen_data.py").write_text("import numpy as np\nMIDI_LO = 33\nN_PITCH = 56\n"
                                         "def decode(p):\n    return np.zeros(160, np.float32)\n")
    (code / "listen_model.py").write_text(
        "import numpy as np\nINFER = []\n"
        "def load(path, device):\n    return ('net', {})\n"
        "def infer(model, x, device):\n"
        "    INFER.append(1)\n    on = np.zeros((10, 56), np.float32); on[2, 31] = 0.6; on[6, 19] = 0.95\n"
        "    return on, np.full((10, 56), 0.5, np.float32)\n"
        "def decode(on, fr, onset_thr, frame_thr):\n"
        "    t, p = np.where(on >= onset_thr)\n"
        "    return [{'t': float(a) / 10, 'pitch': 33 + int(b), 'dur': 0.1, 'velocity': int(round(127 * on[a, b]))} for a, b in zip(t, p)]\n"
        "def detect_file(*a):\n    raise AssertionError('operating point must not call detect_file')\n")
    ops = {"run": {"onset_thr": 0.5, "frame_thr": 0.2, "lead_conf_thr": 0.4}}
    base = dict(tx.load_config(), listening_model_run=str(run_dir), listening_model_code=str(code))
    det = tx.get_detector("listening_model", dict(base, listening_model_operating_points=ops))
    got = det.detect(tmp_path / "x.m4a", "k1")
    assert [(n["t"], n["pitch"]) for n in got] == [(0.2, 64), (0.6, 52)]
    assert det.arrange_overrides() == {"lead_conf_thr": 0.4}
    info = det.info()
    assert (info["onset_thr"], info["frame_thr"]) == (0.5, 0.2) and info["export_thresholds"]["onset_thr"] == 0.9
    hi = tx.get_detector("listening_model", dict(base, listening_model_operating_points=ops, listening_thr={"onset_thr": 0.9, "frame_thr": 0.2}))
    assert [(n["t"], n["pitch"]) for n in hi.detect(tmp_path / "x.m4a", "k1")] == [(0.6, 52)]
    assert len(det._module().INFER) == 1                                                 # probabilities cached
    assert hi.arrange_overrides() == {"lead_conf_thr": 0.4}
    other = tx.get_detector("listening_model", dict(base, listening_model_operating_points={"r6": ops["run"]}))
    assert other.op == {} and other.arrange_overrides() == {}                            # keyed by run folder name


def test_listening_model_missing_checkpoint_fails_cleanly(tmp_path):
    with pytest.raises(tx.PipelineError, match="checkpoint missing"):
        tx.get_detector("listening_model", dict(tx.load_config(), listening_model_run=str(tmp_path / "nope"),
                                                listening_model_code=str(tmp_path))).weights_sha()


def test_listening_model_end_to_end_through_the_pipeline(tmp_path, monkeypatch, fake_registry):
    """The real ListeningModel class (fake detect_file) through transcribe(): output records detector name,
    checkpoint hash and thresholds, and the file is named by detector."""
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    run_dir, code = fake_listen(tmp_path, [{"t": 0.5 + 0.5 * i, "pitch": 52 + i, "dur": 0.4, "velocity": 90} for i in range(6)])
    audio = tmp_path / "localtake01.wav"
    audio.write_bytes(b"RIFF....")
    c = cfg_for(tmp_path, detector="listening_model", fingering="lowest_fret", beats="uniform", chords="triad_rule",
                listening_model_run=str(run_dir), listening_model_code=str(code))
    out = tx.transcribe(str(audio), c)
    assert tx.validate(out) == []
    d = out["pipeline"]["stages"]["detector"]
    assert d["name"] == "listening_model" and d["weights_sha256"] == tx.sha256_file(run_dir / "best.pt")[:16]
    assert d["onset_thr"] == 0.9 and d["frame_thr"] == 0.2
    assert len(out["notes"]) == 6
    assert tx.out_path(c, "Q_L-0Ryhmic").name == "Q_L-0Ryhmic.listening_model.json"
    assert tx.out_path(c, "Q_L-0Ryhmic", "basic_pitch").name == "Q_L-0Ryhmic.basic_pitch.json"
    with pytest.raises(KeyError):
        tx.variant_tag("crepe")


REAL_LISTEN = ROOT.parent / "gta-listen/models/listening/gs_aug_screen-s0/best.pt"


@pytest.mark.skipif(not REAL_LISTEN.exists(), reason="gta-listen checkpoint not on this machine")
def test_real_listening_model_info():
    det = tx.get_detector("listening_model", tx.load_config())
    info = det.info()
    assert len(info["weights_sha256"]) == 16 and 0 < info["onset_thr"] < 1 and 0 < info["frame_thr"] < 1


REAL_R6 = ROOT.parent / "gta-listen/models/listening/export/r6/best.pt"


@pytest.mark.skipif(not REAL_R6.exists(), reason="gta-listen export r6 not on this machine")
def test_real_r6_export_is_the_default_detector():
    info = tx.get_detector("listening_model", tx.load_config()).info()
    assert info["run"] == "r6" and info["weights_sha256"] == "14da1fb25a64774c"
    assert info["export_thresholds"] == {"onset_thr": 0.93, "frame_thr": 0.2} and info["midi_range"] == [33, 88]
    op = tx.load_config()["listening_model_operating_points"]["r6"]             # round 6: chosen end to end on dev
    assert (info["onset_thr"], info["frame_thr"]) == (op["onset_thr"], op["frame_thr"]) == (0.9, 0.2)
    assert tx.get_detector("listening_model", tx.load_config()).arrange_overrides() == {"lead_conf_thr": 0.0}


# --------------------------------------------------------------------------- chord model + arrangement stages
class FakeChordModel:
    """Frame posteriors saying A minor for 10 s (100 frames at 10 fps)."""
    name = "fake_chords"

    def __init__(self, cfg):
        pass

    def info(self):
        return {"name": self.name, "weights_sha256": "0" * 16}

    def decode_params(self):
        return {"params": {"p_change_bar": 0.5, "p_change_beat": 0.05, "bass_thr": 0.6, "obs_scale": 1.0}}

    def meter_params(self):
        return None

    def posteriors(self, audio, key):
        import numpy as np
        from tutortab import chord_model as cm
        r = np.full((100, 13), 0.01)
        r[:, 9] = 0.88
        q = np.full((100, cm.NQ), 0.01)
        q[:, 1] = 0.9
        b = r.copy()
        return {"root": np.log(r), "qual": np.log(q / q.sum(1, keepdims=True)), "bass": np.log(b)}


def test_pipeline_with_chord_model_and_arrangement(tmp_path, fake_registry, monkeypatch):
    monkeypatch.setitem(tx.CHORD_MODELS, "fake_chords", FakeChordModel)
    arr = tmp_path / "arrange"
    arr.mkdir()
    (arr / "shapes.json").write_text(json.dumps({"voicings": {"Am": [[[None, 0, 2, 2, 1, 0], 8]]}, "patterns": {},
                                                  "name_freq": {"Am": 10}, "capo_freq": {"0": 10}, "lambda": 1.0, "capo_beta": 2.0}))
    res, stages = run_fake(tmp_path, chords="fake_chords", arrange_dir=str(arr))
    assert tx.validate(res) == []
    assert stages == ["detecting", "fingering", "beats", "chords", "arranging"]
    st = res["pipeline"]["stages"]
    assert st["chords"]["name"] == "fake_chords" and st["bars"]["name"] == "meter" and st["arrangement"]["name"] == "arrange_v1"
    assert res["bars"] and all(b["role"] in ("rhythm", "lead") for b in res["bars"])
    named = [b["chord"] for b in res["bars"] if b["chord"]]
    assert named and all(c["name"] == "Am" and c["frets"] == [None, 0, 2, 2, 1, 0] and c["capo"] == 0 for c in named)
    assert all(c["source"] == "fake_chords" or c["source"] == "chord_model" for c in res["chords"])
    assert len(res["raw_notes"]) == 17 and all(n["string"] is not None for n in res["notes"])
    assert all("t_q" in n for n in res["notes"])
    bad = json.loads(json.dumps(res))
    bad["bars"][0]["chord"] = {"name": "Am", "frets": [0, 1]}
    assert tx.validate(bad)


# --------------------------------------------------------------------------- separation front end
def _fake_separator(tmp_path):
    py = tmp_path / "sep-python"
    py.write_text("#!/bin/bash\n# fake demucs: args ... -o OUT IN.wav; copies the input to guitar/other\n"
                  "out=''; prev=''; for a in \"$@\"; do [ \"$prev\" = '-o' ] && out=$a; prev=$a; last=$a; done\n"
                  "mkdir -p \"$out/htdemucs_6s/in\"; cp \"$last\" \"$out/htdemucs_6s/in/guitar.wav\"; "
                  "cp \"$last\" \"$out/htdemucs_6s/in/other.wav\"; echo call >> \"$(dirname $0)/calls\"\n")
    py.write_text(py.read_text().replace("# fake demucs", "[ \"$1\" = -c ] && { [ \"$HF_HUB_OFFLINE\" = 1 ] && exit 0 || exit 9; }\n# fake demucs"))
    py.chmod(0o755)
    return py


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_detector_input_stems_are_cached_and_only_for_the_detector(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    py = _fake_separator(tmp_path)
    audio = tmp_path / "take.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1", str(audio)], check=True)
    cfg = {"detector_input": "guitar_stem", "separator": {"python": str(py)}}
    p, info = tx.detector_input_audio(audio, "abc", cfg)
    assert p.name == "guitar.wav" and p.exists() and info["name"] == "guitar_stem" and info["cached"] is False
    p2, info2 = tx.detector_input_audio(audio, "abc", dict(cfg, detector_input="guitar_plus_other"))
    assert p2.name == "guitar_plus_other.wav" and p2.exists()
    p3, info3 = tx.detector_input_audio(audio, "abc", cfg)
    assert info3["cached"] is True and (tmp_path / "calls").read_text().count("call") == 1    # separated once
    assert tx.detector_input_audio(audio, "abc", {"detector_input": "mix"}) == (audio, {"name": "mix"})
    with pytest.raises(KeyError):
        tx.detector_input_audio(audio, "abc", {"detector_input": "drums"})


def test_detector_input_refuses_when_the_model_does_not_load_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    py = tmp_path / "py"
    py.write_text("#!/bin/bash\nexit 1\n")
    py.chmod(0o755)
    with pytest.raises(tx.PipelineError, match="never downloaded"):
        tx.detector_input_audio(tmp_path / "x.wav", "abc", {"detector_input": "guitar_stem", "separator": {"python": str(py)}})


def test_config_default_detector_input_is_the_adopted_stem():
    cfg = tx.load_config()                  # round 6: adopted on dev (results/separation-frontend.md)
    assert cfg["detector_input"] in ("auto", "guitar_plus_other") and cfg["detector_input"] in tx.DETECTOR_INPUTS


def test_kong_detector_config_decode_and_duration_cap(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr(tx, "CACHE", tmp_path / "cache")
    ck1 = tmp_path / "a.pt"
    ck2 = tmp_path / "b.pt"
    ck1.write_bytes(b"ckpt-a")
    ck2.write_bytes(b"ckpt-b")
    cfg = tx.load_config(detector="kong", kong_checkpoints=[str(ck1), str(ck2)],
                         kong_onset_thr=0.2, kong_frame_thr=0.5, kong_max_dur_s=0.15)
    det = tx.get_detector("kong", cfg)
    assert det.name == "kong" and len(det.checkpoints) == 2 and len(det.weights_sha()) == 16
    assert det.info()["max_dur_s"] == 0.15
    # Synthetic probabilities: one long note of 1.0 s on MIDI 45 (index 12 from MIDI 33) at 100 fps
    on = np.zeros((150, 56), np.float32)
    fr = np.zeros((150, 56), np.float32)
    on[10, 12] = 0.9
    fr[10:110, 12] = 0.9
    notes = det.decode_probs(on, fr)
    assert len(notes) == 1 and notes[0]["pitch"] == 45 and notes[0]["dur"] == 0.15
    with pytest.raises(tx.PipelineError, match="missing"):
        tx.get_detector("kong", dict(cfg, kong_checkpoints=[str(tmp_path / "nope.pt")])).weights_sha()


def test_pool_repeat_probs_reinforces_repeated_sections():
    import numpy as np
    on = np.zeros((400, 4), np.float32)
    on[50, 1] = 0.8   # repeated riff note in both A sections
    on[250, 1] = 0.2  # weaker on second pass
    on[70, 2] = 0.6   # one-off bleed note only in first pass
    bars = [
        {"t": 0.0, "t_end": 1.0, "section": "A"},
        {"t": 1.0, "t_end": 2.0, "section": "B"},
        {"t": 2.0, "t_end": 3.0, "section": "A"},
    ]
    pooled = tx.pool_repeat_probs(on, bars, fps=100.0, alpha=0.5)
    assert pooled[250, 1] > on[250, 1] and pooled[70, 2] < on[70, 2]
