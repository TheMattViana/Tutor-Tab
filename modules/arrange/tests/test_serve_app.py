"""scripts/serve_app.py: Range requests, content types, path-escape rejection, index meta tag."""
import hashlib
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("serve_app", Path(__file__).resolve().parents[1] / "scripts/serve_app.py")
serve_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve_app)

DATA = bytes(range(256)) * 40  # 10240 bytes, every offset has a known value


def model_tx(vid, det="basic_pitch"):
    return {"schema": "tutortab.transcription/2", "kind": "model_output", "video_id": vid, "title": vid, "duration": 1.0,
            "created": "2026-11-18T00:00:00Z", "source": {"type": "youtube", "id": vid},
            "pipeline": {"version": "tt-test", "stages": {"detector": {"name": det}}}, "notes": [], "beats": [],
            "downbeats": [], "bars": [], "chords": []}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("srv")
    audio, app = root / "audio", root / "app"
    audio.mkdir()
    app.mkdir()
    (audio / "-abc_DEF123.m4a").write_bytes(DATA)
    (audio / "webmOnly01.webm").write_bytes(b"w" * 100)
    (audio / "notes.txt").write_text("not audio")
    (root / "secret.m4a").write_bytes(b"outside the audio dir")
    (app / "index.html").write_text("<!doctype html><html><head><meta charset=utf-8></head><body>hi</body></html>")
    (app / "audio_map.json").write_text(json.dumps({"charts": {"song-a": "-abc_DEF123", "song-b": "missingId99"}}))
    (app / "charts").mkdir()
    (app / "charts" / "song-a.json").write_text(json.dumps({"song_id": "song-a", "segments": []}))
    tx = app / "transcriptions"
    tx.mkdir()
    for vid in ("-abc_DEF123", "missingId99"):
        (tx / f"{vid}.basic_pitch.json").write_text(json.dumps(model_tx(vid)))
    (tx / "-abc_DEF123.listening_model.json").write_text(json.dumps(model_tx("-abc_DEF123", "listening_model")))
    # a file whose name and recorded detector disagree, an unversioned file and an unknown detector are not listed
    (tx / "missingId99.listening_model.json").write_text(json.dumps(model_tx("missingId99", "basic_pitch")))
    (tx / "unversion01.json").write_text(json.dumps(model_tx("unversion01")))
    (tx / "otherDet001.crepe.json").write_text(json.dumps(model_tx("otherDet001", "crepe")))
    # stored / hand-made data dropped into the folder is not listed
    (tx / "song-a.json").write_text(json.dumps({"song_id": "song-a", "segments": [], "beat_times": []}))
    (tx / "fakeLesson1.json").write_text(json.dumps(dict(model_tx("fakeLesson1"), kind="lesson_chart")))
    (app / "samples.json").write_text(json.dumps({"samples": [{"id": "missingId99"}]}))
    stems = root / "stems"
    h = hashlib.sha256(DATA).hexdigest()[:16]
    (stems / h).mkdir(parents=True)
    (stems / h / "guitar_plus_other.wav").write_bytes(b"RIFF" + b"G" * 200)
    (stems / h / "drums_plus_bass.wav").write_bytes(b"RIFF" + b"B" * 150)
    (stems / h / "vocals.wav").write_bytes(b"RIFF" + b"V" * 100)  # not in allowlist
    srv = serve_app.make_server(0, audio, app, stem_dir=stems)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_binds_loopback_only(server):
    assert server.startswith("http://127.0.0.1:")


def test_whole_file_and_type(server):
    st, h, body = get(server + "/audio/-abc_DEF123")
    assert st == 200 and body == DATA
    assert h["Content-Type"] == "audio/mp4" and h["Accept-Ranges"] == "bytes"
    assert int(h["Content-Length"]) == len(DATA)


def test_extension_resolved_server_side(server):
    st, h, body = get(server + "/audio/webmOnly01")
    assert st == 200 and h["Content-Type"] == "audio/webm" and body == b"w" * 100


def test_head_has_headers_no_body(server):
    st, h, body = get(server + "/audio/-abc_DEF123", method="HEAD")
    assert st == 200 and body == b"" and int(h["Content-Length"]) == len(DATA)


@pytest.mark.parametrize("rng,start,end", [
    ("bytes=0-0", 0, 0),
    ("bytes=100-199", 100, 199),
    ("bytes=10000-", 10000, len(DATA) - 1),
    ("bytes=-50", len(DATA) - 50, len(DATA) - 1),
    ("bytes=10200-99999", 10200, len(DATA) - 1),  # end past EOF is clamped
])
def test_ranges(server, rng, start, end):
    st, h, body = get(server + "/audio/-abc_DEF123", headers={"Range": rng})
    assert st == 206
    assert h["Content-Range"] == f"bytes {start}-{end}/{len(DATA)}"
    assert body == DATA[start:end + 1] and int(h["Content-Length"]) == end - start + 1


@pytest.mark.parametrize("rng", ["bytes=10240-", "bytes=500-100", "bytes=-0"])
def test_unsatisfiable_range(server, rng):
    st, h, _ = get(server + "/audio/-abc_DEF123", headers={"Range": rng})
    assert st == 416 and h["Content-Range"] == f"bytes */{len(DATA)}"


def test_malformed_range_sends_whole_file(server):
    st, _, body = get(server + "/audio/-abc_DEF123", headers={"Range": "bytes=0-1,5-9"})
    assert st == 200 and body == DATA


@pytest.mark.parametrize("path", [
    "/audio/../secret", "/audio/..%2Fsecret", "/audio/%2e%2e%2fsecret", "/audio/..%5Csecret",
    "/audio/secret.m4a", "/audio/notes", "/audio/notes.txt", "/audio/", "/audio/-abc_DEF123.m4a",
    "/audio/missingId99", "/audio/a%00b",
])
def test_rejects_escapes_and_unknown(server, path):
    st, _, body = get(server + path)
    assert st == 404 and b"outside the audio dir" not in body


def test_find_audio_rejects_non_ids(tmp_path):
    (tmp_path / "x.m4a").write_bytes(b"1")
    assert serve_app.find_audio(tmp_path, "x") == tmp_path.resolve() / "x.m4a"
    for bad in ["../x", "x/../x", "/etc/passwd", "x.m4a", "", "a b"]:
        assert serve_app.find_audio(tmp_path, bad) is None


def test_index_lists_only_transcribed_ids_with_audio(server):
    st, h, body = get(server + "/")
    assert st == 200 and h["Content-Type"].startswith("text/html")
    assert b'<head><meta name="tutortab-audio" content="audio/ -abc_DEF123">' in body
    assert b"missingId99" not in body
    st2, _, body2 = get(server + "/index.html")
    assert st2 == 200 and body2 == body


def test_static_files_still_served(server):
    st, _, body = get(server + "/transcriptions/-abc_DEF123.basic_pitch.json")
    assert st == 200 and b"model_output" in body
    st, _, _ = get(server + "/../secret.m4a")
    assert st == 404


@pytest.mark.parametrize("path", ["/audio_map.json", "/charts/song-a.json", "/charts/", "/progressions.json", "/lesson_tabs.json"])
def test_stored_song_data_not_served(server, path):
    st, _, _ = get(server + path)
    assert st == 404


def test_library_lists_only_model_output(server):
    st, h, body = get(server + "/api/library")
    assert st == 200 and h["Content-Type"].startswith("application/json")
    lib = json.loads(body)
    ids = [e["id"] for e in lib["items"]]
    assert ids == ["missingId99", "-abc_DEF123"]           # sample first; hand-made / non-model files left out
    assert [e["audio"] for e in lib["items"]] == [False, True]
    assert lib["items"][0]["sample"] is True and lib["items"][0]["pipeline"] == "tt-test"
    assert lib["transcribe"] is False                       # no job manager on this test server
    assert lib["detectors"] == ["basic_pitch", "listening_model", "kong"] and lib["default_detector"] in lib["detectors"]
    variants = {e["id"]: [v["detector"] for v in e["variants"]] for e in lib["items"]}
    assert variants == {"missingId99": ["basic_pitch"], "-abc_DEF123": ["basic_pitch", "listening_model"]}
    urls = [v["url"] for v in lib["items"][1]["variants"]]
    assert urls == ["transcriptions/-abc_DEF123.basic_pitch.json", "transcriptions/-abc_DEF123.listening_model.json"]


def test_library_prefers_configured_default(tmp_path):
    app = tmp_path / "app"
    (app / "transcriptions").mkdir(parents=True)
    for det in ("basic_pitch", "listening_model"):
        (app / "transcriptions" / f"-abc_DEF123.{det}.json").write_text(json.dumps(model_tx("-abc_DEF123", det)))
    for default in ("basic_pitch", "listening_model"):
        (item,) = serve_app.library(app, tmp_path, default=default)
        assert item["default"] == default and item["detector"] == default
        assert item["url"] == f"transcriptions/-abc_DEF123.{default}.json"


def test_job_keys():
    assert serve_app.split_key("Q_L-0Ryhmic.listening_model") == ("Q_L-0Ryhmic", "listening_model")
    for bad in ("Q_L-0Ryhmic", "Q_L-0Ryhmic.crepe", "../etc/pass.basic_pitch", "Q_L-0Ryhmic.basic_pitch.x", ""):
        assert serve_app.split_key(bad) is None
    assert serve_app.job_key("Q_L-0Ryhmic", "basic_pitch") == "Q_L-0Ryhmic.basic_pitch"


def test_transcribe_off_without_jobs(server):
    req = urllib.request.Request(server + "/api/transcribe", data=b'{"url": "Q_L-0Ryhmic"}', method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    assert code == 503


def test_stem_endpoint_and_library_stems(server):
    # /api/library exposes available cached stems in allowlist order
    st, _, body = get(server + "/api/library")
    assert st == 200
    items = {e["id"]: e for e in json.loads(body)["items"]}
    assert items["-abc_DEF123"]["stems"] == ["guitar_plus_other", "drums_plus_bass"]
    assert items["missingId99"]["stems"] == []

    # Whole file + WAV content type
    st, h, body = get(server + "/stem/-abc_DEF123/guitar_plus_other")
    assert st == 200 and h["Content-Type"] == "audio/wav" and body == b"RIFF" + b"G" * 200

    # Range request on stem
    st, h, body = get(server + "/stem/-abc_DEF123/drums_plus_bass", headers={"Range": "bytes=0-15"})
    assert st == 206 and h["Content-Range"] == "bytes 0-15/154" and body == b"RIFF" + b"B" * 12

    # Disallowed stems, missing stems, path escapes -> 404
    for bad in (
        "/stem/-abc_DEF123/vocals",
        "/stem/-abc_DEF123/guitar",
        "/stem/-abc_DEF123/../secret",
        "/stem/missingId99/guitar_plus_other",
        "/stem/webmOnly01/guitar_plus_other",
        "/stem/-abc_DEF123",
        "/stem/",
    ):
        st, _, _ = get(server + bad)
        assert st == 404, f"expected 404 for {bad}, got {st}"
