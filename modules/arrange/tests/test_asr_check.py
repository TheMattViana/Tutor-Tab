import json

from tutortab.asr_check import check


def _setup(tmp_path, words, caption_text):
    (tmp_path / "data/transcripts/whisperx").mkdir(parents=True)
    (tmp_path / "data/transcripts/youtube").mkdir(parents=True)
    segs = [{"words": [{"word": w, "start": i, "end": i + 0.1} for i, w in enumerate(words)]}]
    (tmp_path / "data/transcripts/whisperx/v.json").write_text(json.dumps({"segments": segs}))
    (tmp_path / "data/transcripts/youtube/v.en-orig.vtt").write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n" + caption_text + "\n")


def test_degenerate_music_loop_is_caught(tmp_path):
    _setup(tmp_path, [" Music"] * 300 + [" hey"], " ".join(["word"] * 200))
    ok, msg = check("v", tmp_path)
    assert not ok and "ratio=0.01" in msg


def test_normal_transcript_passes(tmp_path):
    _setup(tmp_path, [" third", " fret", " on", " the", " B"] * 40, " ".join(["word"] * 210))
    assert check("v", tmp_path)[0]


def test_original_recordings_pass_without_words(tmp_path):
    _setup(tmp_path, [" Music"] * 50, " ".join(["word"] * 200))
    (tmp_path / "data/manifest.csv").write_text("video_id,kind\nv,original\n")
    ok, msg = check("v", tmp_path)
    assert ok and "original recording" in msg
