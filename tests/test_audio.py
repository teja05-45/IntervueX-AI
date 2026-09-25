from __future__ import annotations

import os

import pytest


def test_transcribe_missing_file_raises_wrapped_error():
    from audio_io import AudioTranscriptionError
    from audio_io.stt import transcribe_audio_file

    with pytest.raises(AudioTranscriptionError, match="missing"):
        transcribe_audio_file("definitely_missing_audio.wav")


def test_transcribe_corrupt_audio_raises_wrapped_error(monkeypatch, tmp_path):
    from audio_io import AudioTranscriptionError
    from audio_io import stt

    class FakeModel:
        def transcribe(self, path):
            raise RuntimeError("Failed to load audio: ffmpeg exit 1")

    monkeypatch.setattr(stt, "_model_cache", FakeModel())
    corrupt = tmp_path / "corrupt.webm"
    corrupt.write_bytes(b"not audio")
    with pytest.raises(AudioTranscriptionError, match="could not be decoded"):
        stt.transcribe_audio_file(str(corrupt))


def test_transcribe_generic_failure_wrapped(monkeypatch, tmp_path):
    from audio_io import AudioTranscriptionError
    from audio_io import stt

    class FakeModel:
        def transcribe(self, path):
            raise ValueError("weird internal state")

    monkeypatch.setattr(stt, "_model_cache", FakeModel())
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"data")
    with pytest.raises(AudioTranscriptionError, match="Transcription failed"):
        stt.transcribe_audio_file(str(audio))


def test_transcribe_empty_result_returns_empty_string(monkeypatch, tmp_path):
    from audio_io import stt

    class FakeModel:
        def transcribe(self, path):
            return {"text": "   \n"}

    monkeypatch.setattr(stt, "_model_cache", FakeModel())
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"data")
    assert stt.transcribe_audio_file(str(audio)) == ""


def test_transcribe_success_strips_text(monkeypatch, tmp_path):
    from audio_io import stt

    class FakeModel:
        def transcribe(self, path):
            return {"text": "  hello world  "}

    monkeypatch.setattr(stt, "_model_cache", FakeModel())
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"data")
    assert stt.transcribe_audio_file(str(audio)) == "hello world"


def test_model_load_failure_wrapped(monkeypatch):
    from audio_io import AudioTranscriptionError
    from audio_io import stt

    monkeypatch.setattr(stt, "_model_cache", None)

    def fail_load(name):
        raise OSError("download failed")

    import whisper

    monkeypatch.setattr(whisper, "load_model", fail_load)
    with pytest.raises(AudioTranscriptionError, match="Whisper model"):
        stt._get_model()


def test_tts_survives_init_failure(monkeypatch):
    import audio_io.tts as tts

    monkeypatch.setattr(tts, "_engine", None)
    monkeypatch.setattr(tts, "_engine_failed", False)

    def fail_init():
        raise OSError("no audio device")

    monkeypatch.setattr(tts.pyttsx3, "init", fail_init)
    # Must not raise.
    tts.speak_text("hello")


def test_tts_empty_text_is_noop():
    from audio_io.tts import speak_text

    speak_text("   ")


def test_tts_runtime_failure_swallowed(monkeypatch):
    import audio_io.tts as tts

    class FakeEngine:
        def say(self, text):
            pass

        def runAndWait(self):
            raise RuntimeError("device gone")

    monkeypatch.setattr(tts, "_engine", FakeEngine())
    monkeypatch.setattr(tts, "_engine_failed", False)
    # Must not raise.
    tts.speak_text("hello")
