from __future__ import annotations

import logging
import os
from typing import Optional

import whisper

from config import audio_config

logger = logging.getLogger(__name__)

_model_cache: Optional[whisper.Whisper] = None


class AudioTranscriptionError(RuntimeError):
    """Raised when audio cannot be decoded or transcribed."""


def _get_model() -> whisper.Whisper:
    global _model_cache
    if _model_cache is None:
        try:
            _model_cache = whisper.load_model(audio_config.whisper_model)
        except Exception as exc:
            raise AudioTranscriptionError(
                f"Could not load Whisper model '{audio_config.whisper_model}': {exc}"
            ) from exc
    return _model_cache


def reset_model_cache() -> None:
    """Drop the cached Whisper model (mainly useful for tests)."""
    global _model_cache
    _model_cache = None


def transcribe_audio_file(file_path: str) -> str:
    """
    Transcribe an audio file using Whisper.

    Raises AudioTranscriptionError when the file cannot be decoded
    (corrupt data, unsupported container, missing FFmpeg, ...).
    """
    if not file_path or not os.path.isfile(file_path):
        raise AudioTranscriptionError("Audio file is missing or was not uploaded correctly.")

    try:
        model = _get_model()
    except AudioTranscriptionError:
        raise

    try:
        result = model.transcribe(file_path)
    except Exception as exc:
        message = str(exc)
        if "Failed to load audio" in message:
            raise AudioTranscriptionError(
                "Audio could not be decoded. The recording may be corrupt or in an unsupported format."
            ) from exc
        raise AudioTranscriptionError(f"Transcription failed: {message}") from exc

    text = result.get("text", "") if isinstance(result, dict) else ""
    return str(text).strip()
