from __future__ import annotations

import wave
from pathlib import Path

import pytest

from voice_mimic_app.core.validation import AudioValidationError, validate_audio_file, validate_reference_audio


def _write_silent_wav(path: Path, duration_sec: float, sample_rate: int = 16000) -> None:
    frame_count = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)


def test_validate_audio_file_accepts_wav(tmp_path: Path) -> None:
    audio = tmp_path / "ok.wav"
    _write_silent_wav(audio, duration_sec=1.0)
    validate_audio_file(audio)


def test_validate_audio_file_rejects_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioValidationError):
        validate_audio_file(bad_file)


def test_validate_reference_audio_accepts_15_seconds(tmp_path: Path) -> None:
    audio = tmp_path / "ref.wav"
    _write_silent_wav(audio, duration_sec=15.0)
    duration = validate_reference_audio(audio)
    assert 14.9 <= duration <= 15.1


def test_validate_reference_audio_accepts_30_seconds(tmp_path: Path) -> None:
    audio = tmp_path / "ref_30.wav"
    _write_silent_wav(audio, duration_sec=30.0)
    duration = validate_reference_audio(audio)
    assert 29.9 <= duration <= 30.1


def test_validate_reference_audio_rejects_short_audio(tmp_path: Path) -> None:
    audio = tmp_path / "ref_short.wav"
    _write_silent_wav(audio, duration_sec=2.0)
    with pytest.raises(AudioValidationError):
        validate_reference_audio(audio)


def test_validate_reference_audio_rejects_too_long_audio(tmp_path: Path) -> None:
    audio = tmp_path / "ref_long.wav"
    _write_silent_wav(audio, duration_sec=31.0)
    with pytest.raises(AudioValidationError):
        validate_reference_audio(audio)
