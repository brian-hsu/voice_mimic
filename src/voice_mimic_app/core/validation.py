from __future__ import annotations

from pathlib import Path

import soundfile as sf

from voice_mimic_app.config.settings import (
    REFERENCE_MAX_SECONDS,
    REFERENCE_MIN_SECONDS,
    REFERENCE_RECOMMENDED_SECONDS,
    SUPPORTED_AUDIO_EXTENSIONS,
)


class AudioValidationError(ValueError):
    """Raised when an audio file does not match MVP constraints."""


def validate_audio_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise AudioValidationError(f"找不到音訊檔案: {path}")

    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        suffixes = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise AudioValidationError(
            f"不支援的音訊格式: {path.suffix}。請使用: {suffixes}"
        )


def get_audio_duration_seconds(path: Path) -> float:
    info = sf.info(str(path))
    if info.samplerate <= 0:
        raise AudioValidationError("音訊採樣率無效。")
    return float(info.frames) / float(info.samplerate)


def validate_reference_audio(path: Path) -> float:
    validate_audio_file(path)
    duration = get_audio_duration_seconds(path)

    min_sec = REFERENCE_MIN_SECONDS
    max_sec = REFERENCE_MAX_SECONDS
    if not (min_sec <= duration <= max_sec):
        raise AudioValidationError(
            f"參考音建議約 {REFERENCE_RECOMMENDED_SECONDS:.0f} 秒"
            f"（允許 {min_sec:.0f}-{max_sec:.0f} 秒），目前為 {duration:.2f} 秒。"
        )

    return duration
