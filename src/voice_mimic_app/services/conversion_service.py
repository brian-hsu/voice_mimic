from __future__ import annotations

from pathlib import Path
from typing import Callable

from voice_mimic_app.core.models import ConversionRequest, ConversionResult
from voice_mimic_app.core.validation import validate_audio_file, validate_reference_audio
from voice_mimic_app.services.providers.base import VoiceConversionProvider

ProgressCallback = Callable[[int, str], None]


class ConversionService:
    def __init__(self, provider: VoiceConversionProvider) -> None:
        self.provider = provider

    def convert(
        self,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> ConversionResult:
        validate_audio_file(source_audio_path)
        reference_duration = validate_reference_audio(reference_audio_path)

        request = ConversionRequest(
            source_audio_path=source_audio_path,
            reference_audio_path=reference_audio_path,
            output_audio_path=output_audio_path,
        )

        result = self.provider.convert(request=request, on_progress=on_progress)
        result.details["reference_duration_seconds"] = f"{reference_duration:.2f}"
        return result

