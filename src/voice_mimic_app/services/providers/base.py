from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from voice_mimic_app.core.models import ConversionRequest, ConversionResult

ProgressCallback = Callable[[int, str], None]


class ProviderDependencyError(RuntimeError):
    def __init__(self, message: str, install_hint: str | None = None) -> None:
        super().__init__(message)
        self.install_hint = install_hint


class VoiceConversionProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def convert(
        self,
        request: ConversionRequest,
        on_progress: ProgressCallback | None = None,
    ) -> ConversionResult:
        """Convert source audio into target timbre."""
