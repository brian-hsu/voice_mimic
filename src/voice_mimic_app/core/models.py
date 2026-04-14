from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ConversionRequest:
    source_audio_path: Path
    reference_audio_path: Path
    output_audio_path: Path


@dataclass(slots=True)
class ConversionResult:
    success: bool
    output_audio_path: Path
    provider_name: str
    message: str = ""
    details: dict[str, str] = field(default_factory=dict)

