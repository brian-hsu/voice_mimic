from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from voice_mimic_app.core.models import ConversionRequest
from voice_mimic_app.services.providers.dummy_provider import (
    ReferenceGuidedVoiceConversionProvider,
)


def _write_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.astype(np.float32), sample_rate)


def _spectral_centroid(waveform: np.ndarray, sample_rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(waveform))
    freqs = np.fft.rfftfreq(waveform.size, d=1.0 / sample_rate)
    denom = float(np.sum(spectrum)) + 1e-8
    return float(np.sum(freqs * spectrum) / denom)


def test_reference_guided_provider_changes_timbre(tmp_path: Path) -> None:
    sample_rate = 16000
    duration = 1.0
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)

    # Source: lower-frequency dominant
    source = 0.7 * np.sin(2 * np.pi * 180 * t) + 0.3 * np.sin(2 * np.pi * 360 * t)
    # Reference: brighter spectrum
    reference = 0.7 * np.sin(2 * np.pi * 900 * t) + 0.3 * np.sin(2 * np.pi * 1800 * t)

    source_path = tmp_path / "source.wav"
    reference_path = tmp_path / "reference.wav"
    output_path = tmp_path / "output.wav"

    _write_wav(source_path, source, sample_rate)
    _write_wav(reference_path, reference, sample_rate)

    provider = ReferenceGuidedVoiceConversionProvider()
    result = provider.convert(
        ConversionRequest(
            source_audio_path=source_path,
            reference_audio_path=reference_path,
            output_audio_path=output_path,
        )
    )

    assert result.success is True
    assert output_path.exists()

    out, out_sr = sf.read(str(output_path))
    assert out_sr == sample_rate
    assert out.shape[0] == source.shape[0]

    # Ensure output is not identical to source.
    mean_abs_delta = float(np.mean(np.abs(out - source)))
    assert mean_abs_delta > 0.01

    source_centroid = _spectral_centroid(source, sample_rate)
    output_centroid = _spectral_centroid(out.astype(np.float64), sample_rate)
    assert output_centroid > source_centroid

