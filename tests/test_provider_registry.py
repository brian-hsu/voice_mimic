from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_mimic_app.core.models import ConversionRequest
from voice_mimic_app.services.providers import ProviderDependencyError
from voice_mimic_app.services.providers.cosyvoice_provider import (
    COSYVOICE_PROVIDER_KEY,
    CosyVoiceDependencyError,
    CosyVoiceRuntimeStatus,
    CosyVoiceVoiceConversionProvider,
    get_cosyvoice_runtime_status,
)
from voice_mimic_app.services.providers.neural_provider import NeuralVoiceConversionProvider
from voice_mimic_app.services.providers.registry import (
    DEFAULT_PROVIDER_OPTION_KEY,
    MKL_PROVIDER_KEY,
    build_provider_selection_state,
    get_default_provider_option,
    get_provider_option,
    list_provider_options,
)


def _write_wav(path: Path, waveform: np.ndarray, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.astype(np.float32), sample_rate)


def test_provider_registry_only_exposes_mkl_and_cosyvoice_options() -> None:
    options = list_provider_options()
    keys = {option.key for option in options}

    assert keys == {MKL_PROVIDER_KEY, COSYVOICE_PROVIDER_KEY}
    assert COSYVOICE_PROVIDER_KEY in keys
    assert get_default_provider_option().key == DEFAULT_PROVIDER_OPTION_KEY == MKL_PROVIDER_KEY


def test_provider_selection_state_clamps_reference_seconds_for_non_reference_provider() -> None:
    option = get_provider_option(COSYVOICE_PROVIDER_KEY)

    state = build_provider_selection_state(
        option,
        reference_seconds=11.0,
        timbre_closeness_ratio=1.8,
        clarity_amount=-2.0,
    )

    assert state.reference_seconds == option.default_reference_seconds
    assert state.timbre_closeness_ratio == 1.5
    assert state.clarity_amount == -1.0


def test_registry_builds_expected_provider_types() -> None:
    default_option = get_default_provider_option()
    default_state = build_provider_selection_state(
        default_option,
        reference_seconds=8.0,
        timbre_closeness_ratio=0.6,
        clarity_amount=0.0,
    )
    cosyvoice_option = get_provider_option(COSYVOICE_PROVIDER_KEY)
    cosyvoice_state = build_provider_selection_state(
        cosyvoice_option,
        reference_seconds=4.0,
        timbre_closeness_ratio=0.6,
        clarity_amount=0.0,
    )

    assert isinstance(default_option.build_provider(default_state), NeuralVoiceConversionProvider)
    assert isinstance(cosyvoice_option.build_provider(cosyvoice_state), CosyVoiceVoiceConversionProvider)


def test_cosyvoice_provider_uses_shared_dependency_error_base(monkeypatch, tmp_path: Path) -> None:
    provider = CosyVoiceVoiceConversionProvider(
        model_dir=tmp_path / "missing-model",
        runtime_python=None,
    )
    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_in_process_runtime",
        lambda prefer_gpu=True: ("cpu", None),
    )
    monkeypatch.setattr(provider, "_import_auto_model", lambda: object)

    with pytest.raises(CosyVoiceDependencyError) as exc_info:
        provider._load_model()

    assert isinstance(exc_info.value, ProviderDependencyError)
    assert "模型目錄" in str(exc_info.value)
    assert exc_info.value.install_hint is not None


def test_cosyvoice_provider_surfaces_missing_python_dependency_with_install_hint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "CosyVoice-300M"
    model_dir.mkdir()

    class _BrokenAutoModel:
        def __init__(self, model_dir: str) -> None:
            del model_dir
            raise ModuleNotFoundError("No module named 'diffusers'")

    provider = CosyVoiceVoiceConversionProvider(
        model_dir=model_dir,
        runtime_python=None,
    )
    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_in_process_runtime",
        lambda prefer_gpu=True: ("cpu", None),
    )
    monkeypatch.setattr(provider, "_import_auto_model", lambda: _BrokenAutoModel)

    with pytest.raises(CosyVoiceDependencyError) as exc_info:
        provider._load_model()

    assert "diffusers" in str(exc_info.value)
    assert exc_info.value.install_hint is not None
    assert "uv sync --extra dev --extra neural" in exc_info.value.install_hint


def test_cosyvoice_provider_can_convert_with_fake_runtime(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "CosyVoice-300M"
    model_dir.mkdir()

    class _FakeAutoModel:
        def __init__(self, model_dir: str) -> None:
            self.model_dir = model_dir
            self.sample_rate = 16000

        def inference_vc(self, source_wav: str, reference_wav: str, stream: bool = False):
            del source_wav, reference_wav, stream
            yield {"tts_speech": np.full((1, 800), 0.1, dtype=np.float32)}
            yield {"tts_speech": np.full((1, 800), -0.1, dtype=np.float32)}

    provider = CosyVoiceVoiceConversionProvider(
        model_dir=model_dir,
        runtime_python=None,
    )
    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_in_process_runtime",
        lambda prefer_gpu=True: ("cpu", None),
    )
    monkeypatch.setattr(provider, "_import_auto_model", lambda: _FakeAutoModel)

    source_path = tmp_path / "source.wav"
    reference_path = tmp_path / "reference.wav"
    output_path = tmp_path / "output.wav"
    _write_wav(source_path, np.sin(np.linspace(0.0, 4.0, 1600, endpoint=False)))
    _write_wav(reference_path, np.sin(np.linspace(0.0, 5.0, 1600, endpoint=False)))

    result = provider.convert(
        ConversionRequest(
            source_audio_path=source_path,
            reference_audio_path=reference_path,
            output_audio_path=output_path,
        )
    )

    assert result.success is True
    assert result.provider_name == COSYVOICE_PROVIDER_KEY
    assert output_path.exists()
    rendered, sample_rate = sf.read(str(output_path))
    assert sample_rate == 16000
    assert rendered.shape[0] == 1600
    assert result.details["cosyvoice_chunk_count"] == "2"


def test_cosyvoice_provider_can_convert_with_external_python_runtime(
    monkeypatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "CosyVoice-300M"
    model_dir.mkdir()
    external_python = tmp_path / "cosyvoice-python.exe"
    external_python.write_text("")

    provider = CosyVoiceVoiceConversionProvider(
        model_dir=model_dir,
        runtime_python=external_python,
    )

    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_external_runtime",
        lambda python_executable: ("cuda", None) if python_executable == external_python else ("cpu", "bad"),
    )
    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_in_process_runtime",
        lambda prefer_gpu=True: ("cpu", "missing"),
    )

    def _fake_external_conversion(
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
        python_executable: Path | None,
    ) -> dict[str, int]:
        del source_audio_path, reference_audio_path
        assert python_executable == external_python
        _write_wav(output_audio_path, np.full(1600, 0.05, dtype=np.float32))
        return {
            "chunk_count": 1,
            "sample_rate": 16000,
        }

    monkeypatch.setattr(provider, "_run_external_conversion", _fake_external_conversion)

    source_path = tmp_path / "source.wav"
    reference_path = tmp_path / "reference.wav"
    output_path = tmp_path / "output.wav"
    _write_wav(source_path, np.sin(np.linspace(0.0, 4.0, 1600, endpoint=False)))
    _write_wav(reference_path, np.sin(np.linspace(0.0, 5.0, 1600, endpoint=False)))

    result = provider.convert(
        ConversionRequest(
            source_audio_path=source_path,
            reference_audio_path=reference_path,
            output_audio_path=output_path,
        )
    )

    assert result.success is True
    assert result.details["cosyvoice_runtime"] == "external_python"
    assert result.details["cosyvoice_python"] == str(external_python)
    assert result.details["output_sample_rate"] == "16000"
    assert output_path.exists()


def test_cosyvoice_runtime_status_uses_external_python_probe(monkeypatch, tmp_path: Path) -> None:
    runtime_python = tmp_path / "cosyvoice-python.exe"
    runtime_python.write_text("")
    model_dir = tmp_path / "CosyVoice-300M"
    model_dir.mkdir()

    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_in_process_runtime",
        lambda prefer_gpu=True: ("cpu", "missing"),
    )
    monkeypatch.setattr(
        "voice_mimic_app.services.providers.cosyvoice_provider._probe_external_runtime",
        lambda python_executable: ("cuda", None) if python_executable == runtime_python else ("cpu", "bad"),
    )

    status = get_cosyvoice_runtime_status(
        model_dir=model_dir,
        runtime_python=runtime_python,
    )

    assert status == CosyVoiceRuntimeStatus(
        model_dir=model_dir,
        model_name="CosyVoice-300M",
        model_dir_exists=True,
        import_available=True,
        device="cuda",
        runtime_backend="external_python",
        python_executable=runtime_python,
        error=None,
    )


def test_cosyvoice_runtime_status_includes_install_hint_when_runtime_missing(tmp_path: Path) -> None:
    missing_model_dir = tmp_path / "missing-model"
    from voice_mimic_app.services.providers import cosyvoice_provider

    original_probe = cosyvoice_provider._probe_in_process_runtime
    cosyvoice_provider._probe_in_process_runtime = lambda prefer_gpu=True: ("cpu", "missing")
    try:
        status = get_cosyvoice_runtime_status(
            model_dir=missing_model_dir,
            runtime_python=None,
        )
    finally:
        cosyvoice_provider._probe_in_process_runtime = original_probe

    assert status.error is not None
    assert status.install_hint is not None
    assert "COSYVOICE_MODEL_DIR" in status.install_hint
