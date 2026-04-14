from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from voice_mimic_app.services.providers.base import VoiceConversionProvider
from voice_mimic_app.services.providers.cosyvoice_provider import (
    COSYVOICE_PROVIDER_KEY,
    CosyVoiceVoiceConversionProvider,
    get_cosyvoice_runtime_status,
)
from voice_mimic_app.services.providers.neural_provider import (
    MKL_NEURAL_VC_MODEL,
    NeuralVoiceConversionProvider,
    get_neural_runtime_status,
    recommended_provider_overrides,
)

MKL_PROVIDER_KEY = "coqui_mkl_vc"
DEFAULT_PROVIDER_OPTION_KEY = MKL_PROVIDER_KEY


@dataclass(frozen=True, slots=True)
class ProviderSelectionState:
    reference_seconds: float
    timbre_closeness_ratio: float
    clarity_amount: float


@dataclass(frozen=True, slots=True)
class ProviderOption:
    key: str
    label: str
    default_reference_seconds: float
    supports_reference_seconds: bool
    supports_timbre_controls: bool
    build_provider: Callable[[ProviderSelectionState], VoiceConversionProvider]
    build_runtime_text: Callable[[ProviderSelectionState], str]


def _build_neural_runtime_text(model_name: str, state: ProviderSelectionState) -> str:
    runtime = get_neural_runtime_status()
    if runtime.error:
        runtime_text = f"PyTorch 狀態未知：{runtime.error}"
    elif runtime.cuda_available:
        device_summary = ", ".join(runtime.device_names) if runtime.device_names else "CUDA device"
        runtime_text = (
            f"PyTorch {runtime.torch_version} | CUDA {runtime.cuda_version} | GPU 啟用：{device_summary}"
        )
    else:
        runtime_text = (
            f"PyTorch {runtime.torch_version} | 目前未啟用 CUDA。"
            " 你的模型推論現在仍是跑 CPU。"
        )

    if model_name == MKL_NEURAL_VC_MODEL:
        runtime_text += (
            f" | MKL-VC 會把這個秒數當作 reference pool，"
            f"目前 {state.reference_seconds:.1f} 秒，建議 8-12 秒。"
            " | 會依照音色貼近度調整參考音色匹配，並依照清晰度調整存在感，"
            "目標是保留來源語氣、語調與語速。"
        )
    return runtime_text


def _build_cosyvoice_runtime_text(_state: ProviderSelectionState) -> str:
    runtime = get_cosyvoice_runtime_status()
    if runtime.error:
        runtime_text = f"CosyVoice 尚未就緒：{runtime.error}"
    elif not runtime.model_dir_exists:
        runtime_text = f"CosyVoice runtime 已找到，但模型目錄不存在：{runtime.model_dir}"
    else:
        runtime_source = "外部 Python" if runtime.runtime_backend == "external_python" else "目前 app 環境"
        runtime_text = (
            f"CosyVoice {runtime.model_name} | runtime：{runtime_source}"
            f" | 模型目錄：{runtime.model_dir} | 偵測裝置偏好：{runtime.device}"
        )
        if runtime.python_executable is not None:
            runtime_text += f" | Python：{runtime.python_executable}"
    runtime_text += " | CosyVoice VC 目前走 audio-to-audio，不使用參考條件秒數與 MKL 專用滑桿。"
    return runtime_text


def _build_neural_provider(model_name: str, state: ProviderSelectionState) -> VoiceConversionProvider:
    return NeuralVoiceConversionProvider(
        model_name=model_name,
        reference_conditioning_seconds=state.reference_seconds,
        **recommended_provider_overrides(
            model_name,
            timbre_closeness_ratio=state.timbre_closeness_ratio,
            clarity_amount=state.clarity_amount,
        ),
    )


PROVIDER_OPTIONS = (
    ProviderOption(
        key=MKL_PROVIDER_KEY,
        label="MKL-VC（預設）",
        default_reference_seconds=8.0,
        supports_reference_seconds=True,
        supports_timbre_controls=True,
        build_provider=lambda state: _build_neural_provider(MKL_NEURAL_VC_MODEL, state),
        build_runtime_text=lambda state: _build_neural_runtime_text(MKL_NEURAL_VC_MODEL, state),
    ),
    ProviderOption(
        key=COSYVOICE_PROVIDER_KEY,
        label="CosyVoice-300M VC",
        default_reference_seconds=4.0,
        supports_reference_seconds=False,
        supports_timbre_controls=False,
        build_provider=lambda state: CosyVoiceVoiceConversionProvider(),
        build_runtime_text=_build_cosyvoice_runtime_text,
    ),
)


def list_provider_options() -> tuple[ProviderOption, ...]:
    return PROVIDER_OPTIONS


def get_provider_option(option_key: str) -> ProviderOption:
    for option in PROVIDER_OPTIONS:
        if option.key == option_key:
            return option
    raise KeyError(f"Unknown provider option: {option_key}")


def get_default_provider_option() -> ProviderOption:
    return get_provider_option(DEFAULT_PROVIDER_OPTION_KEY)


def clamp_reference_seconds(option: ProviderOption, reference_seconds: float) -> float:
    if not option.supports_reference_seconds:
        return option.default_reference_seconds
    return max(3.0, float(reference_seconds))


def build_provider_selection_state(
    option: ProviderOption,
    reference_seconds: float,
    timbre_closeness_ratio: float,
    clarity_amount: float,
) -> ProviderSelectionState:
    return ProviderSelectionState(
        reference_seconds=clamp_reference_seconds(option, reference_seconds),
        timbre_closeness_ratio=float(np.clip(timbre_closeness_ratio, 0.0, 1.5)),
        clarity_amount=float(np.clip(clarity_amount, -1.0, 1.0)),
    )
