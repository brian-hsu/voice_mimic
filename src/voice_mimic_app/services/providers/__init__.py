"""Voice conversion provider implementations."""

from voice_mimic_app.services.providers.base import ProviderDependencyError, VoiceConversionProvider
from voice_mimic_app.services.providers.cosyvoice_provider import (
    COSYVOICE_PROVIDER_KEY,
    CosyVoiceDependencyError,
    CosyVoiceVoiceConversionProvider,
    get_cosyvoice_runtime_status,
)
from voice_mimic_app.services.providers.dummy_provider import (
    DummyVoiceConversionProvider,
    ReferenceGuidedVoiceConversionProvider,
)
from voice_mimic_app.services.providers.neural_provider import (
    DEFAULT_NEURAL_VC_MODEL,
    KNN_NEURAL_VC_MODEL,
    KNOWN_NEURAL_VC_MODELS,
    MKL_NEURAL_VC_MODEL,
    NeuralVoiceConversionProvider,
    NeuralProviderDependencyError,
    get_neural_runtime_status,
)
from voice_mimic_app.services.providers.registry import (
    DEFAULT_PROVIDER_OPTION_KEY,
    MKL_PROVIDER_KEY,
    ProviderOption,
    ProviderSelectionState,
    build_provider_selection_state,
    get_default_provider_option,
    get_provider_option,
    list_provider_options,
)

__all__ = [
    "ProviderDependencyError",
    "VoiceConversionProvider",
    "DummyVoiceConversionProvider",
    "ReferenceGuidedVoiceConversionProvider",
    "COSYVOICE_PROVIDER_KEY",
    "CosyVoiceDependencyError",
    "CosyVoiceVoiceConversionProvider",
    "DEFAULT_NEURAL_VC_MODEL",
    "DEFAULT_PROVIDER_OPTION_KEY",
    "KNN_NEURAL_VC_MODEL",
    "KNOWN_NEURAL_VC_MODELS",
    "MKL_NEURAL_VC_MODEL",
    "MKL_PROVIDER_KEY",
    "NeuralVoiceConversionProvider",
    "NeuralProviderDependencyError",
    "ProviderOption",
    "ProviderSelectionState",
    "build_provider_selection_state",
    "get_cosyvoice_runtime_status",
    "get_default_provider_option",
    "get_neural_runtime_status",
    "get_provider_option",
    "list_provider_options",
]
