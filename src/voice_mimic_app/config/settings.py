from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RECORDINGS_DIR = DATA_DIR / "recordings"
REFERENCES_DIR = DATA_DIR / "references"
OUTPUTS_DIR = DATA_DIR / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"
VOICES_DIR = ASSETS_DIR / "voices"
PRETRAINED_MODELS_DIR = PROJECT_ROOT / "pretrained_models"


def _resolve_optional_env_path(env_name: str) -> Path | None:
    raw_value = os.getenv(env_name, "").strip()
    if not raw_value:
        return None
    return Path(raw_value).expanduser()


def _detect_default_cosyvoice_python() -> Path | None:
    return _resolve_optional_env_path("COSYVOICE_PYTHON")


COSYVOICE_MODEL_DIR = Path(
    os.getenv("COSYVOICE_MODEL_DIR", str(PRETRAINED_MODELS_DIR / "CosyVoice-300M"))
)
COSYVOICE_PYTHON = _detect_default_cosyvoice_python()

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
REFERENCE_RECOMMENDED_SECONDS = 15.0
REFERENCE_MIN_SECONDS = 5.0
REFERENCE_MAX_SECONDS = 30.0


def ensure_runtime_dirs() -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    PRETRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
