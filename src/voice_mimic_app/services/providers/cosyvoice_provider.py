from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

from voice_mimic_app.config.settings import COSYVOICE_MODEL_DIR, COSYVOICE_PYTHON, PROJECT_ROOT
from voice_mimic_app.core.models import ConversionRequest, ConversionResult
from voice_mimic_app.services.providers.base import (
    ProgressCallback,
    ProviderDependencyError,
    VoiceConversionProvider,
)

COSYVOICE_PROVIDER_KEY = "cosyvoice_300m_vc"
DEFAULT_COSYVOICE_MODEL_DIR = COSYVOICE_MODEL_DIR
DEFAULT_COSYVOICE_PYTHON = COSYVOICE_PYTHON
COSYVOICE_MODEL_NAME = "CosyVoice-300M"
COSYVOICE_IN_PROCESS_BACKEND = "in_process"
COSYVOICE_EXTERNAL_PYTHON_BACKEND = "external_python"
COSYVOICE_EXTERNAL_RUNNER = (
    PROJECT_ROOT
    / "src"
    / "voice_mimic_app"
    / "services"
    / "providers"
    / "cosyvoice_external_runner.py"
)
COSYVOICE_REQUIRED_PYTHON_PACKAGES: dict[str, str] = {
    "diffusers": "diffusers==0.29.0",
}


def _normalize_optional_path(path_value: Path | str | None) -> Path | None:
    if path_value is None:
        return None
    raw_value = str(path_value).strip()
    if not raw_value:
        return None
    return Path(raw_value).expanduser()


def _extract_json_payload(raw_output: str) -> dict[str, Any] | None:
    for line in reversed(raw_output.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _format_runtime_import_error(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError):
        missing_name = getattr(exc, "name", None)
        if missing_name:
            pinned_requirement = COSYVOICE_REQUIRED_PYTHON_PACKAGES.get(missing_name)
            if pinned_requirement:
                return f"缺少必要套件 `{missing_name}`（建議版本：{pinned_requirement}）"
            return f"缺少必要套件 `{missing_name}`"
    return str(exc)


def _import_cosyvoice_runtime_modules() -> None:
    import diffusers as _diffusers  # noqa: F401
    from cosyvoice.cli.cosyvoice import AutoModel as _AutoModel  # noqa: F401


def _run_external_runner_command(
    python_executable: Path,
    args: list[str],
) -> dict[str, Any]:
    if not python_executable.exists():
        raise FileNotFoundError(f"找不到 CosyVoice Python：{python_executable}")
    if not COSYVOICE_EXTERNAL_RUNNER.exists():
        raise FileNotFoundError(f"找不到 CosyVoice runner：{COSYVOICE_EXTERNAL_RUNNER}")

    completed = subprocess.run(
        [str(python_executable), "-X", "utf8", str(COSYVOICE_EXTERNAL_RUNNER), *args],
        capture_output=True,
        check=False,
        cwd=str(PROJECT_ROOT),
        encoding="utf-8",
        errors="replace",
        text=True,
    )
    payload = _extract_json_payload(completed.stdout)
    if completed.returncode != 0:
        if payload and payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        detail = completed.stderr.strip() or completed.stdout.strip()
        if not detail:
            detail = f"CosyVoice runner 結束碼 {completed.returncode}"
        raise RuntimeError(detail)
    if payload is None:
        raise RuntimeError("CosyVoice runner 未回傳可解析的 JSON 結果。")
    if payload.get("ok") is False:
        raise RuntimeError(str(payload.get("error") or "CosyVoice runner 執行失敗。"))
    return payload


def _probe_external_runtime(python_executable: Path) -> tuple[str, str | None]:
    try:
        payload = _run_external_runner_command(python_executable, ["--probe"])
    except Exception as exc:  # noqa: BLE001
        return "cpu", str(exc)
    return str(payload.get("device") or "cpu"), None


def _probe_in_process_runtime(prefer_gpu: bool = True) -> tuple[str, str | None]:
    device = "cpu"
    if prefer_gpu:
        try:
            import torch
        except Exception:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        _import_cosyvoice_runtime_modules()
    except Exception as exc:  # noqa: BLE001
        return device, _format_runtime_import_error(exc)
    return device, None


class CosyVoiceDependencyError(ProviderDependencyError):
    """Raised when the optional CosyVoice runtime or assets are unavailable."""


@dataclass(slots=True)
class CosyVoiceRuntimeStatus:
    model_dir: Path
    model_name: str
    model_dir_exists: bool
    import_available: bool
    device: str
    runtime_backend: str
    python_executable: Path | None = None
    error: str | None = None
    install_hint: str | None = None


@dataclass(slots=True)
class _RuntimeContext:
    model_dir: Path
    model_name: str
    device: str
    backend: str
    python_executable: Path | None = None


class CosyVoiceVoiceConversionProvider(VoiceConversionProvider):
    provider_name = COSYVOICE_PROVIDER_KEY

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_COSYVOICE_MODEL_DIR,
        runtime_python: Path | str | None = DEFAULT_COSYVOICE_PYTHON,
        prefer_gpu: bool = True,
        enable_input_preprocessing: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.runtime_python = _normalize_optional_path(runtime_python)
        self.prefer_gpu = prefer_gpu
        self.enable_input_preprocessing = enable_input_preprocessing
        self._model = None
        self._runtime: _RuntimeContext | None = None

    def convert(
        self,
        request: ConversionRequest,
        on_progress: ProgressCallback | None = None,
    ) -> ConversionResult:
        request.output_audio_path.parent.mkdir(parents=True, exist_ok=True)

        if on_progress:
            on_progress(5, "初始化 CosyVoice VC...")

        runtime = self._load_runtime(on_progress=on_progress)
        details: dict[str, str] = {
            "model_name": runtime.model_name,
            "device": runtime.device,
            "cosyvoice_model_dir": str(runtime.model_dir),
            "cosyvoice_runtime": runtime.backend,
        }
        if runtime.python_executable is not None:
            details["cosyvoice_python"] = str(runtime.python_executable)

        with tempfile.TemporaryDirectory(prefix="voice_mimic_cosyvoice_") as tmp_dir_name:
            source_audio_path = request.source_audio_path
            reference_audio_path = request.reference_audio_path

            if self.enable_input_preprocessing:
                if on_progress:
                    on_progress(40, "整理 CosyVoice 輸入音訊...")
                tmp_dir = Path(tmp_dir_name)
                source_audio_path = self._prepare_input_audio(
                    input_path=request.source_audio_path,
                    output_path=tmp_dir / "source.wav",
                )
                reference_audio_path = self._prepare_input_audio(
                    input_path=request.reference_audio_path,
                    output_path=tmp_dir / "reference.wav",
                )

            if on_progress:
                on_progress(72, "執行 CosyVoice 轉換...")

            if runtime.backend == COSYVOICE_EXTERNAL_PYTHON_BACKEND:
                render_details = self._run_external_conversion(
                    source_audio_path=source_audio_path,
                    reference_audio_path=reference_audio_path,
                    output_audio_path=request.output_audio_path,
                    python_executable=runtime.python_executable,
                )
            else:
                render_details = self._run_in_process_conversion(
                    source_audio_path=source_audio_path,
                    reference_audio_path=reference_audio_path,
                    output_audio_path=request.output_audio_path,
                )

        details["cosyvoice_chunk_count"] = str(render_details["chunk_count"])
        details["output_sample_rate"] = str(render_details["sample_rate"])

        if on_progress:
            on_progress(100, "完成")

        return ConversionResult(
            success=True,
            output_audio_path=request.output_audio_path,
            provider_name=self.provider_name,
            message="已完成 CosyVoice VC（audio-to-audio voice conversion）。",
            details=details,
        )

    def _load_runtime(self, on_progress: ProgressCallback | None = None) -> _RuntimeContext:
        if self._runtime is not None and (
            self._runtime.backend == COSYVOICE_EXTERNAL_PYTHON_BACKEND or self._model is not None
        ):
            return self._runtime

        runtime = self._resolve_runtime()
        if not self.model_dir.exists():
            raise CosyVoiceDependencyError(
                f"找不到 CosyVoice 模型目錄：{self.model_dir}",
                install_hint=(
                    f"請先下載官方 {COSYVOICE_MODEL_NAME} 權重到 `{self.model_dir}`，"
                    "或設定環境變數 `COSYVOICE_MODEL_DIR`。"
                ),
            )

        if runtime.backend == COSYVOICE_EXTERNAL_PYTHON_BACKEND:
            self._runtime = runtime
            return runtime

        if self._model is not None:
            self._runtime = runtime
            return runtime

        auto_model = self._import_auto_model()
        if on_progress:
            on_progress(20, f"載入 CosyVoice 模型 {self.model_dir.name}（偏好 {runtime.device}）...")

        try:
            self._model = auto_model(model_dir=str(self.model_dir))
        except Exception as exc:  # noqa: BLE001
            error_detail = _format_runtime_import_error(exc)
            if isinstance(exc, (ImportError, ModuleNotFoundError)) or "ModuleNotFoundError" in str(exc):
                raise CosyVoiceDependencyError(
                    f"CosyVoice 模型載入失敗：{error_detail}",
                    install_hint=self._build_runtime_install_hint(detail=error_detail),
                ) from exc
            raise RuntimeError(
                f"CosyVoice 模型載入失敗: {exc}\n"
                "提示: 請確認 CosyVoice 依賴與預訓練模型已正確安裝。"
            ) from exc

        self._runtime = _RuntimeContext(
            model_dir=self.model_dir,
            model_name=COSYVOICE_MODEL_NAME,
            device=runtime.device,
            backend=COSYVOICE_IN_PROCESS_BACKEND,
            python_executable=None,
        )
        return self._runtime

    def _load_model(self, on_progress: ProgressCallback | None = None):
        runtime = self._load_runtime(on_progress=on_progress)
        return self._model, runtime

    def _resolve_runtime(self) -> _RuntimeContext:
        if self._runtime is not None:
            return self._runtime

        in_process_device, in_process_error = _probe_in_process_runtime(prefer_gpu=self.prefer_gpu)
        if in_process_error is None:
            self._runtime = _RuntimeContext(
                model_dir=self.model_dir,
                model_name=COSYVOICE_MODEL_NAME,
                device=in_process_device,
                backend=COSYVOICE_IN_PROCESS_BACKEND,
                python_executable=None,
            )
            return self._runtime

        if self.runtime_python is not None:
            device, error = _probe_external_runtime(self.runtime_python)
            if error is None:
                self._runtime = _RuntimeContext(
                    model_dir=self.model_dir,
                    model_name=COSYVOICE_MODEL_NAME,
                    device=device,
                    backend=COSYVOICE_EXTERNAL_PYTHON_BACKEND,
                    python_executable=self.runtime_python,
                )
                return self._runtime

            detail = f"目前 app 環境（{sys.executable}）: {in_process_error}\n外部 Python: {error}"
            raise CosyVoiceDependencyError(
                "目前 app 的 uv 環境與外部 CosyVoice Python 都尚未就緒。",
                install_hint=self._build_runtime_install_hint(
                    python_executable=self.runtime_python,
                    detail=detail,
                ),
            )

        raise CosyVoiceDependencyError(
            "找不到 CosyVoice Python runtime。",
            install_hint=self._build_runtime_install_hint(
                detail=f"目前 app 環境（{sys.executable}）: {in_process_error}"
            ),
        )

    def _import_auto_model(self):
        try:
            from cosyvoice.cli.cosyvoice import AutoModel
        except Exception as exc:  # noqa: BLE001
            raise CosyVoiceDependencyError(
                "找不到 CosyVoice Python runtime。",
                install_hint=self._build_runtime_install_hint(detail=str(exc)),
            ) from exc
        return AutoModel

    def _build_runtime_install_hint(
        self,
        python_executable: Path | None = None,
        detail: str | None = None,
    ) -> str:
        lines = [
            f"目前 app 使用的 Python：`{sys.executable}`",
            "若你要沿用目前的 uv/.venv 環境，請先重新執行 `uv sync --extra dev --extra neural`。",
            "這個專案目前會隨 `neural` extra 補上 CosyVoice 常見缺漏的 `diffusers==0.29.0`。",
            "若仍有缺件，請對照 `vendor/CosyVoice/requirements.txt` 補齊，並確認 `cosyvoice.cli.cosyvoice.AutoModel` 可匯入。",
            "若你不想安裝在主環境，再另外把外部環境的 `python.exe` 路徑設到 `COSYVOICE_PYTHON`。",
            f"模型權重請放在 `{self.model_dir}`，或設定 `COSYVOICE_MODEL_DIR`。",
        ]
        if python_executable is not None:
            lines.insert(1, f"目前設定的 `COSYVOICE_PYTHON`：`{python_executable}`")
            lines.insert(2, "若你現在就是要使用 uv/.venv，請先清掉 `COSYVOICE_PYTHON` 再重新啟動 App。")
        if detail:
            lines.append(f"診斷訊息：{detail}")
        return "\n".join(lines)

    def _preferred_device(self) -> str:
        if not self.prefer_gpu:
            return "cpu"
        try:
            import torch
        except Exception:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _prepare_input_audio(self, input_path: Path, output_path: Path) -> Path:
        waveform, sample_rate = self._read_mono_audio(input_path)
        sf.write(str(output_path), waveform, sample_rate)
        return output_path

    def _read_mono_audio(self, audio_path: Path) -> tuple[np.ndarray, int]:
        waveform, sample_rate = sf.read(str(audio_path), always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        return waveform.reshape(-1), int(sample_rate)

    def _chunk_to_waveform(self, speech) -> np.ndarray:
        if speech is None:
            return np.zeros(0, dtype=np.float32)
        if hasattr(speech, "detach"):
            speech = speech.detach()
        if hasattr(speech, "cpu"):
            speech = speech.cpu()
        if hasattr(speech, "numpy"):
            speech = speech.numpy()
        waveform = np.asarray(speech, dtype=np.float32)
        return waveform.reshape(-1)

    def _safe_normalize(self, waveform: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak <= 1e-8 or peak <= 0.98:
            return waveform.astype(np.float32, copy=False)
        return (waveform / peak * 0.98).astype(np.float32, copy=False)

    def _run_in_process_conversion(
        self,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
    ) -> dict[str, int]:
        cosyvoice = self._model
        if cosyvoice is None:
            raise RuntimeError("CosyVoice 模型尚未載入。")

        chunks: list[np.ndarray] = []
        try:
            for chunk in cosyvoice.inference_vc(
                str(source_audio_path),
                str(reference_audio_path),
                stream=False,
            ):
                waveform = self._chunk_to_waveform(chunk.get("tts_speech"))
                if waveform.size > 0:
                    chunks.append(waveform)
        except TypeError:
            # Older builds may not support the stream argument.
            for chunk in cosyvoice.inference_vc(
                str(source_audio_path),
                str(reference_audio_path),
            ):
                waveform = self._chunk_to_waveform(chunk.get("tts_speech"))
                if waveform.size > 0:
                    chunks.append(waveform)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"CosyVoice VC 推論失敗: {exc}") from exc

        if not chunks:
            raise RuntimeError("CosyVoice VC 未回傳任何音訊片段。")

        output_waveform = np.concatenate(chunks).astype(np.float32, copy=False)
        output_waveform = self._safe_normalize(output_waveform)
        sample_rate = int(getattr(cosyvoice, "sample_rate", 22050))
        sf.write(str(output_audio_path), output_waveform, sample_rate)
        return {
            "chunk_count": len(chunks),
            "sample_rate": sample_rate,
        }

    def _run_external_conversion(
        self,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
        python_executable: Path | None,
    ) -> dict[str, int]:
        if python_executable is None:
            raise RuntimeError("CosyVoice 外部 Python runtime 尚未設定。")

        payload = _run_external_runner_command(
            python_executable,
            [
                "--convert",
                "--model-dir",
                str(self.model_dir.resolve()),
                "--source",
                str(source_audio_path.resolve()),
                "--reference",
                str(reference_audio_path.resolve()),
                "--output",
                str(output_audio_path.resolve()),
            ],
        )
        if not output_audio_path.exists():
            raise RuntimeError("CosyVoice 外部 runtime 未產出輸出音檔。")
        return {
            "chunk_count": int(payload.get("chunk_count", 0)),
            "sample_rate": int(payload.get("sample_rate", 22050)),
        }


def get_cosyvoice_runtime_status(
    model_dir: Path | str = DEFAULT_COSYVOICE_MODEL_DIR,
    prefer_gpu: bool = True,
    runtime_python: Path | str | None = DEFAULT_COSYVOICE_PYTHON,
) -> CosyVoiceRuntimeStatus:
    resolved_model_dir = Path(model_dir)
    resolved_runtime_python = _normalize_optional_path(runtime_python)
    helper_provider = CosyVoiceVoiceConversionProvider(
        model_dir=resolved_model_dir,
        runtime_python=resolved_runtime_python,
        prefer_gpu=prefer_gpu,
    )

    in_process_device, in_process_error = _probe_in_process_runtime(prefer_gpu=prefer_gpu)
    if in_process_error is None:
        return CosyVoiceRuntimeStatus(
            model_dir=resolved_model_dir,
            model_name=COSYVOICE_MODEL_NAME,
            model_dir_exists=resolved_model_dir.exists(),
            import_available=True,
            device=in_process_device,
            runtime_backend=COSYVOICE_IN_PROCESS_BACKEND,
            python_executable=None,
            error=None,
            install_hint=None,
        )

    if resolved_runtime_python is not None:
        device, error = _probe_external_runtime(resolved_runtime_python)
        if error is not None:
            combined_error = (
                f"目前 app 環境（{sys.executable}）缺少 cosyvoice：{in_process_error}"
                f" | 外部 Python 無法使用：{error}"
            )
            if not resolved_model_dir.exists():
                combined_error = f"{combined_error} | 模型目錄不存在：{resolved_model_dir}"
            return CosyVoiceRuntimeStatus(
                model_dir=resolved_model_dir,
                model_name=COSYVOICE_MODEL_NAME,
                model_dir_exists=resolved_model_dir.exists(),
                import_available=False,
                device=device,
                runtime_backend=COSYVOICE_EXTERNAL_PYTHON_BACKEND,
                python_executable=resolved_runtime_python,
                error=combined_error,
                install_hint=helper_provider._build_runtime_install_hint(
                    python_executable=resolved_runtime_python,
                    detail=combined_error,
                ),
            )
        return CosyVoiceRuntimeStatus(
            model_dir=resolved_model_dir,
            model_name=COSYVOICE_MODEL_NAME,
            model_dir_exists=resolved_model_dir.exists(),
            import_available=True,
            device=device,
            runtime_backend=COSYVOICE_EXTERNAL_PYTHON_BACKEND,
            python_executable=resolved_runtime_python,
            error=None,
            install_hint=None,
        )

    error = f"目前 app 環境（{sys.executable}）缺少 cosyvoice：{in_process_error}"
    if not resolved_model_dir.exists():
        error = f"{error} | 模型目錄不存在：{resolved_model_dir}"
    return CosyVoiceRuntimeStatus(
        model_dir=resolved_model_dir,
        model_name=COSYVOICE_MODEL_NAME,
        model_dir_exists=resolved_model_dir.exists(),
        import_available=False,
        device=in_process_device,
        runtime_backend=COSYVOICE_IN_PROCESS_BACKEND,
        python_executable=None,
        error=error,
        install_hint=helper_provider._build_runtime_install_hint(detail=error),
    )
