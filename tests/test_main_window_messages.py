from __future__ import annotations

from pathlib import Path

from voice_mimic_app.services.providers import COSYVOICE_PROVIDER_KEY, MKL_PROVIDER_KEY, get_provider_option
from voice_mimic_app.services.providers.base import ProviderDependencyError
from voice_mimic_app.services.providers.cosyvoice_provider import CosyVoiceRuntimeStatus
from voice_mimic_app.ui.main_window import (
    MainWindow,
    _conversion_overlay_copy,
    _format_cosyvoice_runtime_detail,
    _format_recording_elapsed,
    _format_provider_dependency_detail,
    _summarize_cosyvoice_runtime_status,
    _summarize_failure,
)


def test_summarize_cosyvoice_runtime_status_prefers_short_alert_copy(tmp_path: Path) -> None:
    status = CosyVoiceRuntimeStatus(
        model_dir=tmp_path / "missing-model",
        model_name="CosyVoice-300M",
        model_dir_exists=False,
        import_available=False,
        device="cpu",
        runtime_backend="external_python",
        python_executable=tmp_path / "cosyvoice-python.exe",
        error="目前 app 環境缺少 cosyvoice | 外部 Python 無法使用",
        install_hint="請先安裝",
    )

    summary = _summarize_cosyvoice_runtime_status(status)

    assert summary == (
        "CosyVoice-300M VC 尚未就緒，目前 app 環境與外部 Python runtime 都無法使用。"
        " 模型目錄也尚未找到。"
    )


def test_format_cosyvoice_runtime_detail_keeps_diagnostics_for_log(tmp_path: Path) -> None:
    status = CosyVoiceRuntimeStatus(
        model_dir=tmp_path / "missing-model",
        model_name="CosyVoice-300M",
        model_dir_exists=False,
        import_available=False,
        device="cpu",
        runtime_backend="in_process",
        python_executable=None,
        error="目前 app 環境缺少 cosyvoice：No module named 'cosyvoice'",
        install_hint="請先安裝 cosyvoice",
    )

    detail = _format_cosyvoice_runtime_detail(
        status,
        headline="轉換已取消：CosyVoice-300M VC 尚未就緒。",
    )

    assert detail.startswith("轉換已取消：CosyVoice-300M VC 尚未就緒。")
    assert "目前狀態：目前 app 環境缺少 cosyvoice" in detail
    assert "建議處理：\n請先安裝 cosyvoice" in detail


def test_format_provider_dependency_detail_includes_install_hint() -> None:
    exc = ProviderDependencyError("找不到 CosyVoice Python runtime。", install_hint="請設定 COSYVOICE_PYTHON")

    detail = _format_provider_dependency_detail(exc)

    assert detail == "找不到 CosyVoice Python runtime。\n\n建議處理：\n請設定 COSYVOICE_PYTHON"


def test_summarize_failure_routes_users_to_log() -> None:
    summary = _summarize_failure("無法切換到 CosyVoice-300M VC。")

    assert summary == "無法切換到 CosyVoice-300M VC。\n\n詳細原因已寫入執行記錄。"


def test_audio_filter_locks_file_picker_to_wav() -> None:
    window = MainWindow.__new__(MainWindow)

    assert window._audio_filter() == "WAV Files (*.wav)"


def test_format_recording_elapsed_uses_mm_ss() -> None:
    assert _format_recording_elapsed(0.0) == "00:00"
    assert _format_recording_elapsed(9.9) == "00:09"
    assert _format_recording_elapsed(125.0) == "02:05"


def test_conversion_overlay_copy_reassures_during_long_running_inference() -> None:
    option = get_provider_option(COSYVOICE_PROVIDER_KEY)

    title, detail, hint = _conversion_overlay_copy(option, 72, "執行 CosyVoice 轉換...")

    assert "轉換聲線" in title
    assert "最久的一段" in detail
    assert "執行記錄" in hint


def test_conversion_overlay_copy_starts_with_preflight_copy() -> None:
    option = get_provider_option(MKL_PROVIDER_KEY)

    title, detail, hint = _conversion_overlay_copy(option, 0, "準備轉換...")

    assert title == "正在準備轉換"
    assert "來源、參考音檔與模型設定" in detail
    assert "正常處理" in hint
