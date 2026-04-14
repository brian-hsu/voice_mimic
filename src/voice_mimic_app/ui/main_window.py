from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QSignalBlocker, QRectF, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from voice_mimic_app.config.settings import OUTPUTS_DIR, RECORDINGS_DIR, REFERENCES_DIR
from voice_mimic_app.core.validation import AudioValidationError, validate_reference_audio
from voice_mimic_app.services.conversion_service import ConversionService
from voice_mimic_app.services.providers import (
    COSYVOICE_PROVIDER_KEY,
    DEFAULT_PROVIDER_OPTION_KEY,
    MKL_PROVIDER_KEY,
    ProviderDependencyError,
    ProviderOption,
    ProviderSelectionState,
    VoiceConversionProvider,
    build_provider_selection_state,
    get_cosyvoice_runtime_status,
    get_default_provider_option,
    get_provider_option,
    list_provider_options,
)
from voice_mimic_app.services.recording_service import RecordingService


def _format_message_sections(headline: str, *sections: str | None) -> str:
    parts = [headline]
    parts.extend(section for section in sections if section)
    return "\n\n".join(parts)


def _summarize_cosyvoice_runtime_status(status) -> str:
    if status.python_executable is not None and not status.import_available:
        summary = "CosyVoice-300M VC 尚未就緒，目前 app 環境與外部 Python runtime 都無法使用。"
    elif not status.import_available:
        summary = "CosyVoice-300M VC 尚未就緒，目前 app 環境缺少 cosyvoice runtime。"
    else:
        summary = "CosyVoice-300M VC 尚未就緒。"

    if not status.model_dir_exists:
        summary += " 模型目錄也尚未找到。"
    return summary


def _format_cosyvoice_runtime_detail(status, headline: str) -> str:
    return _format_message_sections(
        headline,
        f"目前狀態：{status.error}" if status.error else None,
        f"建議處理：\n{status.install_hint}" if status.install_hint else None,
    )


def _format_provider_dependency_detail(exc: ProviderDependencyError) -> str:
    return _format_message_sections(
        str(exc),
        f"建議處理：\n{exc.install_hint}" if exc.install_hint else None,
    )


def _summarize_failure(summary: str) -> str:
    return f"{summary}\n\n詳細原因已寫入執行記錄。"


def _format_recording_elapsed(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


def _conversion_overlay_copy(option: ProviderOption, progress_value: int, status: str) -> tuple[str, str, str]:
    provider_label = option.label.replace("（預設）", "").strip()
    normalized_status = status.strip()

    if "準備" in normalized_status or "驗證" in normalized_status or progress_value <= 5:
        return (
            "正在準備轉換",
            "先檢查來源、參考音檔與模型設定，避免跑到一半才發現條件不完整。",
            "這個遮罩會維持動態更新，代表程式仍在正常處理。",
        )

    if "初始化" in normalized_status or "載入" in normalized_status or progress_value < 40:
        return (
            f"正在載入 {provider_label}",
            f"{provider_label} 的執行環境與模型正在暖機中，通常需要幾秒到十幾秒。",
            "完成後會自動切到下一階段，不需要重按按鈕。",
        )

    if "執行" in normalized_status or "推論" in normalized_status or "轉換" in normalized_status or progress_value < 85:
        return (
            f"{provider_label} 正在轉換聲線",
            "這通常是最久的一段；只要遮罩還在動、執行記錄持續更新，就代表不是當機。",
            "你可以同時看右下角的執行記錄確認目前進度。",
        )

    return (
        "正在整理輸出檔案",
        "最後會把音訊寫成 WAV，並整理模型資訊與執行摘要。",
        "完成後會自動跳出結果提示。",
    )


class ProviderLoadThread(QThread):
    completed = Signal(int, str, object, str)
    failed = Signal(int, str, str)

    def __init__(
        self,
        request_id: int,
        option: ProviderOption,
        state: ProviderSelectionState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.request_id = request_id
        self.option = option
        self.state = state

    def run(self) -> None:
        try:
            provider = self.option.build_provider(self.state)
            runtime_text = self.option.build_runtime_text(self.state)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self.request_id, self.option.key, str(exc))
            return
        self.completed.emit(self.request_id, self.option.key, provider, runtime_text)


class RecordingLevelWidget(QWidget):
    def __init__(self, parent: QWidget | None = None, bar_count: int = 32) -> None:
        super().__init__(parent)
        self._bar_count = max(12, bar_count)
        self._levels = [0.0] * self._bar_count
        self._is_active = False
        self.setMinimumHeight(112)

    def set_active(self, active: bool) -> None:
        if self._is_active == active:
            return
        self._is_active = active
        self.update()

    def set_levels(self, levels: tuple[float, ...] | list[float]) -> None:
        incoming = [float(level) for level in levels]
        if len(incoming) >= self._bar_count:
            self._levels = incoming[-self._bar_count :]
        else:
            self._levels = ([0.0] * (self._bar_count - len(incoming))) + incoming
        self.update()

    def reset(self) -> None:
        self._levels = [0.0] * self._bar_count
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        frame_rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        frame_color = QColor("#fff7ef") if self._is_active else QColor("#f7efe4")
        border_color = QColor("#e7b98f") if self._is_active else QColor("#ddd4c9")
        painter.setPen(QPen(border_color, 1.2))
        painter.setBrush(frame_color)
        painter.drawRoundedRect(frame_rect, 18.0, 18.0)

        inner_rect = frame_rect.adjusted(16.0, 14.0, -16.0, -14.0)
        baseline_pen = QPen(QColor("#eadfd2"), 1.0)
        painter.setPen(baseline_pen)
        painter.drawLine(inner_rect.left(), inner_rect.center().y(), inner_rect.right(), inner_rect.center().y())

        if inner_rect.width() <= 0 or inner_rect.height() <= 0:
            return

        bar_gap = 4.0
        total_gap = bar_gap * (self._bar_count - 1)
        bar_width = max(3.0, (inner_rect.width() - total_gap) / self._bar_count)
        min_height = 8.0 if self._is_active else 5.0
        max_height = inner_rect.height() - 4.0

        for index, level in enumerate(self._levels):
            normalized = max(0.04, min(1.0, float(level)))
            bar_height = min_height + (max_height - min_height) * normalized
            x = inner_rect.left() + index * (bar_width + bar_gap)
            y = inner_rect.center().y() - (bar_height / 2.0)
            bar_rect = QRectF(x, y, bar_width, bar_height)

            if self._is_active:
                if normalized > 0.7:
                    bar_color = QColor("#c2410c")
                elif normalized > 0.35:
                    bar_color = QColor("#d97706")
                else:
                    bar_color = QColor("#0f766e")
            else:
                bar_color = QColor("#c8c0b6")

            painter.setPen(Qt.NoPen)
            painter.setBrush(bar_color)
            painter.drawRoundedRect(bar_rect, 2.5, 2.5)


class LoadingOverlay(QFrame):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("OverlayBackdrop")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.hide()

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(24, 24, 24, 24)
        root_layout.setAlignment(Qt.AlignCenter)

        card = QFrame()
        card.setObjectName("OverlayCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(28, 24, 28, 24)
        card_layout.setSpacing(12)

        self.eyebrow_label = QLabel("背景處理中")
        self.eyebrow_label.setObjectName("OverlayEyebrow")
        self.title_label = QLabel("正在處理")
        self.title_label.setObjectName("OverlayTitle")
        self.detail_label = QLabel("請稍候...")
        self.detail_label.setObjectName("OverlayDetail")
        self.detail_label.setWordWrap(True)
        self.hint_label = QLabel("完成後會自動跳出提示。")
        self.hint_label.setObjectName("OverlayHint")
        self.hint_label.setWordWrap(True)

        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedWidth(220)

        card_layout.addWidget(self.eyebrow_label)
        card_layout.addWidget(self.title_label)
        card_layout.addWidget(self.detail_label)
        card_layout.addWidget(self.busy_bar, alignment=Qt.AlignLeft)
        card_layout.addWidget(self.hint_label)
        root_layout.addWidget(card)

    def show_message(self, title: str, detail: str, hint: str = "完成後會自動跳出提示。") -> None:
        self.title_label.setText(title)
        self.detail_label.setText(detail)
        self.hint_label.setText(hint)
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()


class ConversionThread(QThread):
    progress_changed = Signal(int, str)
    completed = Signal(int, object)
    failed = Signal(int, object)

    def __init__(
        self,
        request_id: int,
        service: ConversionService,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.request_id = request_id
        self.service = service
        self.source_audio_path = source_audio_path
        self.reference_audio_path = reference_audio_path
        self.output_audio_path = output_audio_path

    def run(self) -> None:
        try:
            result = self.service.convert(
                source_audio_path=self.source_audio_path,
                reference_audio_path=self.reference_audio_path,
                output_audio_path=self.output_audio_path,
                on_progress=self._emit_progress,
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self.request_id, exc)
            return
        self.completed.emit(self.request_id, result)

    def _emit_progress(self, value: int, status: str) -> None:
        self.progress_changed.emit(value, status)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Voice Mimic MVP")
        self.resize(1120, 760)
        self.setMinimumSize(980, 700)

        default_option = get_default_provider_option()
        default_state = build_provider_selection_state(
            default_option,
            reference_seconds=default_option.default_reference_seconds,
            timbre_closeness_ratio=0.60,
            clarity_amount=0.0,
        )

        self.recording_service = RecordingService(sample_rate=44100, channels=1)
        self.conversion_service = ConversionService(provider=default_option.build_provider(default_state))
        self._active_provider_option_key = DEFAULT_PROVIDER_OPTION_KEY
        self._provider_switch_request_id = 0
        self._provider_switch_thread: ProviderLoadThread | None = None
        self._is_switching_provider = False
        self._conversion_request_id = 0
        self._conversion_thread: ConversionThread | None = None
        self._is_converting = False
        self._recording_started_at: float | None = None

        self.source_audio_path: Path | None = None
        self.reference_audio_path: Path | None = None
        self.output_dir: Path = OUTPUTS_DIR

        self.source_path_input = QLineEdit()
        self.reference_path_input = QLineEdit()
        self.output_dir_input = QLineEdit(str(self.output_dir))
        self.model_select = QComboBox()
        self.reference_seconds_input = QDoubleSpinBox()
        self.timbre_closeness_slider = QSlider(Qt.Horizontal)
        self.timbre_closeness_value_label = QLabel()
        self.timbre_closeness_hint_label = QLabel()
        self.clarity_slider = QSlider(Qt.Horizontal)
        self.clarity_value_label = QLabel()
        self.clarity_hint_label = QLabel()
        self.runtime_label = QLabel()
        self.progress_bar = QProgressBar()
        self.status_label = QLabel("等待操作")
        self.log_output = QPlainTextEdit()
        self.convert_button = QPushButton("開始轉換")
        self.record_toggle_button = QPushButton("開始錄音")
        self.choose_source_button = QPushButton("選擇音檔")
        self.choose_reference_button = QPushButton("選擇參考音檔")
        self.choose_output_dir_button = QPushButton("選擇資料夾")
        self.active_model_badge = QLabel()
        self.runtime_badge = QLabel()
        self.selection_summary_label = QLabel()
        self.quick_tip_label = QLabel()
        self.recording_status_badge = QLabel()
        self.recording_elapsed_label = QLabel()
        self.recording_device_label = QLabel()
        self.recording_caption_label = QLabel()
        self.recording_level_widget = RecordingLevelWidget()
        self.overlay: LoadingOverlay | None = None
        self._interactive_widgets: list[QWidget] = []
        self._recording_ui_timer = QTimer(self)
        self._recording_ui_timer.setInterval(80)
        self._recording_ui_timer.timeout.connect(self._refresh_recording_monitor)

        self._build_ui()
        self._apply_styles()
        self._sync_recording_monitor_idle()
        runtime_text = default_option.build_runtime_text(default_state)
        self._apply_provider_selection(
            option=default_option,
            state=default_state,
            provider=self.conversion_service.provider,
            runtime_text=runtime_text,
            log_change=False,
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(20, 20, 20, 20)
        root_layout.setSpacing(16)

        hero_card = QFrame()
        hero_card.setObjectName("HeroCard")
        hero_layout = QHBoxLayout(hero_card)
        hero_layout.setContentsMargins(24, 22, 24, 22)
        hero_layout.setSpacing(16)

        hero_text_layout = QVBoxLayout()
        hero_text_layout.setSpacing(6)
        hero_title = QLabel("Voice Mimic MVP")
        hero_title.setObjectName("HeroTitle")
        hero_subtitle = QLabel(
            "Windows 本機離線聲線轉換工具。預設用 MKL-VC，必要時可切到 CosyVoice-300M VC。"
        )
        hero_subtitle.setObjectName("HeroSubtitle")
        hero_subtitle.setWordWrap(True)
        hero_text_layout.addWidget(hero_title)
        hero_text_layout.addWidget(hero_subtitle)

        hero_badges_layout = QVBoxLayout()
        hero_badges_layout.setSpacing(10)
        self.active_model_badge.setObjectName("PrimaryBadge")
        self.runtime_badge.setObjectName("SecondaryBadge")
        hero_badges_layout.addWidget(self.active_model_badge, alignment=Qt.AlignRight)
        hero_badges_layout.addWidget(self.runtime_badge, alignment=Qt.AlignRight)
        hero_badges_layout.addStretch(1)

        hero_layout.addLayout(hero_text_layout, stretch=1)
        hero_layout.addLayout(hero_badges_layout)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(16)

        left_column = QVBoxLayout()
        left_column.setSpacing(16)
        right_column = QVBoxLayout()
        right_column.setSpacing(16)

        source_group = QGroupBox("1) 來源音訊")
        source_layout = QVBoxLayout(source_group)
        self.source_path_input.setReadOnly(True)
        self.source_path_input.setPlaceholderText("選擇音檔或直接錄音")
        source_layout.addWidget(self.source_path_input)
        source_hint = QLabel("來源音建議連續說話、少長停頓，背景音越少越好。")
        source_hint.setObjectName("MutedNote")
        source_hint.setWordWrap(True)
        source_layout.addWidget(source_hint)
        source_buttons = QHBoxLayout()
        self.choose_source_button.clicked.connect(self._choose_source_audio)
        self.record_toggle_button.clicked.connect(self._toggle_recording)
        self.record_toggle_button.setObjectName("RecordButton")
        source_buttons.addWidget(self.choose_source_button)
        source_buttons.addWidget(self.record_toggle_button)
        source_layout.addLayout(source_buttons)

        recording_monitor = QFrame()
        recording_monitor.setObjectName("RecordingMonitorCard")
        recording_monitor_layout = QVBoxLayout(recording_monitor)
        recording_monitor_layout.setContentsMargins(16, 16, 16, 16)
        recording_monitor_layout.setSpacing(10)

        recording_monitor_header = QHBoxLayout()
        recording_monitor_header.setSpacing(12)
        self.recording_status_badge.setObjectName("RecordingBadge")
        self.recording_elapsed_label.setObjectName("RecordingTimer")
        recording_monitor_header.addWidget(self.recording_status_badge, alignment=Qt.AlignLeft)
        recording_monitor_header.addStretch(1)
        recording_monitor_header.addWidget(self.recording_elapsed_label, alignment=Qt.AlignRight)

        self.recording_device_label.setObjectName("RecordingDeviceLabel")
        self.recording_device_label.setWordWrap(True)
        self.recording_caption_label.setObjectName("MutedNote")
        self.recording_caption_label.setWordWrap(True)

        recording_monitor_layout.addLayout(recording_monitor_header)
        recording_monitor_layout.addWidget(self.recording_device_label)
        recording_monitor_layout.addWidget(self.recording_level_widget)
        recording_monitor_layout.addWidget(self.recording_caption_label)
        source_layout.addWidget(recording_monitor)

        reference_group = QGroupBox("2) 參考音訊")
        reference_layout = QVBoxLayout(reference_group)
        self.reference_path_input.setReadOnly(True)
        self.reference_path_input.setPlaceholderText("請選擇已授權的參考音")
        reference_layout.addWidget(self.reference_path_input)
        reference_hint = QLabel("建議單人、乾淨、低噪音，長度約 15 秒，可接受 5 到 30 秒。")
        reference_hint.setObjectName("MutedNote")
        reference_hint.setWordWrap(True)
        reference_layout.addWidget(reference_hint)
        self.choose_reference_button.clicked.connect(self._choose_reference_audio)
        reference_layout.addWidget(self.choose_reference_button)

        output_group = QGroupBox("3) 輸出位置")
        output_layout = QVBoxLayout(output_group)
        self.output_dir_input.setReadOnly(True)
        output_layout.addWidget(self.output_dir_input)
        output_hint = QLabel("轉換結果會輸出到這個資料夾。")
        output_hint.setObjectName("MutedNote")
        output_layout.addWidget(output_hint)
        self.choose_output_dir_button.clicked.connect(self._choose_output_dir)
        output_layout.addWidget(self.choose_output_dir_button)

        settings_group = QGroupBox("4) 模型設定")
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setSpacing(14)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("模型"))
        self._populate_model_options()
        self.model_select.currentIndexChanged.connect(self._on_model_selection_changed)
        model_row.addWidget(self.model_select)
        settings_layout.addLayout(model_row)

        reference_seconds_row = QHBoxLayout()
        reference_seconds_row.addWidget(QLabel("參考條件秒數"))
        self.reference_seconds_input.setRange(3.0, 12.0)
        self.reference_seconds_input.setSingleStep(1.0)
        self.reference_seconds_input.setDecimals(1)
        self.reference_seconds_input.setValue(8.0)
        self.reference_seconds_input.valueChanged.connect(self._on_provider_settings_changed)
        reference_seconds_row.addWidget(self.reference_seconds_input)
        settings_layout.addLayout(reference_seconds_row)

        timbre_row = QHBoxLayout()
        timbre_row.addWidget(QLabel("音色貼近度"))
        self.timbre_closeness_slider.setRange(0, 150)
        self.timbre_closeness_slider.setSingleStep(5)
        self.timbre_closeness_slider.setPageStep(10)
        self.timbre_closeness_slider.setValue(60)
        self.timbre_closeness_slider.valueChanged.connect(self._on_provider_settings_changed)
        timbre_row.addWidget(self.timbre_closeness_slider)
        timbre_row.addWidget(self.timbre_closeness_value_label)
        settings_layout.addLayout(timbre_row)

        self.timbre_closeness_hint_label.setWordWrap(True)
        self.timbre_closeness_hint_label.setObjectName("MutedNote")
        settings_layout.addWidget(self.timbre_closeness_hint_label)

        clarity_row = QHBoxLayout()
        clarity_row.addWidget(QLabel("清晰度"))
        self.clarity_slider.setRange(0, 100)
        self.clarity_slider.setSingleStep(5)
        self.clarity_slider.setPageStep(10)
        self.clarity_slider.setValue(50)
        self.clarity_slider.valueChanged.connect(self._on_provider_settings_changed)
        clarity_row.addWidget(self.clarity_slider)
        clarity_row.addWidget(self.clarity_value_label)
        settings_layout.addLayout(clarity_row)

        self.clarity_hint_label.setWordWrap(True)
        self.clarity_hint_label.setObjectName("MutedNote")
        settings_layout.addWidget(self.clarity_hint_label)

        self.selection_summary_label.setObjectName("SummaryNote")
        self.selection_summary_label.setWordWrap(True)
        settings_layout.addWidget(self.selection_summary_label)

        self.runtime_label.setWordWrap(True)
        self.runtime_label.setObjectName("RuntimeLabel")
        settings_layout.addWidget(self.runtime_label)

        settings_scroll = QScrollArea()
        settings_scroll.setObjectName("SettingsScroll")
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.NoFrame)
        settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        settings_scroll.setWidget(settings_group)

        status_card = QFrame()
        status_card.setObjectName("StatusCard")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(20, 18, 20, 18)
        status_layout.setSpacing(12)
        status_title = QLabel("5) 執行狀態")
        status_title.setObjectName("SectionTitle")
        self.status_label.setObjectName("StatusLabel")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.quick_tip_label.setObjectName("MutedNote")
        self.quick_tip_label.setWordWrap(True)
        self.quick_tip_label.setText(self._default_quick_tip_text())
        self.convert_button.clicked.connect(self._run_conversion)
        self.convert_button.setObjectName("PrimaryButton")
        status_layout.addWidget(status_title)
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.progress_bar)
        status_layout.addWidget(self.quick_tip_label)
        status_layout.addWidget(self.convert_button)

        log_group = QGroupBox("6) 執行記錄")
        log_layout = QVBoxLayout(log_group)
        self.log_output.setReadOnly(True)
        self.log_output.setMinimumHeight(140)
        log_layout.addWidget(self.log_output)

        left_column.addWidget(source_group)
        left_column.addWidget(reference_group)
        left_column.addWidget(output_group)
        left_column.addStretch(1)

        right_column.addWidget(settings_scroll, stretch=5)
        right_column.addWidget(status_card, stretch=3)
        right_column.addWidget(log_group, stretch=2)

        content_layout.addLayout(left_column, stretch=5)
        content_layout.addLayout(right_column, stretch=6)

        root_layout.addWidget(hero_card)
        root_layout.addLayout(content_layout, stretch=1)

        self.overlay = LoadingOverlay(root)
        self.overlay.setGeometry(root.rect())

        self._interactive_widgets = [
            self.choose_source_button,
            self.record_toggle_button,
            self.choose_reference_button,
            self.choose_output_dir_button,
            self.model_select,
            self.reference_seconds_input,
            self.timbre_closeness_slider,
            self.clarity_slider,
            self.convert_button,
        ]

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget#RootWidget {
                background: #f5f1eb;
                color: #20303d;
                font-size: 13px;
            }
            QScrollArea#SettingsScroll {
                background: transparent;
                border: none;
            }
            QScrollArea#SettingsScroll > QWidget > QWidget {
                background: transparent;
            }
            QFrame#HeroCard,
            QFrame#StatusCard,
            QFrame#RecordingMonitorCard,
            QGroupBox {
                background: #fffdfa;
                border: 1px solid #ddd4c9;
                border-radius: 18px;
            }
            QFrame#RecordingMonitorCard {
                background: #fcf6ef;
                border: 1px solid #e5d7c7;
            }
            QGroupBox {
                margin-top: 14px;
                padding: 18px 16px 16px 16px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 6px;
                color: #7b5f45;
            }
            QLabel#HeroTitle {
                font-size: 28px;
                font-weight: 700;
                color: #1e293b;
            }
            QLabel#HeroSubtitle {
                color: #5f6b76;
                font-size: 14px;
            }
            QLabel#PrimaryBadge,
            QLabel#SecondaryBadge {
                padding: 7px 12px;
                border-radius: 999px;
                font-weight: 700;
            }
            QLabel#PrimaryBadge {
                background: #e6f6f4;
                color: #0f766e;
            }
            QLabel#SecondaryBadge {
                background: #ecfdf5;
                color: #047857;
            }
            QLabel#SectionTitle {
                font-size: 15px;
                font-weight: 700;
                color: #243746;
            }
            QLabel#StatusLabel {
                font-size: 20px;
                font-weight: 700;
                color: #0f172a;
            }
            QLabel#MutedNote,
            QLabel#SummaryNote,
            QLabel#RuntimeLabel {
                color: #66717b;
            }
            QLabel#RecordingBadge {
                padding: 5px 12px;
                border-radius: 999px;
                font-weight: 700;
                background: #efe7dc;
                color: #7b5f45;
            }
            QLabel#RecordingTimer {
                font-size: 24px;
                font-weight: 700;
                color: #1e293b;
            }
            QLabel#RecordingDeviceLabel {
                color: #5f6b76;
                font-size: 12px;
            }
            QLineEdit,
            QPlainTextEdit,
            QComboBox,
            QDoubleSpinBox {
                background: #ffffff;
                border: 1px solid #d6d0c7;
                border-radius: 12px;
                padding: 9px 10px;
                selection-background-color: #0f766e;
            }
            QLineEdit[readOnly="true"] {
                background: #f8f4ee;
                color: #41505c;
            }
            QComboBox::drop-down {
                border: none;
                width: 26px;
            }
            QComboBox::down-arrow {
                image: none;
            }
            QPushButton {
                background: #efe7dc;
                border: none;
                border-radius: 12px;
                padding: 10px 14px;
                font-weight: 700;
                color: #2d3741;
            }
            QPushButton:hover {
                background: #e5dbcf;
            }
            QPushButton:disabled {
                background: #ddd8d1;
                color: #8b8d92;
            }
            QPushButton#PrimaryButton {
                background: #0f766e;
                color: #ffffff;
                padding: 12px 18px;
            }
            QPushButton#PrimaryButton:hover {
                background: #0b625b;
            }
            QPushButton#RecordButton {
                background: #b45309;
                color: #ffffff;
            }
            QPushButton#RecordButton:hover {
                background: #92400e;
            }
            QSlider::groove:horizontal {
                background: #e4dbd1;
                height: 8px;
                border-radius: 4px;
            }
            QSlider::sub-page:horizontal {
                background: #0f766e;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #fffdfa;
                border: 2px solid #0f766e;
                width: 18px;
                margin: -6px 0;
                border-radius: 9px;
            }
            QSlider:disabled {
                color: #9aa1a9;
            }
            QSlider::groove:horizontal:disabled {
                background: #ddd8d1;
            }
            QSlider::sub-page:horizontal:disabled {
                background: #b8c0c7;
            }
            QSlider::handle:horizontal:disabled {
                background: #f2efea;
                border: 2px solid #b8c0c7;
            }
            QProgressBar {
                background: #ece4d8;
                border: none;
                border-radius: 11px;
                min-height: 18px;
                padding: 2px;
                color: #23313d;
                text-align: center;
            }
            QProgressBar::chunk {
                background: #0f766e;
                border-radius: 9px;
            }
            QFrame#OverlayBackdrop {
                background-color: rgba(28, 37, 48, 168);
                border-radius: 22px;
            }
            QFrame#OverlayCard {
                background: #fffdfa;
                border: 1px solid #e2d8cb;
                border-radius: 20px;
            }
            QLabel#OverlayTitle {
                font-size: 20px;
                font-weight: 700;
                color: #1e293b;
            }
            QLabel#OverlayEyebrow {
                color: #0f766e;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
            }
            QLabel#OverlayDetail {
                color: #5f6b76;
                font-size: 13px;
            }
            QLabel#OverlayHint {
                color: #7b5f45;
                font-size: 12px;
            }
            """
        )

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self.overlay is not None and self.centralWidget() is not None:
            self.overlay.setGeometry(self.centralWidget().rect())

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._conversion_thread is not None and self._conversion_thread.isRunning():
            QMessageBox.information(self, "轉換進行中", "目前仍在轉換中，請等待完成後再關閉視窗。")
            event.ignore()
            return
        if self.recording_service.is_recording:
            QMessageBox.information(self, "錄音進行中", "目前仍在錄音中，請先停止錄音後再關閉視窗。")
            event.ignore()
            return
        if self._provider_switch_thread is not None and self._provider_switch_thread.isRunning():
            self._provider_switch_thread.wait(1000)
        self._recording_ui_timer.stop()
        super().closeEvent(event)

    def _audio_filter(self) -> str:
        return "WAV Files (*.wav)"

    def _append_log(self, text: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_output.appendPlainText(f"[{timestamp}] {text}")

    def _default_quick_tip_text(self) -> str:
        return "開始轉換後會顯示過場遮罩與階段說明；切換到 CosyVoice-300M VC 時也會遮屏檢查 runtime。"

    def _set_recording_badge_style(self, active: bool) -> None:
        if active:
            self.recording_status_badge.setText("REC")
            self.recording_status_badge.setStyleSheet(
                "background: #fee2e2; color: #b91c1c; padding: 5px 12px; border-radius: 999px; font-weight: 700;"
            )
            return

        self.recording_status_badge.setText("待機")
        self.recording_status_badge.setStyleSheet(
            "background: #efe7dc; color: #7b5f45; padding: 5px 12px; border-radius: 999px; font-weight: 700;"
        )

    def _sync_recording_monitor_idle(self) -> None:
        self._set_recording_badge_style(False)
        self.recording_elapsed_label.setText("00:00")
        self.recording_device_label.setText("按下「開始錄音」後，這裡會顯示目前使用的麥克風與收音波動。")
        self.recording_caption_label.setText("建議距離麥克風 10 到 20 公分，音量維持穩定，避免爆音與過長停頓。")
        self.recording_level_widget.set_active(False)
        self.recording_level_widget.reset()

    def _begin_recording_monitor(self) -> None:
        self._recording_started_at = perf_counter()
        self._set_recording_badge_style(True)
        self.recording_elapsed_label.setText("00:00")
        self.recording_device_label.setText(f"收音裝置：{self.recording_service.current_recording_config}")
        self.recording_caption_label.setText("正在即時收音。請保持語速自然，看到 bars 持續跳動就表示麥克風正常工作。")
        self.recording_level_widget.set_active(True)
        self._recording_ui_timer.start()
        self._refresh_recording_monitor()

    def _stop_recording_monitor(self) -> None:
        self._recording_started_at = None
        self._recording_ui_timer.stop()
        self._sync_recording_monitor_idle()

    def _refresh_recording_monitor(self) -> None:
        if not self.recording_service.is_recording:
            return

        elapsed = 0.0
        if self._recording_started_at is not None:
            elapsed = perf_counter() - self._recording_started_at

        self.recording_elapsed_label.setText(_format_recording_elapsed(elapsed))
        self.recording_device_label.setText(f"收音裝置：{self.recording_service.current_recording_config}")
        self.recording_level_widget.set_active(True)
        self.recording_level_widget.set_levels(self.recording_service.meter_levels_snapshot())

    def _populate_model_options(self) -> None:
        for option in list_provider_options():
            self.model_select.addItem(option.label, option.key)

        default_index = self.model_select.findData(DEFAULT_PROVIDER_OPTION_KEY)
        if default_index >= 0:
            self.model_select.setCurrentIndex(default_index)

    def _selected_provider_option(self) -> ProviderOption:
        option_key = str(self.model_select.currentData() or DEFAULT_PROVIDER_OPTION_KEY)
        return get_provider_option(option_key)

    def _provider_selection_state(self, option: ProviderOption | None = None) -> ProviderSelectionState:
        active_option = self._selected_provider_option() if option is None else option
        return build_provider_selection_state(
            active_option,
            reference_seconds=float(self.reference_seconds_input.value()),
            timbre_closeness_ratio=self._timbre_closeness_ratio(),
            clarity_amount=self._clarity_amount(),
        )

    def _timbre_closeness_ratio(self) -> float:
        return float(self.timbre_closeness_slider.value()) / 100.0

    def _clarity_amount(self) -> float:
        return (float(self.clarity_slider.value()) - 50.0) / 50.0

    def _refresh_reference_seconds_control(self, option: ProviderOption) -> None:
        self.reference_seconds_input.setEnabled(option.supports_reference_seconds)

    def _refresh_timbre_controls(self, option: ProviderOption) -> None:
        timbre_percent = int(self.timbre_closeness_slider.value())
        clarity_percent = int(self.clarity_slider.value())
        self.timbre_closeness_value_label.setText(f"{timbre_percent}%")
        self.clarity_value_label.setText(f"{clarity_percent}%")

        if option.supports_timbre_controls:
            self.timbre_closeness_slider.setEnabled(True)
            self.clarity_slider.setEnabled(True)
            self.timbre_closeness_value_label.setEnabled(True)
            self.clarity_value_label.setEnabled(True)
            self.timbre_closeness_hint_label.setEnabled(True)
            self.clarity_hint_label.setEnabled(True)
            self.timbre_closeness_hint_label.setText(
                "越高越靠近參考音色；越低越保留來源原聲。100% 以上會更積極地往參考音色靠。"
            )
            self.clarity_hint_label.setText(
                "50% 為中性；越高越清楚明亮，越低越柔和厚一點。"
            )
            return

        self.timbre_closeness_slider.setEnabled(False)
        self.clarity_slider.setEnabled(False)
        self.timbre_closeness_value_label.setEnabled(False)
        self.clarity_value_label.setEnabled(False)
        self.timbre_closeness_hint_label.setEnabled(False)
        self.clarity_hint_label.setEnabled(False)
        self.timbre_closeness_hint_label.setText(f"{option.label} 目前不使用音色貼近度滑桿。")
        self.clarity_hint_label.setText(f"{option.label} 目前不使用清晰度滑桿。")

    def _selection_summary_text(self, option: ProviderOption, state: ProviderSelectionState) -> str:
        if option.key == MKL_PROVIDER_KEY:
            return (
                f"目前會用 {state.reference_seconds:.1f} 秒作為 reference pool，"
                f"音色貼近度 {self.timbre_closeness_slider.value()}%，"
                f"清晰度 {self.clarity_slider.value()}%。"
            )
        return "CosyVoice-300M VC 走 audio-to-audio 路徑，不使用參考條件秒數與 MKL 專用滑桿。"

    def _update_runtime_badge(self, runtime_text: str) -> None:
        if "尚未就緒" in runtime_text or "不存在" in runtime_text or "找不到" in runtime_text:
            self.runtime_badge.setText("狀態｜待設定")
            self.runtime_badge.setStyleSheet(
                "background: #fff3d6; color: #9a6700; padding: 7px 12px; border-radius: 999px; font-weight: 700;"
            )
            return
        self.runtime_badge.setText("狀態｜就緒")
        self.runtime_badge.setStyleSheet(
            "background: #ecfdf5; color: #047857; padding: 7px 12px; border-radius: 999px; font-weight: 700;"
        )

    def _apply_provider_selection(
        self,
        *,
        option: ProviderOption,
        state: ProviderSelectionState,
        provider: VoiceConversionProvider,
        runtime_text: str,
        log_change: bool,
    ) -> None:
        self.conversion_service.provider = provider
        self._active_provider_option_key = option.key
        self._refresh_reference_seconds_control(option)
        self._refresh_timbre_controls(option)
        self.active_model_badge.setText(f"目前模型｜{option.label}")
        self.selection_summary_label.setText(self._selection_summary_text(option, state))
        self.runtime_label.setText(runtime_text)
        self._update_runtime_badge(runtime_text)
        if log_change:
            self._append_log(f"已切換模型: {option.label}")

    def _set_interaction_enabled(self, enabled: bool) -> None:
        for widget in self._interactive_widgets:
            widget.setEnabled(enabled)
        if enabled:
            self._refresh_reference_seconds_control(self._selected_provider_option())
            self._refresh_timbre_controls(self._selected_provider_option())

    def _overlay_copy_for_option(self, option: ProviderOption) -> tuple[str, str]:
        if option.key == COSYVOICE_PROVIDER_KEY:
            return (
                "正在切換到 CosyVoice-300M VC",
                "正在檢查模型目錄與 external Python runtime，畫面會在切換完成後自動恢復。",
            )
        return (
            "正在切換到 MKL-VC",
            "正在更新 MKL-VC 推論設定與目前 runtime 狀態，請稍候。",
        )

    def _provider_preflight_messages(self, option: ProviderOption) -> tuple[str, str] | None:
        if option.key != COSYVOICE_PROVIDER_KEY:
            return None

        status = get_cosyvoice_runtime_status()
        if not status.error:
            return None

        detail = _format_cosyvoice_runtime_detail(
            status,
            headline="轉換已取消：CosyVoice-300M VC 尚未就緒。",
        )
        summary = _summarize_failure(_summarize_cosyvoice_runtime_status(status))
        return detail, summary

    def _begin_provider_switch(self, option: ProviderOption) -> None:
        self._is_switching_provider = True
        self._set_interaction_enabled(False)
        self.status_label.setText("正在切換模型...")
        self.progress_bar.setRange(0, 0)
        self.statusBar().showMessage(f"切換模型中: {option.label}")
        title, detail = self._overlay_copy_for_option(option)
        if self.overlay is not None:
            self.overlay.show_message(title, detail)
        QApplication.setOverrideCursor(Qt.WaitCursor)

    def _finish_provider_switch(self) -> None:
        self._is_switching_provider = False
        self._set_interaction_enabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        if self.overlay is not None:
            self.overlay.hide()
        QApplication.restoreOverrideCursor()

    def _start_provider_switch(self, option: ProviderOption, state: ProviderSelectionState) -> None:
        self._provider_switch_request_id += 1
        request_id = self._provider_switch_request_id

        self._begin_provider_switch(option)

        thread = ProviderLoadThread(request_id=request_id, option=option, state=state, parent=self)
        thread.completed.connect(self._on_provider_switch_completed)
        thread.failed.connect(self._on_provider_switch_failed)
        thread.finished.connect(self._on_provider_switch_thread_finished)
        self._provider_switch_thread = thread
        thread.start()

    def _on_provider_switch_thread_finished(self) -> None:
        thread = self.sender()
        if thread is self._provider_switch_thread:
            self._provider_switch_thread = None

    def _on_model_selection_changed(self) -> None:
        if self._is_switching_provider:
            return

        option = self._selected_provider_option()
        with QSignalBlocker(self.reference_seconds_input):
            self.reference_seconds_input.setValue(option.default_reference_seconds)
        self._refresh_reference_seconds_control(option)
        self._refresh_timbre_controls(option)
        state = self._provider_selection_state(option)
        self.selection_summary_label.setText(self._selection_summary_text(option, state))
        self._start_provider_switch(option, state)

    def _on_provider_settings_changed(self) -> None:
        if self._is_switching_provider:
            return

        option = self._selected_provider_option()
        state = self._provider_selection_state(option)
        provider = option.build_provider(state)
        runtime_text = option.build_runtime_text(state)
        self._apply_provider_selection(
            option=option,
            state=state,
            provider=provider,
            runtime_text=runtime_text,
            log_change=False,
        )

    def _on_provider_switch_completed(
        self,
        request_id: int,
        option_key: str,
        provider: object,
        runtime_text: str,
    ) -> None:
        if request_id != self._provider_switch_request_id:
            return

        option = get_provider_option(option_key)
        state = self._provider_selection_state(option)
        self._apply_provider_selection(
            option=option,
            state=state,
            provider=provider,
            runtime_text=runtime_text,
            log_change=True,
        )
        self.status_label.setText("模型已切換，等待操作")
        self.statusBar().showMessage(f"模型已切換: {option.label}", 2500)
        self._append_log(runtime_text)
        self._finish_provider_switch()

    def _on_provider_switch_failed(self, request_id: int, option_key: str, error_message: str) -> None:
        if request_id != self._provider_switch_request_id:
            return

        option_label = get_provider_option(option_key).label
        self._append_log(f"模型切換失敗：{option_label}\n{error_message}")
        self.status_label.setText("模型切換失敗")
        self.statusBar().showMessage("模型切換失敗", 2500)

        active_index = self.model_select.findData(self._active_provider_option_key)
        if active_index >= 0:
            with QSignalBlocker(self.model_select):
                self.model_select.setCurrentIndex(active_index)
            active_option = get_provider_option(self._active_provider_option_key)
            self._refresh_reference_seconds_control(active_option)
            self._refresh_timbre_controls(active_option)

        self._finish_provider_switch()
        QMessageBox.warning(
            self,
            "模型切換失敗",
            _summarize_failure(f"無法切換到 {option_label}。"),
        )

    def _set_source_audio_path(self, path: Path) -> None:
        self.source_audio_path = path
        self.source_path_input.setText(str(path))
        self._append_log(f"來源音訊: {path.name}")

    def _set_reference_audio_path(self, path: Path) -> None:
        duration = validate_reference_audio(path)
        self.reference_audio_path = path
        self.reference_path_input.setText(str(path))
        self._append_log(f"參考音訊: {path.name} ({duration:.2f} 秒)")

    def _choose_source_audio(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "選擇來源音訊",
            str(RECORDINGS_DIR),
            self._audio_filter(),
        )
        if not selected:
            return
        self._set_source_audio_path(Path(selected))

    def _choose_reference_audio(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "選擇參考音訊",
            str(REFERENCES_DIR),
            self._audio_filter(),
        )
        if not selected:
            return

        path = Path(selected)
        try:
            self._set_reference_audio_path(path)
        except AudioValidationError as exc:
            QMessageBox.warning(self, "參考音檔驗證失敗", str(exc))
            self._append_log(f"參考音檔驗證失敗: {exc}")

    def _choose_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "選擇輸出資料夾",
            str(self.output_dir),
        )
        if not selected:
            return
        self.output_dir = Path(selected)
        self.output_dir_input.setText(str(self.output_dir))
        self._append_log(f"輸出位置: {self.output_dir}")

    def _toggle_recording(self) -> None:
        if not self.recording_service.is_recording:
            try:
                self.recording_service.start()
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "錄音失敗", str(exc))
                self._append_log(f"錄音啟動失敗: {exc}")
                return
            self.record_toggle_button.setText("停止錄音")
            self.status_label.setText("錄音中...")
            self._begin_recording_monitor()
            self._append_log(f"開始錄音（{self.recording_service.current_recording_config}）")
            return

        output_name = f"source_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        output_path = RECORDINGS_DIR / output_name
        try:
            saved_path = self.recording_service.stop(output_path=output_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "錄音儲存失敗", str(exc))
            self._append_log(f"錄音儲存失敗: {exc}")
            self.status_label.setText("等待操作")
            self.record_toggle_button.setText("開始錄音")
            self._stop_recording_monitor()
            return

        self.record_toggle_button.setText("開始錄音")
        self.status_label.setText("等待操作")
        self._stop_recording_monitor()
        self._set_source_audio_path(saved_path)
        self._append_log(f"錄音完成: {saved_path.name}")

    def _on_progress(self, value: int, status: str) -> None:
        self.progress_bar.setValue(value)
        self.status_label.setText(status)
        self._append_log(status)
        self.statusBar().showMessage(status, 2000)
        if self._is_converting and self.overlay is not None:
            option = get_provider_option(self._active_provider_option_key)
            self.overlay.show_message(*_conversion_overlay_copy(option, value, status))

    def _begin_conversion(self, option: ProviderOption) -> None:
        self._is_converting = True
        self._set_interaction_enabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("準備轉換...")
        self.quick_tip_label.setText("背景轉換中；遮罩與執行記錄會持續更新，完成後會自動跳出提示。")
        self.statusBar().showMessage(f"背景轉換中: {option.label}")
        if self.overlay is not None:
            self.overlay.show_message(*_conversion_overlay_copy(option, 0, "準備轉換..."))
        QApplication.setOverrideCursor(Qt.WaitCursor)

    def _finish_conversion(self) -> None:
        self._is_converting = False
        self._set_interaction_enabled(True)
        self.quick_tip_label.setText(self._default_quick_tip_text())
        if self.overlay is not None:
            self.overlay.hide()
        QApplication.restoreOverrideCursor()

    def _start_conversion_thread(
        self,
        *,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
    ) -> None:
        self._conversion_request_id += 1
        request_id = self._conversion_request_id

        thread = ConversionThread(
            request_id=request_id,
            service=self.conversion_service,
            source_audio_path=source_audio_path,
            reference_audio_path=reference_audio_path,
            output_audio_path=output_audio_path,
            parent=self,
        )
        thread.progress_changed.connect(self._on_progress)
        thread.completed.connect(self._on_conversion_completed)
        thread.failed.connect(self._on_conversion_failed)
        thread.finished.connect(self._on_conversion_thread_finished)
        self._conversion_thread = thread
        thread.start()

    def _on_conversion_thread_finished(self) -> None:
        thread = self.sender()
        if thread is self._conversion_thread:
            self._conversion_thread = None

    def _on_conversion_completed(self, request_id: int, result: object) -> None:
        if request_id != self._conversion_request_id:
            return

        self.progress_bar.setValue(100)
        self.status_label.setText("轉換完成")
        self.statusBar().showMessage("轉換完成", 2500)

        result_obj = result
        self._append_log(f"輸出完成: {result_obj.output_audio_path}")
        for key, value in result_obj.details.items():
            self._append_log(f"{key} = {value}")

        model_summary = ""
        if "model_name" in result_obj.details or "device" in result_obj.details:
            model_summary = (
                f"\n\n模型: {result_obj.details.get('model_name', 'unknown')}"
                f"\n裝置: {result_obj.details.get('device', 'unknown')}"
            )

        self._finish_conversion()
        QMessageBox.information(
            self,
            "轉換完成",
            f"檔案已輸出到:\n{result_obj.output_audio_path}\n\n"
            f"Provider: {result_obj.provider_name}\n"
            f"{result_obj.message}"
            f"{model_summary}",
        )

    def _on_conversion_failed(self, request_id: int, error: object) -> None:
        if request_id != self._conversion_request_id:
            return

        self.status_label.setText("轉換失敗")
        self.statusBar().showMessage("轉換失敗", 2500)

        error_obj = error
        if isinstance(error_obj, ProviderDependencyError):
            detail = _format_provider_dependency_detail(error_obj)
            self._append_log(f"轉換失敗（Provider 依賴未就緒）\n{detail}")
            alert_title = "Provider 依賴未就緒"
            alert_body = _summarize_failure(str(error_obj))
        else:
            self._append_log(f"轉換失敗: {error_obj}")
            alert_title = "轉換失敗"
            alert_body = str(error_obj)

        self._finish_conversion()
        QMessageBox.critical(self, alert_title, alert_body)

    def _run_conversion(self) -> None:
        if self._is_converting:
            return
        if self.source_audio_path is None:
            QMessageBox.information(self, "缺少來源音訊", "請先選擇或錄製你的聲音。")
            return
        if self.reference_audio_path is None:
            QMessageBox.information(self, "缺少參考音訊", "請先選擇約 15 秒、且介於 5 到 30 秒的授權參考音訊。")
            return

        option = self._selected_provider_option()
        preflight_messages = self._provider_preflight_messages(option)
        if preflight_messages is not None:
            log_detail, alert_summary = preflight_messages
            self.status_label.setText("Provider 尚未就緒")
            self.statusBar().showMessage("Provider 尚未就緒", 2500)
            self._append_log(log_detail)
            QMessageBox.warning(self, "Provider 尚未就緒", alert_summary)
            return

        output_name = f"converted_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        output_path = self.output_dir / output_name

        self._append_log("開始轉換")
        state = self._provider_selection_state(option)
        self._append_log(f"模型設定: {self.model_select.currentText()}")
        if option.supports_reference_seconds:
            self._append_log(f"參考條件秒數: {state.reference_seconds:.1f} 秒")
        else:
            self._append_log("參考條件秒數: 此 provider 未使用")
        if option.key == MKL_PROVIDER_KEY:
            self._append_log(f"音色貼近度: {self.timbre_closeness_slider.value()}%")
            self._append_log(f"清晰度: {self.clarity_slider.value()}%")
        self._append_log(self.runtime_label.text())
        self._append_log("轉換已改為背景執行，畫面會維持可回應。")

        self._begin_conversion(option)
        self._start_conversion_thread(
            source_audio_path=self.source_audio_path,
            reference_audio_path=self.reference_audio_path,
            output_audio_path=output_path,
        )
