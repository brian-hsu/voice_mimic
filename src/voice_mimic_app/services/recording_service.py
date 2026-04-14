from __future__ import annotations

from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf


def estimate_input_level(indata: np.ndarray) -> float:
    samples = np.asarray(indata, dtype=np.float32)
    if samples.size == 0:
        return 0.0

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    level = max(peak * 0.92, rms * 3.2)
    return float(np.clip(level, 0.0, 1.0))


class RecordingService:
    def __init__(self, sample_rate: int = 44100, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.active_sample_rate = sample_rate
        self.active_device_name = "unknown"
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._recent_levels: deque[float] = deque(maxlen=48)
        self._lock = Lock()

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    @property
    def current_recording_config(self) -> str:
        return f"{self.active_device_name} @ {self.active_sample_rate}Hz"

    def start(self) -> None:
        if self._stream is not None:
            raise RuntimeError("錄音已在進行中。")

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("找不到 sounddevice，請先安裝依賴套件。") from exc

        self._chunks.clear()
        self._recent_levels.clear()

        attempt_errors: list[str] = []
        for device_id, device_name, try_sample_rate in self._iter_input_candidates(sd):
            callback_count = [0]

            def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
                callback_count[0] += 1
                if status:
                    # MVP: status 先忽略，只保留錄音資料
                    pass
                level = estimate_input_level(indata)
                with self._lock:
                    self._chunks.append(indata.copy())
                    self._recent_levels.append(level)

            try:
                stream = sd.InputStream(
                    samplerate=try_sample_rate,
                    channels=self.channels,
                    device=device_id,
                    callback=callback,
                )
                stream.start()

                # Some Windows drivers report stream opened but never emit frames.
                # Warm up briefly; if no callback arrives, fallback to next device.
                sd.sleep(350)
                if callback_count[0] <= 0:
                    stream.stop()
                    stream.close()
                    with self._lock:
                        self._chunks.clear()
                        self._recent_levels.clear()
                    attempt_errors.append(
                        f"device={device_name}, samplerate={try_sample_rate}, error=no input frames detected"
                    )
                    continue
            except Exception as exc:  # noqa: BLE001
                attempt_errors.append(
                    f"device={device_name}, samplerate={try_sample_rate}, error={exc}"
                )
                continue

            self._stream = stream
            self.active_sample_rate = int(try_sample_rate)
            self.active_device_name = str(device_name)
            return

        raise RuntimeError(self._build_start_error_message(attempt_errors))

    def stop(self, output_path: Path) -> Path:
        if self._stream is None:
            raise RuntimeError("目前不在錄音狀態。")

        self._stream.stop()
        self._stream.close()
        self._stream = None

        with self._lock:
            if not self._chunks:
                raise RuntimeError("錄音內容為空。請重試。")
            audio = np.concatenate(self._chunks, axis=0)
            self._chunks.clear()
            self._recent_levels.clear()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, self.active_sample_rate)
        return output_path

    def meter_levels_snapshot(self, sample_count: int = 32) -> tuple[float, ...]:
        requested_count = max(1, int(sample_count))
        with self._lock:
            levels = list(self._recent_levels)

        if len(levels) >= requested_count:
            return tuple(levels[-requested_count:])

        padding = [0.0] * (requested_count - len(levels))
        return tuple(padding + levels)

    def _iter_input_candidates(self, sd):  # noqa: ANN001
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        host_api_rank = {
            "Windows WASAPI": 0,
            "Windows DirectSound": 1,
            "Windows WDM-KS": 2,
            "MME": 3,
        }

        default_input_id = None
        try:
            default_input_id = int(sd.default.device[0])
        except Exception:  # noqa: BLE001
            default_input_id = None

        mic_keywords = (
            "mic",
            "microphone",
            "麥克風",
            "headset",
            "hands-free",
            "耳機",
        )
        virtual_or_loopback_keywords = (
            "stereo mix",
            "立體聲混音",
            "vb-audio",
            "cable",
            "loopback",
            "line input",
            "線路輸入",
        )

        candidate_ids: list[int] = []
        for index, device in enumerate(devices):
            if int(device.get("max_input_channels", 0)) >= self.channels:
                candidate_ids.append(index)

        def device_priority(device_id: int) -> tuple[int, int, int]:
            info = devices[device_id]
            device_name = str(info.get("name", f"Device {device_id}"))
            lower_name = device_name.lower()

            api_idx = int(info.get("hostapi", -1))
            if 0 <= api_idx < len(host_apis):
                api_name = str(host_apis[api_idx].get("name", ""))
            else:
                api_name = ""

            score = 0
            if default_input_id is not None and device_id == default_input_id:
                score -= 2

            if any(keyword in lower_name for keyword in mic_keywords):
                score -= 5
            if any(keyword in lower_name for keyword in virtual_or_loopback_keywords):
                score += 20

            return (score, host_api_rank.get(api_name, 99), device_id)

        for device_id in sorted(candidate_ids, key=device_priority):
            info = devices[device_id]
            device_name = str(info.get("name", f"Device {device_id}"))

            sample_rates = [self.sample_rate]
            default_sr = int(float(info.get("default_samplerate", 0) or 0))
            if default_sr > 0:
                sample_rates.append(default_sr)
            sample_rates.extend([48000, 44100, 32000, 16000])

            seen_rates: set[int] = set()
            for sample_rate in sample_rates:
                if sample_rate in seen_rates or sample_rate <= 0:
                    continue
                seen_rates.add(sample_rate)
                yield device_id, device_name, sample_rate

    def _build_start_error_message(self, attempt_errors: list[str]) -> str:
        preview = "\n".join(f"- {line}" for line in attempt_errors[:6])
        more_count = max(0, len(attempt_errors) - 6)
        more_hint = f"\n- ... 另有 {more_count} 次嘗試失敗" if more_count else ""
        details = f"\n\n嘗試紀錄:\n{preview}{more_hint}" if attempt_errors else ""

        return (
            "無法啟動麥克風錄音。\n"
            "請確認：\n"
            "1) Windows 設定 > 隱私權與安全性 > 麥克風，已允許桌面應用程式存取。\n"
            "2) 系統有可用輸入裝置，且不是被其他程式獨佔。\n"
            "3) 先關閉其他會占用麥克風的通話或錄音軟體後再試。"
            f"{details}"
        )
