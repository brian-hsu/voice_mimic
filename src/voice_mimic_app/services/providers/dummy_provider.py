from __future__ import annotations

import time

import numpy as np
import soundfile as sf

from voice_mimic_app.core.models import ConversionRequest, ConversionResult
from voice_mimic_app.services.providers.base import ProgressCallback, VoiceConversionProvider


class ReferenceGuidedVoiceConversionProvider(VoiceConversionProvider):
    """
    Lightweight reference-guided timbre conversion for MVP.

    It does not perform neural voice cloning yet, but it does use the
    reference audio to shape source timbre by long-term spectral matching.
    """

    provider_name = "reference_guided_envelope_transfer"
    _n_fft = 2048
    _hop_length = 512
    _eps = 1e-8
    _envelope_strength = 2.8

    def convert(
        self,
        request: ConversionRequest,
        on_progress: ProgressCallback | None = None,
    ) -> ConversionResult:
        if on_progress:
            on_progress(5, "初始化轉換流程...")
            time.sleep(0.05)
            on_progress(20, "載入來源與參考音訊...")

        source_waveform, source_sample_rate = self._read_mono_audio(request.source_audio_path)
        reference_waveform, reference_sample_rate = self._read_mono_audio(
            request.reference_audio_path
        )
        if reference_sample_rate != source_sample_rate:
            reference_waveform = self._resample_linear(
                reference_waveform,
                src_sample_rate=reference_sample_rate,
                dst_sample_rate=source_sample_rate,
            )

        if on_progress:
            time.sleep(0.05)
            on_progress(45, "分析參考音色特徵...")

        source_spectrum, original_size = self._stft(source_waveform)
        reference_spectrum, _ = self._stft(reference_waveform)
        source_magnitude = np.abs(source_spectrum)
        source_phase = np.exp(1j * np.angle(source_spectrum))
        reference_magnitude = np.abs(reference_spectrum)
        if reference_magnitude.shape[1] <= 0:
            raise RuntimeError("參考音訊分析失敗：無法取得有效頻譜。")

        source_timbre_envelope = self._long_term_envelope(source_magnitude)
        reference_timbre_envelope = self._long_term_envelope(reference_magnitude)
        envelope_delta = reference_timbre_envelope - source_timbre_envelope
        envelope_ratio = np.exp(envelope_delta * self._envelope_strength)
        envelope_ratio = np.clip(envelope_ratio, 0.08, 12.0)

        if on_progress:
            time.sleep(0.05)
            on_progress(70, "套用參考音色轉換（包絡轉移）...")

        src_centroid = self._spectral_centroid(source_waveform, source_sample_rate)
        ref_centroid = self._spectral_centroid(reference_waveform, source_sample_rate)
        centroid_ratio = float(np.clip(ref_centroid / (src_centroid + self._eps), 0.7, 1.5))
        envelope_ratio = self._warp_frequency_curve(envelope_ratio, warp_ratio=centroid_ratio)
        envelope_ratio = self._smooth_1d(envelope_ratio, kernel_size=41)
        envelope_ratio = np.clip(envelope_ratio, 0.05, 16.0)

        formant_map = self._estimate_formant_map(
            source_envelope=np.exp(source_timbre_envelope),
            reference_envelope=np.exp(reference_timbre_envelope),
            sample_rate=source_sample_rate,
        )

        target_magnitude = self._apply_formant_warp_and_envelope(
            source_magnitude=source_magnitude,
            envelope_ratio=envelope_ratio,
            source_anchor_hz=formant_map["source_anchor_hz"],
            target_anchor_hz=formant_map["target_anchor_hz"],
            sample_rate=source_sample_rate,
        )
        target_spectrum = target_magnitude * source_phase
        converted = self._istft(target_spectrum, original_size=original_size)

        # Preserve articulation while keeping strong timbre shift.
        converted = 0.94 * converted + 0.06 * source_waveform
        converted = self._smooth_1d(converted, kernel_size=7)
        converted = self._match_rms(converted, source_waveform)
        converted = self._safe_normalize(converted)

        if on_progress:
            time.sleep(0.05)
            on_progress(90, "輸出音檔...")

        request.output_audio_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(request.output_audio_path), converted, source_sample_rate)

        if on_progress:
            time.sleep(0.05)
            on_progress(100, "完成")

        ref_centroid = self._spectral_centroid(reference_waveform, source_sample_rate)
        out_centroid = self._spectral_centroid(converted, source_sample_rate)

        return ConversionResult(
            success=True,
            output_audio_path=request.output_audio_path,
            provider_name=self.provider_name,
            message="已完成參考音導向轉換（音色包絡轉移版 MVP）。",
            details={
                "source_centroid_hz": f"{src_centroid:.1f}",
                "reference_centroid_hz": f"{ref_centroid:.1f}",
                "output_centroid_hz": f"{out_centroid:.1f}",
                "centroid_ratio_ref_over_src": f"{centroid_ratio:.3f}",
                "src_f1_hz": f"{formant_map['source_anchor_hz'][1]:.1f}",
                "src_f2_hz": f"{formant_map['source_anchor_hz'][2]:.1f}",
                "ref_f1_hz": f"{formant_map['target_anchor_hz'][1]:.1f}",
                "ref_f2_hz": f"{formant_map['target_anchor_hz'][2]:.1f}",
            },
        )

    def _read_mono_audio(self, path) -> tuple[np.ndarray, int]:  # noqa: ANN001
        waveform, sample_rate = sf.read(str(path), always_2d=True)
        mono = waveform.mean(axis=1, dtype=np.float64).astype(np.float32)
        return mono, int(sample_rate)

    def _resample_linear(
        self,
        waveform: np.ndarray,
        src_sample_rate: int,
        dst_sample_rate: int,
    ) -> np.ndarray:
        if src_sample_rate == dst_sample_rate:
            return waveform
        if waveform.size <= 1:
            return waveform.astype(np.float32)

        duration = (waveform.size - 1) / float(src_sample_rate)
        output_size = max(2, int(round(duration * dst_sample_rate)) + 1)
        src_times = np.linspace(0.0, duration, num=waveform.size, endpoint=True)
        dst_times = np.linspace(0.0, duration, num=output_size, endpoint=True)
        return np.interp(dst_times, src_times, waveform).astype(np.float32)

    def _frame_pad(self, waveform: np.ndarray) -> tuple[np.ndarray, int]:
        if waveform.size < self._n_fft:
            pad = self._n_fft - waveform.size
            return np.pad(waveform, (0, pad)), waveform.size

        remainder = (waveform.size - self._n_fft) % self._hop_length
        pad = 0 if remainder == 0 else self._hop_length - remainder
        return np.pad(waveform, (0, pad)), waveform.size

    def _stft(self, waveform: np.ndarray) -> tuple[np.ndarray, int]:
        framed, _ = self._frame_pad(waveform)
        window = np.hanning(self._n_fft).astype(np.float32)
        frames: list[np.ndarray] = []

        for start in range(0, framed.size - self._n_fft + 1, self._hop_length):
            frame = framed[start : start + self._n_fft] * window
            frames.append(np.fft.rfft(frame))

        if not frames:
            empty = np.zeros((self._n_fft // 2 + 1, 1), dtype=np.complex128)
            return empty, waveform.size

        spectrum = np.stack(frames, axis=1)
        return spectrum, waveform.size

    def _long_term_envelope(self, magnitude: np.ndarray) -> np.ndarray:
        mean_spectrum = np.mean(magnitude, axis=1) + self._eps
        log_env = np.log(mean_spectrum)
        smoothed = self._smooth_1d(log_env.astype(np.float32), kernel_size=81)
        return smoothed.astype(np.float32)

    def _istft(
        self,
        spectrum: np.ndarray,
        original_size: int,
    ) -> np.ndarray:
        frame_count = spectrum.shape[1]
        output_size = self._n_fft + (frame_count - 1) * self._hop_length
        window = np.hanning(self._n_fft).astype(np.float32)
        output = np.zeros(output_size, dtype=np.float64)
        norm = np.zeros(output_size, dtype=np.float64)

        for frame_idx in range(frame_count):
            start = frame_idx * self._hop_length
            converted_frame = np.fft.irfft(spectrum[:, frame_idx], n=self._n_fft).real
            output[start : start + self._n_fft] += converted_frame * window
            norm[start : start + self._n_fft] += window * window

        output = output / np.maximum(norm, self._eps)
        return output[:original_size].astype(np.float32)

    def _apply_formant_warp_and_envelope(
        self,
        source_magnitude: np.ndarray,
        envelope_ratio: np.ndarray,
        source_anchor_hz: np.ndarray,
        target_anchor_hz: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        freqs = np.fft.rfftfreq(self._n_fft, d=1.0 / sample_rate)
        source_frames = source_magnitude.shape[1]
        target = np.empty_like(source_magnitude, dtype=np.float64)

        # Inverse map: target frequency -> source frequency.
        source_positions = np.interp(freqs, target_anchor_hz, source_anchor_hz)
        source_positions = np.clip(source_positions, freqs[0], freqs[-1])

        for frame_idx in range(source_frames):
            src_frame = source_magnitude[:, frame_idx]
            warped = np.interp(source_positions, freqs, src_frame)
            target[:, frame_idx] = warped

        ratio = envelope_ratio[:, np.newaxis]
        target = target * ratio
        # Gentle dynamic compression on magnitudes to avoid sharp artifacts.
        target = np.power(np.maximum(target, self._eps), 0.93)
        return target.astype(np.float64)

    def _estimate_formant_map(
        self,
        source_envelope: np.ndarray,
        reference_envelope: np.ndarray,
        sample_rate: int,
    ) -> dict[str, np.ndarray]:
        freqs = np.fft.rfftfreq(self._n_fft, d=1.0 / sample_rate)
        nyquist = freqs[-1]

        src_f1 = self._peak_frequency(source_envelope, freqs, 250.0, 950.0)
        src_f2 = self._peak_frequency(source_envelope, freqs, 900.0, 2800.0)
        ref_f1 = self._peak_frequency(reference_envelope, freqs, 250.0, 950.0)
        ref_f2 = self._peak_frequency(reference_envelope, freqs, 900.0, 2800.0)

        # Ensure monotonic anchors and minimum gap for interpolation stability.
        src_f1 = float(np.clip(src_f1, 180.0, 1200.0))
        src_f2 = float(np.clip(max(src_f2, src_f1 + 180.0), src_f1 + 180.0, 3500.0))
        ref_f1 = float(np.clip(ref_f1, 180.0, 1200.0))
        ref_f2 = float(np.clip(max(ref_f2, ref_f1 + 180.0), ref_f1 + 180.0, 3500.0))

        source_anchor_hz = np.array([0.0, src_f1, src_f2, nyquist], dtype=np.float32)
        target_anchor_hz = np.array([0.0, ref_f1, ref_f2, nyquist], dtype=np.float32)
        return {
            "source_anchor_hz": source_anchor_hz,
            "target_anchor_hz": target_anchor_hz,
        }

    def _peak_frequency(
        self,
        envelope: np.ndarray,
        freqs: np.ndarray,
        low_hz: float,
        high_hz: float,
    ) -> float:
        band_mask = (freqs >= low_hz) & (freqs <= high_hz)
        if not np.any(band_mask):
            return float((low_hz + high_hz) * 0.5)
        band_env = envelope[band_mask]
        band_freqs = freqs[band_mask]
        peak_idx = int(np.argmax(band_env))
        return float(band_freqs[peak_idx])

    def _warp_frequency_curve(self, curve: np.ndarray, warp_ratio: float) -> np.ndarray:
        bins = curve.size
        if bins <= 1:
            return curve
        x = np.linspace(0.0, 1.0, num=bins, endpoint=True)
        warped_x = np.clip(x / max(warp_ratio, self._eps), 0.0, 1.0)
        return np.interp(warped_x, x, curve).astype(np.float32)

    def _smooth_1d(self, array: np.ndarray, kernel_size: int) -> np.ndarray:
        size = max(3, int(kernel_size))
        if size % 2 == 0:
            size += 1
        kernel = np.ones(size, dtype=np.float32) / size
        padded = np.pad(array, (size // 2, size // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid").astype(np.float32)

    def _safe_normalize(self, waveform: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak < self._eps:
            return waveform
        if peak <= 0.98:
            return waveform
        return (waveform / peak * 0.98).astype(np.float32)

    def _match_rms(self, waveform: np.ndarray, reference_waveform: np.ndarray) -> np.ndarray:
        waveform_rms = float(np.sqrt(np.mean(np.square(waveform)) + self._eps))
        reference_rms = float(np.sqrt(np.mean(np.square(reference_waveform)) + self._eps))
        gain = reference_rms / waveform_rms
        gain = float(np.clip(gain, 0.35, 2.8))
        return (waveform * gain).astype(np.float32)

    def _spectral_centroid(self, waveform: np.ndarray, sample_rate: int) -> float:
        spectrum = np.abs(np.fft.rfft(waveform.astype(np.float64)))
        freqs = np.fft.rfftfreq(waveform.size, d=1.0 / sample_rate)
        denom = float(np.sum(spectrum)) + self._eps
        return float(np.sum(freqs * spectrum) / denom)


# Backward-compatible alias used by existing UI wiring.
DummyVoiceConversionProvider = ReferenceGuidedVoiceConversionProvider
