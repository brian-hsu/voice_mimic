from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from voice_mimic_app.core.models import ConversionRequest, ConversionResult
from voice_mimic_app.services.providers.base import (
    ProgressCallback,
    ProviderDependencyError,
    VoiceConversionProvider,
)

DEFAULT_NEURAL_VC_MODEL = "voice_conversion_models/custom/mkl_vc"
MKL_NEURAL_VC_MODEL = "voice_conversion_models/custom/mkl_vc"
KNN_NEURAL_VC_MODEL = "voice_conversion_models/multilingual/multi-dataset/knnvc"
KNOWN_NEURAL_VC_MODELS = (
    MKL_NEURAL_VC_MODEL,
    KNN_NEURAL_VC_MODEL,
)


class NeuralProviderDependencyError(ProviderDependencyError):
    """Raised when neural VC dependencies are not installed or unsupported."""


@dataclass(slots=True)
class _RuntimeContext:
    model_name: str
    device: str
    backend_model_name: str | None = None


@dataclass(slots=True)
class _PreparedAudio:
    path: Path
    sample_rate: int
    original_duration_seconds: float
    prepared_duration_seconds: float
    active_ratio: float
    trim_applied: bool
    note: str = ""


@dataclass(slots=True)
class NeuralRuntimeStatus:
    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    device_count: int
    device_names: tuple[str, ...]
    error: str | None = None


def recommended_provider_overrides(
    model_name: str,
    timbre_closeness_ratio: float | None = None,
    clarity_amount: float | None = None,
) -> dict[str, object]:
    if model_name == MKL_NEURAL_VC_MODEL:
        closeness = float(np.clip(0.60 if timbre_closeness_ratio is None else timbre_closeness_ratio, 0.0, 1.5))
        clarity = float(np.clip(0.0 if clarity_amount is None else clarity_amount, -1.0, 1.0))
        if closeness <= 1.0:
            tone_match_strength = 0.04 + closeness * 0.30
            identity_blend = 0.25 + closeness * 0.50
        else:
            advanced_boost = closeness - 1.0
            tone_match_strength = 0.34 + advanced_boost * 0.22
            identity_blend = 0.75 + advanced_boost * 0.30
        return {
            "enable_post_tone_match": closeness > 0.01 or abs(clarity) > 0.01,
            "tone_match_strength": tone_match_strength,
            "mkl_identity_blend": identity_blend,
            "clarity_amount": clarity,
        }
    return {}


class NeuralVoiceConversionProvider(VoiceConversionProvider):
    """
    Neural one-shot VC provider using the Coqui kNN-VC runtime as the base.

    Public default:
    - voice_conversion_models/custom/mkl_vc
    """

    provider_name = "neural_vc"

    def __init__(
        self,
        model_name: str = DEFAULT_NEURAL_VC_MODEL,
        prefer_gpu: bool = True,
        enable_input_preprocessing: bool = True,
        reference_conditioning_seconds: float = 4.0,
        speech_pad_ms: int = 180,
        speech_merge_gap_ms: int = 240,
        enable_post_tone_match: bool = False,
        tone_match_strength: float = 0.18,
        enable_pitch_match: bool = False,
        knn_topk: int = 4,
        knn_source_chunking: bool = True,
        knn_source_chunk_max_seconds: float = 4.5,
        knn_chunk_crossfade_ms: int = 60,
        knn_reference_max_seconds: float = 18.0,
        knn_wavlm_layer: int | None = 6,
        knn_target_vad_levels: tuple[float, ...] = (0.0, 1.0, 3.0, 7.0),
        knn_temporal_smoothing_window: int = 5,
        knn_temporal_smoothing_blend: float = 0.35,
        knn_continuity_bias: float = 0.55,
        knn_distance_temperature: float = 0.10,
        knn_source_feature_blend: float = 0.18,
        mkl_batch_size: int = 8,
        mkl_wavlm_layer: int = 6,
        mkl_target_vad_levels: tuple[float, ...] = (0.0, 1.0, 3.0, 7.0),
        mkl_identity_blend: float = 0.4,
        clarity_amount: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.prefer_gpu = prefer_gpu
        self.enable_input_preprocessing = enable_input_preprocessing
        self.reference_conditioning_seconds = max(2.0, float(reference_conditioning_seconds))
        self.speech_pad_ms = max(0, int(speech_pad_ms))
        self.speech_merge_gap_ms = max(0, int(speech_merge_gap_ms))
        self.enable_post_tone_match = enable_post_tone_match
        self.tone_match_strength = float(np.clip(tone_match_strength, 0.0, 1.5))
        self.enable_pitch_match = enable_pitch_match
        self.knn_topk = max(1, int(knn_topk))
        self.knn_source_chunking = bool(knn_source_chunking)
        self.knn_source_chunk_max_seconds = max(0.8, float(knn_source_chunk_max_seconds))
        self.knn_chunk_crossfade_ms = max(0, int(knn_chunk_crossfade_ms))
        self.knn_reference_max_seconds = max(4.0, float(knn_reference_max_seconds))
        self.knn_wavlm_layer = None if knn_wavlm_layer is None else max(1, int(knn_wavlm_layer))
        unique_vad_levels = tuple(float(level) for level in knn_target_vad_levels)
        self.knn_target_vad_levels = unique_vad_levels or (0.0,)
        self.knn_temporal_smoothing_window = max(1, int(knn_temporal_smoothing_window))
        self.knn_temporal_smoothing_blend = float(np.clip(knn_temporal_smoothing_blend, 0.0, 1.0))
        self.knn_continuity_bias = max(0.0, float(knn_continuity_bias))
        self.knn_distance_temperature = max(0.02, float(knn_distance_temperature))
        self.knn_source_feature_blend = float(np.clip(knn_source_feature_blend, 0.0, 1.0))
        self.mkl_batch_size = max(2, int(mkl_batch_size))
        self.mkl_wavlm_layer = max(1, int(mkl_wavlm_layer))
        unique_mkl_vad_levels = tuple(float(level) for level in mkl_target_vad_levels)
        self.mkl_target_vad_levels = unique_mkl_vad_levels or (0.0,)
        self.mkl_identity_blend = float(np.clip(mkl_identity_blend, 0.0, 0.90))
        self.clarity_amount = float(np.clip(clarity_amount, -1.0, 1.0))
        self._tts = None
        self._runtime: _RuntimeContext | None = None
        self._n_fft = 2048
        self._hop_length = 512
        self._eps = 1e-8
        self.provider_name = self._provider_name_from_model(model_name)

    def convert(
        self,
        request: ConversionRequest,
        on_progress: ProgressCallback | None = None,
    ) -> ConversionResult:
        request.output_audio_path.parent.mkdir(parents=True, exist_ok=True)

        if on_progress:
            on_progress(5, "初始化神經式 VC...")

        tts, runtime = self._load_model(on_progress=on_progress)
        details: dict[str, str] = {
            "model_name": runtime.model_name,
            "device": runtime.device,
        }
        if runtime.backend_model_name:
            details["backend_model_name"] = runtime.backend_model_name

        with tempfile.TemporaryDirectory(prefix="voice_mimic_vc_") as tmp_dir_name:
            source_audio_path = request.source_audio_path
            reference_audio_path = request.reference_audio_path

            if self.enable_input_preprocessing:
                if on_progress:
                    on_progress(52, "整理來源與參考語音...")
                source_audio_path, reference_audio_path, prep_details = self._prepare_model_inputs(
                    request=request,
                    work_dir=Path(tmp_dir_name),
                )
                details.update(prep_details)

            if on_progress:
                model_short_name = runtime.model_name.rsplit("/", maxsplit=1)[-1]
                on_progress(70, f"執行 {model_short_name} 轉換...")

            try:
                if self._is_mkl_model(runtime.model_name):
                    details.update(
                        self._convert_mklvc_to_file(
                            tts=tts,
                            source_audio_path=source_audio_path,
                            reference_audio_path=reference_audio_path,
                            output_audio_path=request.output_audio_path,
                        )
                    )
                elif self._is_knn_model(runtime.model_name):
                    details.update(
                        self._convert_knnvc_to_file(
                            tts=tts,
                            source_audio_path=source_audio_path,
                            reference_audio_path=reference_audio_path,
                            output_audio_path=request.output_audio_path,
                        )
                    )
                else:
                    tts.voice_conversion_to_file(
                        source_wav=str(source_audio_path),
                        target_wav=str(reference_audio_path),
                        file_path=str(request.output_audio_path),
                    )
            except TypeError as exc:
                if self._is_knn_model(runtime.model_name) or self._is_mkl_model(runtime.model_name):
                    raise RuntimeError(f"神經式 VC 推論失敗: {exc}") from exc

                # Defensive fallback for possible API signature differences.
                try:
                    tts.voice_conversion_to_file(
                        source_wav=Path(source_audio_path),
                        target_wav=Path(reference_audio_path),
                        file_path=Path(request.output_audio_path),
                    )
                except Exception as inner_exc:  # noqa: BLE001
                    raise RuntimeError(f"神經式 VC 推論失敗: {inner_exc}") from exc
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"神經式 VC 推論失敗: {exc}") from exc

        if self.enable_post_tone_match or abs(self.clarity_amount) > self._eps:
            if on_progress:
                on_progress(84, "後處理：微調輸出音色...")
            try:
                details.update(
                    self._post_match_to_reference(
                        output_audio_path=request.output_audio_path,
                        reference_audio_path=request.reference_audio_path,
                        enable_pitch_match=self.enable_pitch_match,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                details["postprocess_warning"] = f"tone-match skipped: {exc}"

        details.update(self._finalize_output_audio(request.output_audio_path))

        if on_progress:
            on_progress(100, "完成")

        return ConversionResult(
            success=True,
            output_audio_path=request.output_audio_path,
            provider_name=self.provider_name,
            message=(
                "已完成神經式 VC "
                f"（{runtime.model_name.rsplit('/', maxsplit=1)[-1]} + cleaned conditioning）。"
            ),
            details=details,
        )

    def _convert_knnvc_to_file(
        self,
        tts,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
    ) -> dict[str, str]:
        import torch

        synthesizer = getattr(tts, "voice_converter", None)
        vc_model = getattr(synthesizer, "vc_model", None)
        vocoder_model = getattr(synthesizer, "vocoder_model", None)

        if synthesizer is None or vc_model is None or vocoder_model is None:
            raise RuntimeError("kNN-VC runtime is missing low-level model components")

        source_waveform, source_sample_rate = self._read_mono_audio(source_audio_path)
        reference_waveform, reference_sample_rate = self._read_mono_audio(reference_audio_path)

        reference_tensors, reference_meta = self._prepare_knn_reference_tensors(
            waveform=reference_waveform,
            sample_rate=reference_sample_rate,
        )
        matching_set, vad_used = self._build_knn_matching_set(
            vc_model=vc_model,
            reference_tensors=reference_tensors,
        )

        source_regions = (
            self._segment_speech_regions(
                waveform=source_waveform,
                sample_rate=source_sample_rate,
                min_duration_seconds=0.35,
                max_duration_seconds=self.knn_source_chunk_max_seconds,
                pad_ms=min(self.speech_pad_ms, 120),
            )
            if self.knn_source_chunking
            else [(0, source_waveform.size)]
        )

        output_sample_rate = int(getattr(synthesizer, "output_sample_rate", 16000))
        output_waveform = np.zeros(0, dtype=np.float32)
        source_cursor = 0
        original_wavlm_layer = getattr(getattr(vc_model, "config", None), "wavlm_layer", None)
        previous_segment_was_speech = False
        last_match_details: dict[str, str] = {}

        if self.knn_wavlm_layer is not None and original_wavlm_layer is not None:
            vc_model.config.wavlm_layer = self.knn_wavlm_layer

        try:
            for start, end in source_regions:
                if start > source_cursor:
                    silence_samples = int(round((start - source_cursor) / source_sample_rate * output_sample_rate))
                    if silence_samples > 0:
                        output_waveform = self._append_audio_segment(
                            base_waveform=output_waveform,
                            segment=np.zeros(silence_samples, dtype=np.float32),
                            sample_rate=output_sample_rate,
                            crossfade_ms=0,
                            allow_crossfade=False,
                        )
                        previous_segment_was_speech = False

                segment_waveform = source_waveform[start:end]
                if segment_waveform.size < max(1, int(source_sample_rate * 0.18)):
                    source_cursor = end
                    continue

                source_tensor = self._torch_audio_tensor(
                    waveform=segment_waveform,
                    sample_rate=source_sample_rate,
                )
                source_features = vc_model.get_features(source_tensor, vad_trigger_level=0.0)
                converted_features, match_details = self._match_knn_features(
                    vc_model=vc_model,
                    source_features=source_features,
                    matching_set=matching_set,
                )
                converted_features = self._smooth_knn_features(converted_features)
                synthesized = vocoder_model.inference(converted_features).squeeze()
                if isinstance(synthesized, torch.Tensor):
                    synthesized = synthesized.detach().cpu().numpy()
                output_waveform = self._append_audio_segment(
                    base_waveform=output_waveform,
                    segment=np.asarray(synthesized, dtype=np.float32).reshape(-1),
                    sample_rate=output_sample_rate,
                    crossfade_ms=self.knn_chunk_crossfade_ms,
                    allow_crossfade=previous_segment_was_speech,
                )
                previous_segment_was_speech = True
                last_match_details = match_details
                source_cursor = end

            if source_cursor < source_waveform.size:
                silence_samples = int(
                    round((source_waveform.size - source_cursor) / source_sample_rate * output_sample_rate)
                )
                if silence_samples > 0:
                    output_waveform = self._append_audio_segment(
                        base_waveform=output_waveform,
                        segment=np.zeros(silence_samples, dtype=np.float32),
                        sample_rate=output_sample_rate,
                        crossfade_ms=0,
                        allow_crossfade=False,
                    )
        finally:
            if self.knn_wavlm_layer is not None and original_wavlm_layer is not None:
                vc_model.config.wavlm_layer = original_wavlm_layer

        output_waveform = self._apply_fade(output_waveform, sample_rate=output_sample_rate)
        output_waveform = self._safe_normalize(output_waveform)
        sf.write(str(output_audio_path), output_waveform, output_sample_rate)

        return {
            "knn_reference_segments": str(reference_meta["segment_count"]),
            "knn_reference_pool_seconds": f"{reference_meta['pool_seconds']:.2f}",
            "knn_reference_vad": f"{vad_used:.2f}",
            "knn_source_chunks": str(len(source_regions)),
            "knn_source_chunking": "yes" if self.knn_source_chunking else "no",
            "knn_source_chunk_max_seconds": f"{self.knn_source_chunk_max_seconds:.2f}",
            "knn_chunk_crossfade_ms": str(self.knn_chunk_crossfade_ms),
            "knn_source_merge_gap_ms": str(self.speech_merge_gap_ms),
            "knn_topk": str(self.knn_topk),
            "knn_temporal_smoothing_window": str(self.knn_temporal_smoothing_window),
            "knn_temporal_smoothing_blend": f"{self.knn_temporal_smoothing_blend:.2f}",
            "knn_continuity_bias": f"{self.knn_continuity_bias:.2f}",
            "knn_distance_temperature": f"{self.knn_distance_temperature:.2f}",
            "knn_source_feature_blend": f"{self.knn_source_feature_blend:.2f}",
            "knn_target_vad_order": ",".join(f"{level:.1f}" for level in self.knn_target_vad_levels),
            "knn_wavlm_layer": (
                str(self.knn_wavlm_layer)
                if self.knn_wavlm_layer is not None
                else str(original_wavlm_layer)
            ),
            **last_match_details,
        }

    def _convert_mklvc_to_file(
        self,
        tts,
        source_audio_path: Path,
        reference_audio_path: Path,
        output_audio_path: Path,
    ) -> dict[str, str]:
        import torch

        synthesizer = getattr(tts, "voice_converter", None)
        vc_model = getattr(synthesizer, "vc_model", None)
        vocoder_model = getattr(synthesizer, "vocoder_model", None)

        if synthesizer is None or vc_model is None or vocoder_model is None:
            raise RuntimeError("MKL-VC runtime is missing low-level model components")

        source_waveform, source_sample_rate = self._read_mono_audio(source_audio_path)
        reference_waveform, reference_sample_rate = self._read_mono_audio(reference_audio_path)
        source_tensor = self._torch_audio_tensor(source_waveform, source_sample_rate)
        reference_tensor = self._torch_audio_tensor(reference_waveform, reference_sample_rate)
        reference_tensors, reference_meta = self._prepare_knn_reference_tensors(
            waveform=reference_waveform,
            sample_rate=reference_sample_rate,
        )

        original_wavlm_layer = getattr(getattr(vc_model, "config", None), "wavlm_layer", None)
        if original_wavlm_layer is not None:
            vc_model.config.wavlm_layer = self.mkl_wavlm_layer

        try:
            source_features = vc_model.get_features(source_tensor, vad_trigger_level=0.0)
            reference_features, vad_used = self._build_mkl_reference_features(
                vc_model=vc_model,
                reference_tensor=reference_tensor,
            )

            if int(reference_features.shape[0]) <= 5:
                fallback_details = self._convert_knnvc_to_file(
                    tts=tts,
                    source_audio_path=source_audio_path,
                    reference_audio_path=reference_audio_path,
                    output_audio_path=output_audio_path,
                )
                fallback_details["mkl_fallback"] = "reference feature pool too short; used knn conversion"
                return fallback_details

            sorted_indices = torch.argsort(source_features.std(dim=0), descending=True)
            source_numpy = source_features[:, sorted_indices].detach().cpu().numpy().astype(np.float64)
            reference_numpy = reference_features[:, sorted_indices].detach().cpu().numpy().astype(np.float64)
            effective_batch_size = self._resolved_mkl_batch_size(
                requested_batch_size=self.mkl_batch_size,
                reference_frame_count=int(reference_numpy.shape[0]),
            )
            transformed_numpy = self._apply_mkl_batched(
                source_embeddings=source_numpy,
                reference_embeddings=reference_numpy,
                batch_size=effective_batch_size,
            )

            mkl_features = source_features.clone()
            mkl_features[:, sorted_indices] = torch.from_numpy(transformed_numpy).to(
                device=source_features.device,
                dtype=source_features.dtype,
            )
            converted_features = mkl_features
            hybrid_note = "pure mkl"
            knn_vad_used: float | None = None
            if self.mkl_identity_blend > self._eps:
                try:
                    matching_set, knn_vad_used = self._build_knn_matching_set(
                        vc_model=vc_model,
                        reference_tensors=reference_tensors,
                    )
                    knn_features = vc_model.match(
                        source_features,
                        matching_set,
                        topk=self.knn_topk,
                    )
                    if getattr(knn_features, "dim", lambda: 0)() == 3:
                        knn_features = knn_features.squeeze(0)
                    converted_features = self._blend_feature_sequences(
                        primary_features=mkl_features,
                        identity_features=knn_features,
                        identity_blend=self.mkl_identity_blend,
                    )
                    hybrid_note = "mkl+knn identity blend"
                except Exception as exc:  # noqa: BLE001
                    hybrid_note = f"pure mkl (identity blend skipped: {exc})"
            synthesized = vocoder_model.inference(converted_features.unsqueeze(0)).squeeze()
            if isinstance(synthesized, torch.Tensor):
                synthesized = synthesized.detach().cpu().numpy()
        finally:
            if original_wavlm_layer is not None:
                vc_model.config.wavlm_layer = original_wavlm_layer

        output_sample_rate = int(getattr(synthesizer, "output_sample_rate", 16000))
        waveform = np.asarray(synthesized, dtype=np.float32).reshape(-1)
        waveform = self._apply_fade(waveform, sample_rate=output_sample_rate)
        waveform = self._safe_normalize(waveform)
        sf.write(str(output_audio_path), waveform, output_sample_rate)

        return {
            "mkl_batch_size": str(effective_batch_size),
            "mkl_hybrid_strategy": hybrid_note,
            "mkl_identity_blend": f"{self.mkl_identity_blend:.2f}",
            "mkl_reference_frames": str(int(reference_features.shape[0])),
            "mkl_reference_pool_seconds": f"{reference_meta['pool_seconds']:.2f}",
            "mkl_reference_segments": str(reference_meta["segment_count"]),
            "mkl_reference_vad": f"{vad_used:.2f}",
            "mkl_source_frames": str(int(source_features.shape[0])),
            "mkl_wavlm_layer": str(self.mkl_wavlm_layer),
            **(
                {"mkl_knn_reference_vad": f"{knn_vad_used:.2f}"}
                if knn_vad_used is not None
                else {}
            ),
        }

    def _prepare_model_inputs(
        self,
        request: ConversionRequest,
        work_dir: Path,
    ) -> tuple[Path, Path, dict[str, str]]:
        work_dir.mkdir(parents=True, exist_ok=True)
        keep_full_reference_pool = self._uses_retrieval_matching()
        retrieval_reference_seconds = self._resolved_retrieval_reference_seconds()

        source_prepared = self._prepare_source_audio(
            input_path=request.source_audio_path,
            output_path=work_dir / "prepared_source.wav",
        )
        reference_prepared = self._prepare_reference_audio(
            input_path=request.reference_audio_path,
            output_path=work_dir / "prepared_reference.wav",
            keep_full_speech_pool=keep_full_reference_pool,
            max_pool_duration_seconds=(retrieval_reference_seconds if keep_full_reference_pool else None),
        )

        details = {
            "source_original_seconds": f"{source_prepared.original_duration_seconds:.2f}",
            "source_prepared_seconds": f"{source_prepared.prepared_duration_seconds:.2f}",
            "source_active_ratio": f"{source_prepared.active_ratio:.2f}",
            "source_trim_applied": "yes" if source_prepared.trim_applied else "no",
            "reference_original_seconds": f"{reference_prepared.original_duration_seconds:.2f}",
            "reference_prepared_seconds": f"{reference_prepared.prepared_duration_seconds:.2f}",
            "reference_active_ratio": f"{reference_prepared.active_ratio:.2f}",
            "reference_trim_applied": "yes" if reference_prepared.trim_applied else "no",
            "reference_conditioning_seconds": (
                f"{reference_prepared.prepared_duration_seconds:.2f}"
                if keep_full_reference_pool
                else f"{self.reference_conditioning_seconds:.2f}"
            ),
        }
        if keep_full_reference_pool:
            details["reference_requested_pool_seconds"] = f"{retrieval_reference_seconds:.2f}"
            details["reference_preprocess_strategy"] = "full trimmed speech pool for retrieval vc"
        else:
            details["reference_preprocess_strategy"] = "densest conditioning window"

        if source_prepared.note:
            details["source_preprocess_note"] = source_prepared.note
        if reference_prepared.note:
            details["reference_preprocess_note"] = reference_prepared.note

        if source_prepared.active_ratio < 0.35:
            details["source_warning"] = "source clip contains long silence; tighter pacing usually improves similarity"
        if keep_full_reference_pool and reference_prepared.prepared_duration_seconds < 8.0:
            details["reference_warning"] = "retrieval-based VC usually benefits from a longer reference pool"

        return source_prepared.path, reference_prepared.path, details

    def _prepare_source_audio(self, input_path: Path, output_path: Path) -> _PreparedAudio:
        waveform, sample_rate = self._read_mono_audio(input_path)
        original_duration_seconds = waveform.size / float(sample_rate)
        trimmed, trim_meta = self._trim_to_speech_region(waveform=waveform, sample_rate=sample_rate)
        prepared = self._normalize_for_model(trimmed)
        prepared = self._apply_fade(prepared, sample_rate=sample_rate)
        sf.write(str(output_path), prepared, sample_rate)

        return _PreparedAudio(
            path=output_path,
            sample_rate=sample_rate,
            original_duration_seconds=original_duration_seconds,
            prepared_duration_seconds=prepared.size / float(sample_rate),
            active_ratio=float(trim_meta["active_ratio"]),
            trim_applied=bool(trim_meta["trim_applied"]),
            note="trimmed source edges" if bool(trim_meta["trim_applied"]) else "",
        )

    def _prepare_reference_audio(
        self,
        input_path: Path,
        output_path: Path,
        keep_full_speech_pool: bool = False,
        max_pool_duration_seconds: float | None = None,
    ) -> _PreparedAudio:
        waveform, sample_rate = self._read_mono_audio(input_path)
        original_duration_seconds = waveform.size / float(sample_rate)
        trimmed, trim_meta = self._trim_to_speech_region(waveform=waveform, sample_rate=sample_rate)
        if keep_full_speech_pool:
            if max_pool_duration_seconds is not None:
                conditioned, conditioning_meta = self._extract_reference_speech_pool(
                    waveform=trimmed,
                    sample_rate=sample_rate,
                    max_duration_seconds=max_pool_duration_seconds,
                )
            else:
                conditioned = trimmed
                conditioning_meta = {"window_applied": False, "pool_applied": False}
        else:
            conditioned, conditioning_meta = self._extract_reference_conditioning_window(
                waveform=trimmed,
                sample_rate=sample_rate,
                max_duration_seconds=self.reference_conditioning_seconds,
            )
        prepared = self._normalize_for_model(conditioned)
        prepared = self._apply_fade(prepared, sample_rate=sample_rate)
        sf.write(str(output_path), prepared, sample_rate)

        note_parts: list[str] = []
        if bool(trim_meta["trim_applied"]):
            note_parts.append("trimmed reference edges")
        if keep_full_speech_pool:
            if bool(conditioning_meta.get("pool_applied")):
                note_parts.append("selected retrieval speech pool")
            else:
                note_parts.append("kept full trimmed speech pool")
        elif bool(conditioning_meta["window_applied"]):
            note_parts.append("selected densest speech window")

        return _PreparedAudio(
            path=output_path,
            sample_rate=sample_rate,
            original_duration_seconds=original_duration_seconds,
            prepared_duration_seconds=prepared.size / float(sample_rate),
            active_ratio=float(trim_meta["active_ratio"]),
            trim_applied=bool(trim_meta["trim_applied"]),
            note=", ".join(note_parts),
        )

    def _prepare_knn_reference_tensors(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ):
        import torch

        regions = self._segment_speech_regions(
            waveform=waveform,
            sample_rate=sample_rate,
            min_duration_seconds=0.55,
            max_duration_seconds=3.8,
            pad_ms=min(self.speech_pad_ms, 120),
        )
        max_total_samples = int(round(sample_rate * self.knn_reference_max_seconds))
        remaining_samples = max_total_samples
        reference_tensors = []

        for start, end in regions:
            if remaining_samples <= 0:
                break
            region_end = min(end, start + remaining_samples)
            segment = waveform[start:region_end]
            if segment.size < max(1, int(sample_rate * 0.45)):
                continue
            reference_tensors.append(
                self._torch_audio_tensor(waveform=segment, sample_rate=sample_rate)
            )
            remaining_samples -= segment.size

        if not reference_tensors:
            fallback = waveform[:max_total_samples] if waveform.size > max_total_samples else waveform
            reference_tensors.append(
                self._torch_audio_tensor(waveform=fallback, sample_rate=sample_rate)
            )

        pool_seconds = float(sum(int(tensor.shape[-1]) for tensor in reference_tensors) / 16000.0)
        return reference_tensors, {
            "segment_count": len(reference_tensors),
            "pool_seconds": pool_seconds,
        }

    def _build_knn_matching_set(
        self,
        vc_model,
        reference_tensors,
    ):
        last_error: Exception | None = None

        for vad_level in self.knn_target_vad_levels:
            try:
                matching_set = vc_model.get_matching_set(reference_tensors, vad_trigger_level=vad_level)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

            if getattr(matching_set, "numel", lambda: 0)() <= 0:
                last_error = RuntimeError("empty kNN matching set")
                continue
            return matching_set, float(vad_level)

        raise RuntimeError(f"kNN-VC matching set build failed: {last_error}") from last_error

    def _build_mkl_reference_features(
        self,
        vc_model,
        reference_tensor,
    ):
        last_error: Exception | None = None

        for vad_level in self.mkl_target_vad_levels:
            try:
                features = vc_model.get_features(reference_tensor, vad_trigger_level=vad_level)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

            if int(getattr(features, "shape", (0,))[0]) <= 0:
                last_error = RuntimeError("empty MKL reference features")
                continue
            return features, float(vad_level)

        raise RuntimeError(f"MKL-VC reference feature build failed: {last_error}") from last_error

    def _resolved_mkl_batch_size(self, requested_batch_size: int, reference_frame_count: int) -> int:
        max_supported = max(2, reference_frame_count - 4)
        return max(2, min(int(requested_batch_size), max_supported))

    def _apply_mkl_batched(
        self,
        source_embeddings: np.ndarray,
        reference_embeddings: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        embedding_dim = int(source_embeddings.shape[1])
        transformed = np.zeros_like(source_embeddings, dtype=np.float64)

        for start in range(0, embedding_dim, batch_size):
            end = min(embedding_dim, start + batch_size)
            if end - start <= 1:
                transformed[:, start:end] = source_embeddings[:, start:end]
                continue
            transformed[:, start:end] = self._apply_mkl(
                source_embeddings=source_embeddings[:, start:end],
                reference_embeddings=reference_embeddings[:, start:end],
            )

        return transformed.astype(np.float32)

    def _blend_feature_sequences(
        self,
        primary_features,
        identity_features,
        identity_blend: float,
    ):
        blend = float(np.clip(identity_blend, 0.0, 1.0))
        if blend <= self._eps:
            return primary_features
        if blend >= 1.0:
            return identity_features
        return primary_features * (1.0 - blend) + identity_features * blend

    def _match_knn_features(
        self,
        *,
        vc_model,
        source_features,
        matching_set,
    ):
        import torch

        if not hasattr(vc_model, "fast_cosine_dist"):
            converted = vc_model.match(
                source_features,
                matching_set,
                topk=self.knn_topk,
            )
            return converted, {}

        query_seq = source_features.to(vc_model.device)
        synth_set = matching_set.to(vc_model.device)
        dists = vc_model.fast_cosine_dist(query_seq, synth_set)
        matched_features, center_indices = self._continuity_weighted_knn_match(
            dists=dists,
            synth_set=synth_set,
            topk=max(1, min(self.knn_topk, int(synth_set.shape[0]))),
        )

        if self.knn_source_feature_blend > self._eps:
            matched_features = self._blend_feature_sequences(
                primary_features=matched_features,
                identity_features=query_seq,
                identity_blend=self.knn_source_feature_blend,
            )

        if center_indices.numel() > 1:
            avg_index_jump = float(torch.mean(torch.abs(center_indices[1:] - center_indices[:-1])).item())
        else:
            avg_index_jump = 0.0
        unique_reference_frames = int(torch.unique(torch.round(center_indices).to(torch.int64)).numel())

        return matched_features.unsqueeze(0), {
            "knn_avg_reference_jump": f"{avg_index_jump:.2f}",
            "knn_unique_reference_frames": str(unique_reference_frames),
            "knn_matcher": "continuity-aware weighted knn",
        }

    def _continuity_weighted_knn_match(
        self,
        *,
        dists,
        synth_set,
        topk: int,
    ):
        import torch

        reference_frame_count = int(synth_set.shape[0])
        if reference_frame_count <= 0:
            raise RuntimeError("empty synthesis set for kNN matching")

        topk = max(1, min(int(topk), reference_frame_count))
        ref_positions = torch.arange(reference_frame_count, device=dists.device, dtype=dists.dtype)
        normalized_denominator = max(1, reference_frame_count - 1)
        prev_center = None
        out_features = []
        center_indices = []

        for frame_idx in range(int(dists.shape[0])):
            frame_dists = dists[frame_idx]
            penalized = frame_dists
            if prev_center is not None and self.knn_continuity_bias > self._eps:
                continuity_penalty = torch.abs(ref_positions - prev_center) / float(normalized_denominator)
                penalized = penalized + continuity_penalty * self.knn_continuity_bias

            best = penalized.topk(k=topk, largest=False, dim=-1)
            candidate_indices = best.indices
            candidate_dists = frame_dists[candidate_indices]
            weights = torch.softmax(-candidate_dists / self.knn_distance_temperature, dim=0)
            weighted_features = torch.sum(synth_set[candidate_indices] * weights[:, None], dim=0)
            center = torch.sum(candidate_indices.to(dists.dtype) * weights)

            out_features.append(weighted_features)
            center_indices.append(center)
            prev_center = center.detach()

        return torch.stack(out_features, dim=0), torch.stack(center_indices, dim=0)

    def _smooth_knn_features(self, features):
        if self.knn_temporal_smoothing_window <= 1 or self.knn_temporal_smoothing_blend <= self._eps:
            return features

        import torch.nn.functional as F

        squeeze_batch = getattr(features, "dim", lambda: 0)() == 3
        feature_seq = features.squeeze(0) if squeeze_batch else features
        if int(getattr(feature_seq, "shape", (0,))[0]) <= 2:
            return features

        window = self.knn_temporal_smoothing_window
        if window % 2 == 0:
            window += 1
        window = max(3, min(window, int(feature_seq.shape[0]) | 1))
        if window <= 1:
            return features

        seq = feature_seq.T.unsqueeze(0)
        pad = window // 2
        padded = F.pad(seq, (pad, pad), mode="replicate")
        smoothed = F.avg_pool1d(padded, kernel_size=window, stride=1).squeeze(0).T
        blended = self._blend_feature_sequences(
            primary_features=feature_seq,
            identity_features=smoothed,
            identity_blend=self.knn_temporal_smoothing_blend,
        )
        return blended.unsqueeze(0) if squeeze_batch else blended

    def _append_audio_segment(
        self,
        *,
        base_waveform: np.ndarray,
        segment: np.ndarray,
        sample_rate: int,
        crossfade_ms: int,
        allow_crossfade: bool,
    ) -> np.ndarray:
        addition = np.asarray(segment, dtype=np.float32).reshape(-1)
        if addition.size == 0:
            return np.asarray(base_waveform, dtype=np.float32).reshape(-1)

        existing = np.asarray(base_waveform, dtype=np.float32).reshape(-1)
        if existing.size == 0 or not allow_crossfade or crossfade_ms <= 0:
            return np.concatenate([existing, addition]).astype(np.float32)

        crossfade_samples = min(
            int(round(sample_rate * crossfade_ms / 1000.0)),
            existing.size,
            addition.size,
        )
        if crossfade_samples <= 1:
            return np.concatenate([existing, addition]).astype(np.float32)

        fade_out = np.linspace(1.0, 0.0, num=crossfade_samples, endpoint=True, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, num=crossfade_samples, endpoint=True, dtype=np.float32)
        mixed = existing[-crossfade_samples:] * fade_out + addition[:crossfade_samples] * fade_in
        return np.concatenate(
            [
                existing[:-crossfade_samples],
                mixed.astype(np.float32),
                addition[crossfade_samples:],
            ]
        ).astype(np.float32)

    def _apply_mkl(
        self,
        source_embeddings: np.ndarray,
        reference_embeddings: np.ndarray,
    ) -> np.ndarray:
        source_covariance = np.cov(source_embeddings, rowvar=False).astype(np.float64, copy=False)
        reference_covariance = np.cov(reference_embeddings, rowvar=False).astype(np.float64, copy=False)
        transport = self._mkl_transport_matrix(
            source_covariance=source_covariance,
            reference_covariance=reference_covariance,
        )
        source_mean = np.mean(source_embeddings, axis=0)
        reference_mean = np.mean(reference_embeddings, axis=0)
        transformed = (source_embeddings - source_mean) @ transport + reference_mean
        return np.real(transformed).astype(np.float64)

    def _mkl_transport_matrix(
        self,
        source_covariance: np.ndarray,
        reference_covariance: np.ndarray,
    ) -> np.ndarray:
        eps = 2.2204e-16
        source_eigvals, source_eigvecs = np.linalg.eigh(source_covariance)
        source_eigvals = np.clip(source_eigvals, a_min=0.0, a_max=None)
        source_root = np.diag(np.sqrt(source_eigvals + eps))
        inner = source_root @ source_eigvecs.T @ reference_covariance @ source_eigvecs @ source_root

        inner_eigvals, inner_eigvecs = np.linalg.eigh(inner)
        inner_eigvals = np.clip(inner_eigvals, a_min=0.0, a_max=None)
        inner_root = np.diag(np.sqrt(inner_eigvals + eps))
        source_root_inv = np.diag(1.0 / np.maximum(np.diag(source_root), eps))
        return (
            source_eigvecs
            @ source_root_inv
            @ inner_eigvecs
            @ inner_root
            @ inner_eigvecs.T
            @ source_root_inv
            @ source_eigvecs.T
        )

    def _post_match_to_reference(
        self,
        output_audio_path: Path,
        reference_audio_path: Path,
        enable_pitch_match: bool,
    ) -> dict[str, str]:
        output_wave, sample_rate = self._read_mono_audio(output_audio_path)
        reference_wave, reference_sample_rate = self._read_mono_audio(reference_audio_path)

        if reference_sample_rate != sample_rate:
            reference_wave = self._resample_linear(
                reference_wave,
                src_sample_rate=reference_sample_rate,
                dst_sample_rate=sample_rate,
            )

        details: dict[str, str] = {}

        if enable_pitch_match:
            pitch_shifted, pitch_details = self._match_pitch_median(
                waveform=output_wave,
                reference_waveform=reference_wave,
                sample_rate=sample_rate,
            )
            output_wave = pitch_shifted
            details.update(pitch_details)

        if self.enable_post_tone_match and self.tone_match_strength > self._eps:
            output_wave = self._match_spectral_envelope(
                waveform=output_wave,
                reference_waveform=reference_wave,
                strength=self.tone_match_strength,
            )
            details["tone_match_strength"] = f"{self.tone_match_strength:.2f}"

        if abs(self.clarity_amount) > self._eps:
            output_wave = self._apply_clarity_tilt(
                waveform=output_wave,
                sample_rate=sample_rate,
                clarity_amount=self.clarity_amount,
            )
            details["clarity_amount"] = f"{self.clarity_amount:.2f}"
            details["clarity_profile"] = "brighten" if self.clarity_amount > 0.0 else "soften"

        output_wave = self._safe_normalize(output_wave)
        sf.write(str(output_audio_path), output_wave, sample_rate)

        output_centroid = self._spectral_centroid(output_wave, sample_rate)
        reference_centroid = self._spectral_centroid(reference_wave, sample_rate)
        details["post_output_centroid_hz"] = f"{output_centroid:.1f}"
        details["reference_centroid_hz"] = f"{reference_centroid:.1f}"
        return details

    def _finalize_output_audio(self, output_audio_path: Path) -> dict[str, str]:
        waveform, sample_rate = self._read_mono_audio(output_audio_path)
        peak_before = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        finalized = self._safe_normalize(waveform)
        peak_after = float(np.max(np.abs(finalized))) if finalized.size else 0.0
        sf.write(str(output_audio_path), finalized, sample_rate)
        return {
            "output_peak_before_finalize": f"{peak_before:.3f}",
            "output_peak_after_finalize": f"{peak_after:.3f}",
        }

    def _read_mono_audio(self, path: Path) -> tuple[np.ndarray, int]:
        waveform, sample_rate = sf.read(str(path), always_2d=True)
        mono = waveform.mean(axis=1, dtype=np.float64).astype(np.float32)
        mono = mono - float(np.mean(mono))
        return mono, int(sample_rate)

    def _normalize_for_model(self, waveform: np.ndarray) -> np.ndarray:
        if waveform.size == 0:
            return waveform.astype(np.float32)

        normalized = waveform.astype(np.float32) - float(np.mean(waveform))
        rms = float(np.sqrt(np.mean(np.square(normalized)) + self._eps))
        if rms > self._eps:
            gain = float(np.clip(0.11 / rms, 0.4, 4.0))
            normalized = normalized * gain

        peak = float(np.max(np.abs(normalized)))
        if peak > 0.92:
            normalized = normalized * (0.92 / peak)

        return normalized.astype(np.float32)

    def _apply_fade(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        fade_samples = min(max(1, int(sample_rate * 0.015)), waveform.size // 2)
        if fade_samples <= 1:
            return waveform.astype(np.float32)

        faded = waveform.astype(np.float32).copy()
        fade_in = np.linspace(0.0, 1.0, num=fade_samples, endpoint=True, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, num=fade_samples, endpoint=True, dtype=np.float32)
        faded[:fade_samples] *= fade_in
        faded[-fade_samples:] *= fade_out
        return faded

    def _trim_to_speech_region(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        analysis = self._speech_activity_profile(waveform=waveform, sample_rate=sample_rate)
        active = analysis["active_mask"]
        active_ratio = float(np.mean(active.astype(np.float32))) if active.size else 0.0

        if active.size == 0 or not np.any(active):
            return waveform.astype(np.float32), {
                "active_ratio": active_ratio,
                "trim_applied": False,
            }

        first_active = int(np.argmax(active))
        last_active = int(active.size - 1 - np.argmax(active[::-1]))
        pad = int(sample_rate * self.speech_pad_ms / 1000.0)
        hop_length = int(analysis["hop_length"])
        frame_length = int(analysis["frame_length"])

        start = max(0, first_active * hop_length - pad)
        end = min(waveform.size, last_active * hop_length + frame_length + pad)

        if start <= 0 and end >= waveform.size:
            return waveform.astype(np.float32), {
                "active_ratio": active_ratio,
                "trim_applied": False,
            }

        trimmed = waveform[start:end].astype(np.float32)
        if trimmed.size < max(1, int(sample_rate * 0.6)):
            return waveform.astype(np.float32), {
                "active_ratio": active_ratio,
                "trim_applied": False,
            }

        return trimmed, {
            "active_ratio": active_ratio,
            "trim_applied": True,
        }

    def _extract_reference_conditioning_window(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        max_duration_seconds: float,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        max_samples = max(1, int(round(sample_rate * max_duration_seconds)))
        if waveform.size <= max_samples:
            return waveform.astype(np.float32), {
                "window_applied": False,
            }

        analysis = self._speech_activity_profile(waveform=waveform, sample_rate=sample_rate)
        frame_rms = analysis["frame_rms"]
        active_mask = analysis["active_mask"].astype(np.float32)
        frame_length = int(analysis["frame_length"])
        hop_length = int(analysis["hop_length"])

        if frame_rms.size == 0:
            return waveform[:max_samples].astype(np.float32), {
                "window_applied": True,
            }

        energy_scale = float(np.percentile(frame_rms, 90)) + self._eps
        score = active_mask + np.clip(frame_rms / energy_scale, 0.0, 1.5).astype(np.float32) * 0.35

        if max_samples <= frame_length:
            window_frames = 1
        else:
            window_frames = int(np.ceil((max_samples - frame_length) / hop_length)) + 1
        window_frames = max(1, min(window_frames, score.size))

        window_scores = np.convolve(
            score,
            np.ones(window_frames, dtype=np.float32),
            mode="valid",
        )
        best_frame = int(np.argmax(window_scores))
        start = best_frame * hop_length
        end = min(waveform.size, start + max_samples)
        extracted = waveform[start:end].astype(np.float32)

        return extracted, {
            "window_applied": True,
        }

    def _extract_reference_speech_pool(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        max_duration_seconds: float,
    ) -> tuple[np.ndarray, dict[str, float | bool | int]]:
        max_samples = max(1, int(round(sample_rate * max_duration_seconds)))
        if waveform.size <= max_samples:
            return waveform.astype(np.float32), {
                "pool_applied": False,
                "segment_count": 1,
            }

        regions = self._segment_speech_regions(
            waveform=waveform,
            sample_rate=sample_rate,
            min_duration_seconds=0.55,
            max_duration_seconds=3.8,
            pad_ms=min(self.speech_pad_ms, 120),
        )
        if not regions:
            return waveform[:max_samples].astype(np.float32), {
                "pool_applied": True,
                "segment_count": 1,
            }

        candidates: list[tuple[float, int, int]] = []
        for start, end in regions:
            segment = waveform[start:end]
            if segment.size <= 0:
                continue
            duration_weight = segment.size / float(sample_rate)
            rms = float(np.sqrt(np.mean(np.square(segment.astype(np.float64))) + self._eps))
            candidates.append((duration_weight * rms, start, end))

        if not candidates:
            return waveform[:max_samples].astype(np.float32), {
                "pool_applied": True,
                "segment_count": 1,
            }

        remaining_samples = max_samples
        selected_regions: list[tuple[int, int]] = []
        for _score, start, end in sorted(candidates, key=lambda item: item[0], reverse=True):
            if remaining_samples <= 0:
                break
            region_end = min(end, start + remaining_samples)
            if region_end - start < max(1, int(sample_rate * 0.45)):
                continue
            selected_regions.append((start, region_end))
            remaining_samples -= region_end - start

        if not selected_regions:
            return waveform[:max_samples].astype(np.float32), {
                "pool_applied": True,
                "segment_count": 1,
            }

        pooled = np.concatenate(
            [waveform[start:end].astype(np.float32) for start, end in sorted(selected_regions)],
            axis=0,
        )
        if pooled.size > max_samples:
            pooled = pooled[:max_samples]
        return pooled.astype(np.float32), {
            "pool_applied": True,
            "segment_count": len(selected_regions),
        }

    def _speech_activity_profile(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> dict[str, np.ndarray | int | float]:
        frame_length = max(256, int(sample_rate * 0.03))
        hop_length = max(128, frame_length // 2)
        frame_rms = self._frame_rms(waveform=waveform, frame_length=frame_length, hop_length=hop_length)

        if frame_rms.size == 0:
            return {
                "frame_rms": frame_rms,
                "active_mask": np.zeros(0, dtype=bool),
                "frame_length": frame_length,
                "hop_length": hop_length,
                "threshold": 0.0,
            }

        speech_level = float(np.percentile(frame_rms, 92))
        mid_level = float(np.percentile(frame_rms, 65))
        noise_level = float(np.percentile(frame_rms, 20))
        threshold = max(noise_level * 2.5, mid_level * 0.45, speech_level * 0.12, 0.0035)

        active_mask = frame_rms >= threshold
        active_mask = self._smooth_activity_mask(active_mask)

        return {
            "frame_rms": frame_rms,
            "active_mask": active_mask,
            "frame_length": frame_length,
            "hop_length": hop_length,
            "threshold": float(threshold),
        }

    def _frame_rms(
        self,
        waveform: np.ndarray,
        frame_length: int,
        hop_length: int,
    ) -> np.ndarray:
        if waveform.size == 0:
            return np.zeros(0, dtype=np.float32)

        rms_values: list[float] = []
        for start in range(0, waveform.size, hop_length):
            frame = waveform[start : start + frame_length]
            if frame.size == 0:
                continue
            rms_values.append(float(np.sqrt(np.mean(np.square(frame)) + self._eps)))
        return np.asarray(rms_values, dtype=np.float32)

    def _smooth_activity_mask(self, active_mask: np.ndarray) -> np.ndarray:
        if active_mask.size < 3:
            return active_mask.astype(bool)

        bridge_kernel = np.ones(5, dtype=np.int16)
        bridged = np.convolve(active_mask.astype(np.int16), bridge_kernel, mode="same") >= 2
        solid = np.convolve(bridged.astype(np.int16), np.ones(7, dtype=np.int16), mode="same") >= 3
        return solid.astype(bool)

    def _segment_speech_regions(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        min_duration_seconds: float,
        max_duration_seconds: float,
        pad_ms: int,
    ) -> list[tuple[int, int]]:
        analysis = self._speech_activity_profile(waveform=waveform, sample_rate=sample_rate)
        active = np.asarray(analysis["active_mask"], dtype=bool)
        if active.size == 0 or not np.any(active):
            return [(0, waveform.size)]

        hop_length = int(analysis["hop_length"])
        frame_length = int(analysis["frame_length"])
        pad = max(0, int(sample_rate * pad_ms / 1000.0))
        merge_gap = max(0, int(sample_rate * self.speech_merge_gap_ms / 1000.0))
        min_samples = max(1, int(round(sample_rate * min_duration_seconds)))
        max_samples = max(min_samples, int(round(sample_rate * max_duration_seconds)))
        merged_regions: list[tuple[int, int]] = []

        frame_index = 0
        while frame_index < active.size:
            if not active[frame_index]:
                frame_index += 1
                continue

            start_frame = frame_index
            while frame_index < active.size and active[frame_index]:
                frame_index += 1
            end_frame = frame_index - 1

            start_sample = max(0, start_frame * hop_length - pad)
            end_sample = min(waveform.size, end_frame * hop_length + frame_length + pad)
            if end_sample <= start_sample:
                continue

            start_sample, end_sample = self._expand_region_to_min_duration(
                start_sample=start_sample,
                end_sample=end_sample,
                min_samples=min_samples,
                max_samples=waveform.size,
            )

            if merged_regions and start_sample <= merged_regions[-1][1] + merge_gap:
                previous_start, previous_end = merged_regions[-1]
                merged_regions[-1] = (previous_start, max(previous_end, end_sample))
            else:
                merged_regions.append((start_sample, end_sample))

        if not merged_regions:
            return [(0, waveform.size)]

        regions: list[tuple[int, int]] = []
        for start_sample, end_sample in merged_regions:
            cursor = start_sample
            while cursor < end_sample:
                chunk_end = min(end_sample, cursor + max_samples)
                remaining_samples = end_sample - chunk_end
                if 0 < remaining_samples < min_samples:
                    chunk_end = end_sample
                if chunk_end - cursor < min_samples:
                    if regions and cursor <= regions[-1][1] + merge_gap:
                        previous_start, _previous_end = regions[-1]
                        regions[-1] = (previous_start, end_sample)
                    else:
                        expanded_start, expanded_end = self._expand_region_to_min_duration(
                            start_sample=cursor,
                            end_sample=end_sample,
                            min_samples=min_samples,
                            max_samples=waveform.size,
                        )
                        regions.append((expanded_start, expanded_end))
                    break
                regions.append((cursor, chunk_end))
                cursor = chunk_end

        return regions or [(0, waveform.size)]

    def _expand_region_to_min_duration(
        self,
        *,
        start_sample: int,
        end_sample: int,
        min_samples: int,
        max_samples: int,
    ) -> tuple[int, int]:
        region_length = end_sample - start_sample
        if region_length >= min_samples:
            return start_sample, end_sample

        deficit = min_samples - region_length
        expand_left = deficit // 2
        expand_right = deficit - expand_left
        expanded_start = max(0, start_sample - expand_left)
        expanded_end = min(max_samples, end_sample + expand_right)

        if expanded_end - expanded_start < min_samples:
            if expanded_start == 0:
                expanded_end = min(max_samples, min_samples)
            elif expanded_end == max_samples:
                expanded_start = max(0, max_samples - min_samples)

        return expanded_start, expanded_end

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

    def _torch_audio_tensor(self, waveform: np.ndarray, sample_rate: int):
        import torch

        resampled = self._resample_linear(
            waveform=waveform.astype(np.float32),
            src_sample_rate=sample_rate,
            dst_sample_rate=16000,
        )
        return torch.from_numpy(resampled).unsqueeze(0)

    def _match_pitch_median(
        self,
        waveform: np.ndarray,
        reference_waveform: np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, dict[str, str]]:
        details: dict[str, str] = {}
        try:
            import librosa
        except Exception as exc:  # noqa: BLE001
            details["pitch_match_skipped"] = f"librosa unavailable: {exc}"
            return waveform, details

        src_f0 = self._estimate_median_f0(waveform, sample_rate=sample_rate, librosa_mod=librosa)
        ref_f0 = self._estimate_median_f0(
            reference_waveform, sample_rate=sample_rate, librosa_mod=librosa
        )

        if src_f0 is None or ref_f0 is None:
            details["pitch_match_skipped"] = "insufficient voiced frames"
            return waveform, details

        semitone_shift = 12.0 * math.log2(ref_f0 / max(src_f0, self._eps))
        # Avoid aggressive chipmunk/robot effect.
        semitone_shift = float(np.clip(semitone_shift, -4.0, 4.0) * 0.72)

        if abs(semitone_shift) < 0.15:
            details["pitch_shift_semitones"] = "0.00"
            details["source_f0_hz"] = f"{src_f0:.1f}"
            details["reference_f0_hz"] = f"{ref_f0:.1f}"
            return waveform, details

        shifted = librosa.effects.pitch_shift(
            waveform.astype(np.float32),
            sr=sample_rate,
            n_steps=semitone_shift,
        ).astype(np.float32)
        details["pitch_shift_semitones"] = f"{semitone_shift:.2f}"
        details["source_f0_hz"] = f"{src_f0:.1f}"
        details["reference_f0_hz"] = f"{ref_f0:.1f}"
        return shifted, details

    def _estimate_median_f0(self, waveform: np.ndarray, sample_rate: int, librosa_mod) -> float | None:
        if waveform.size < sample_rate // 2:
            return None

        f0, _, _ = librosa_mod.pyin(
            waveform.astype(np.float32),
            fmin=librosa_mod.note_to_hz("C2"),
            fmax=librosa_mod.note_to_hz("C6"),
            sr=sample_rate,
            frame_length=2048,
            hop_length=256,
        )
        valid = f0[~np.isnan(f0)]
        if valid.size < 12:
            return None
        return float(np.median(valid))

    def _match_spectral_envelope(
        self,
        waveform: np.ndarray,
        reference_waveform: np.ndarray,
        strength: float,
    ) -> np.ndarray:
        source_spectrum, original_size = self._stft(waveform)
        reference_spectrum, _ = self._stft(reference_waveform)

        source_magnitude = np.abs(source_spectrum)
        source_phase = np.exp(1j * np.angle(source_spectrum))
        reference_magnitude = np.abs(reference_spectrum)

        source_env = self._long_term_log_envelope(source_magnitude)
        reference_env = self._long_term_log_envelope(reference_magnitude)
        ratio = np.exp((reference_env - source_env) * strength)
        ratio = self._smooth_1d(ratio, kernel_size=35)
        ratio = np.clip(ratio, 0.35, 2.85)

        target_magnitude = source_magnitude * ratio[:, np.newaxis]
        target_spectrum = target_magnitude * source_phase
        return self._istft(target_spectrum, original_size=original_size)

    def _apply_clarity_tilt(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        clarity_amount: float,
    ) -> np.ndarray:
        if waveform.size < 16 or abs(clarity_amount) <= self._eps:
            return waveform.astype(np.float32)

        spectrum = np.fft.rfft(waveform.astype(np.float64))
        freqs = np.fft.rfftfreq(waveform.size, d=1.0 / sample_rate)
        transition = np.clip((freqs - 1200.0) / 2800.0, 0.0, 1.0).astype(np.float32)

        if clarity_amount >= 0.0:
            emphasis = 1.0 + transition * (0.55 * float(clarity_amount))
            emphasis *= 1.0 - (1.0 - transition) * (0.06 * float(clarity_amount))
        else:
            softness = float(-clarity_amount)
            emphasis = 1.0 - transition * (0.35 * softness)
            emphasis *= 1.0 + (1.0 - transition) * (0.04 * softness)

        adjusted = np.fft.irfft(spectrum * np.clip(emphasis, 0.65, 1.75), n=waveform.size).real
        return adjusted.astype(np.float32)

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

        return np.stack(frames, axis=1), waveform.size

    def _istft(self, spectrum: np.ndarray, original_size: int) -> np.ndarray:
        frame_count = spectrum.shape[1]
        output_size = self._n_fft + (frame_count - 1) * self._hop_length
        window = np.hanning(self._n_fft).astype(np.float32)
        output = np.zeros(output_size, dtype=np.float64)
        norm = np.zeros(output_size, dtype=np.float64)

        for frame_idx in range(frame_count):
            start = frame_idx * self._hop_length
            frame = np.fft.irfft(spectrum[:, frame_idx], n=self._n_fft).real
            output[start : start + self._n_fft] += frame * window
            norm[start : start + self._n_fft] += window * window

        output = output / np.maximum(norm, self._eps)
        return output[:original_size].astype(np.float32)

    def _long_term_log_envelope(self, magnitude: np.ndarray) -> np.ndarray:
        mean_spectrum = np.mean(magnitude, axis=1) + self._eps
        log_env = np.log(mean_spectrum)
        return self._smooth_1d(log_env.astype(np.float32), kernel_size=81).astype(np.float32)

    def _smooth_1d(self, array: np.ndarray, kernel_size: int) -> np.ndarray:
        size = max(3, int(kernel_size))
        if size % 2 == 0:
            size += 1
        kernel = np.ones(size, dtype=np.float32) / size
        padded = np.pad(array, (size // 2, size // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid").astype(np.float32)

    def _safe_normalize(self, waveform: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak < self._eps or peak <= 0.98:
            return waveform.astype(np.float32)
        return (waveform / peak * 0.98).astype(np.float32)

    def _spectral_centroid(self, waveform: np.ndarray, sample_rate: int) -> float:
        spectrum = np.abs(np.fft.rfft(waveform.astype(np.float64)))
        freqs = np.fft.rfftfreq(waveform.size, d=1.0 / sample_rate)
        denom = float(np.sum(spectrum)) + self._eps
        return float(np.sum(freqs * spectrum) / denom)

    def _load_model(self, on_progress: ProgressCallback | None = None):
        if self._tts is not None and self._runtime is not None:
            return self._tts, self._runtime

        if on_progress:
            on_progress(15, "檢查 neural 依賴...")

        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            raise NeuralProviderDependencyError(
                "找不到 torch。請先執行 `uv sync --extra dev --extra neural`。",
                install_hint="uv sync --extra dev --extra neural",
            ) from exc

        try:
            from TTS.api import TTS
        except Exception as exc:  # noqa: BLE001
            raise NeuralProviderDependencyError(
                "找不到 Coqui TTS（voice conversion models）。請先執行 "
                "`uv sync --extra dev --extra neural`。\n"
                f"原始錯誤: {exc}",
                install_hint="uv sync --extra dev --extra neural",
            ) from exc

        use_gpu = bool(self.prefer_gpu and torch.cuda.is_available())
        device = "cuda" if use_gpu else "cpu"
        backend_model_name = self._backend_model_name_for_requested_model(self.model_name)

        if on_progress:
            on_progress(35, f"載入模型 {self.model_name}（{device}）...")

        try:
            tts = TTS(model_name=backend_model_name, progress_bar=False)
            self._move_tts_runtime_to_device(tts=tts, device=device)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"VC 模型載入失敗: {exc}\n"
                "提示: 第一次載入會下載模型，請確認網路可用。"
            ) from exc

        self._tts = tts
        self._runtime = _RuntimeContext(
            model_name=self.model_name,
            device=device,
            backend_model_name=(backend_model_name if backend_model_name != self.model_name else None),
        )
        return self._tts, self._runtime

    def _move_tts_runtime_to_device(self, tts, device: str) -> None:
        tts.to(device)

        synthesizer = getattr(tts, "voice_converter", None)
        if synthesizer is not None:
            setattr(synthesizer, "use_cuda", device.startswith("cuda"))
            vc_model = getattr(synthesizer, "vc_model", None)
            if vc_model is not None:
                vc_model.to(device)
            vocoder_model = getattr(synthesizer, "vocoder_model", None)
            if vocoder_model is not None:
                vocoder_model.to(device)

    def _provider_name_from_model(self, model_name: str) -> str:
        model_short_name = model_name.rsplit("/", maxsplit=1)[-1]
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in model_short_name.lower())
        return f"neural_{safe_name}"

    def _backend_model_name_for_requested_model(self, model_name: str) -> str:
        if self._is_mkl_model(model_name):
            return KNN_NEURAL_VC_MODEL
        return model_name

    def _is_knn_model(self, model_name: str | None = None) -> bool:
        active_model_name = self.model_name if model_name is None else model_name
        return active_model_name.rsplit("/", maxsplit=1)[-1].lower() == "knnvc"

    def _is_mkl_model(self, model_name: str | None = None) -> bool:
        active_model_name = self.model_name if model_name is None else model_name
        return active_model_name.rsplit("/", maxsplit=1)[-1].lower() == "mkl_vc"

    def _uses_retrieval_matching(self, model_name: str | None = None) -> bool:
        return self._is_knn_model(model_name) or self._is_mkl_model(model_name)

    def _resolved_retrieval_reference_seconds(self) -> float:
        return min(self.knn_reference_max_seconds, max(4.0, self.reference_conditioning_seconds))


def get_neural_runtime_status() -> NeuralRuntimeStatus:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return NeuralRuntimeStatus(
            torch_version="not-installed",
            cuda_available=False,
            cuda_version=None,
            device_count=0,
            device_names=(),
            error=str(exc),
        )

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_names = tuple(
        str(torch.cuda.get_device_name(index)) for index in range(device_count)
    )
    return NeuralRuntimeStatus(
        torch_version=str(torch.__version__),
        cuda_available=cuda_available,
        cuda_version=torch.version.cuda,
        device_count=device_count,
        device_names=device_names,
        error=None,
    )
