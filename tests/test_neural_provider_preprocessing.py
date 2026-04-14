from __future__ import annotations

import numpy as np
import soundfile as sf
import torch

from voice_mimic_app.services.providers.neural_provider import (
    KNN_NEURAL_VC_MODEL,
    MKL_NEURAL_VC_MODEL,
    NeuralVoiceConversionProvider,
    recommended_provider_overrides,
)


def _tone(sample_rate: int, duration_seconds: float, frequency_hz: float, amplitude: float) -> np.ndarray:
    t = np.linspace(0.0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * frequency_hz * t)).astype(np.float32)


def test_trim_to_speech_region_removes_edge_silence() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider()
    waveform = np.concatenate(
        [
            np.zeros(int(sample_rate * 0.7), dtype=np.float32),
            _tone(sample_rate, duration_seconds=1.0, frequency_hz=220.0, amplitude=0.24),
            np.zeros(int(sample_rate * 0.5), dtype=np.float32),
        ]
    )

    trimmed, meta = provider._trim_to_speech_region(waveform=waveform, sample_rate=sample_rate)

    assert bool(meta["trim_applied"]) is True
    assert trimmed.size < waveform.size
    assert trimmed.size > int(sample_rate * 1.0)


def test_extract_reference_conditioning_window_prefers_dense_speech() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider(reference_conditioning_seconds=3.0)
    quiet = _tone(sample_rate, duration_seconds=2.5, frequency_hz=220.0, amplitude=0.03)
    dense = _tone(sample_rate, duration_seconds=4.0, frequency_hz=220.0, amplitude=0.22)
    waveform = np.concatenate(
        [
            quiet,
            np.zeros(int(sample_rate * 0.25), dtype=np.float32),
            dense,
            np.zeros(int(sample_rate * 0.25), dtype=np.float32),
            quiet,
        ]
    )

    extracted, meta = provider._extract_reference_conditioning_window(
        waveform=waveform,
        sample_rate=sample_rate,
        max_duration_seconds=3.0,
    )

    full_rms = float(np.sqrt(np.mean(np.square(waveform)) + 1e-8))
    extracted_rms = float(np.sqrt(np.mean(np.square(extracted)) + 1e-8))

    assert bool(meta["window_applied"]) is True
    assert extracted.size <= int(sample_rate * 3.05)
    assert extracted_rms > full_rms * 1.45


def test_segment_speech_regions_splits_long_regions() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider()
    waveform = np.zeros(sample_rate * 8, dtype=np.float32)
    active_mask = np.array([False] * 3 + [True] * 50 + [False] * 3 + [True] * 8, dtype=bool)

    provider._speech_activity_profile = lambda waveform, sample_rate: {  # type: ignore[method-assign]
        "frame_rms": np.ones(active_mask.size, dtype=np.float32),
        "active_mask": active_mask,
        "frame_length": 1600,
        "hop_length": 800,
        "threshold": 0.01,
    }

    regions = provider._segment_speech_regions(
        waveform=waveform,
        sample_rate=sample_rate,
        min_duration_seconds=0.35,
        max_duration_seconds=2.0,
        pad_ms=120,
    )

    assert len(regions) >= 2
    assert all(end > start for start, end in regions)
    assert all((end - start) <= int(sample_rate * 2.05) for start, end in regions)


def test_segment_speech_regions_merges_short_nearby_bursts() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider(speech_merge_gap_ms=240)
    waveform = np.zeros(sample_rate * 4, dtype=np.float32)
    active_mask = np.array(
        [False] * 10 + [True] * 2 + [False] * 2 + [True] * 2 + [False] * 14,
        dtype=bool,
    )

    provider._speech_activity_profile = lambda waveform, sample_rate: {  # type: ignore[method-assign]
        "frame_rms": np.ones(active_mask.size, dtype=np.float32),
        "active_mask": active_mask,
        "frame_length": 1600,
        "hop_length": 800,
        "threshold": 0.01,
    }

    regions = provider._segment_speech_regions(
        waveform=waveform,
        sample_rate=sample_rate,
        min_duration_seconds=0.35,
        max_duration_seconds=2.0,
        pad_ms=120,
    )

    assert len(regions) == 1
    start, end = regions[0]
    assert end > start
    assert (end - start) >= int(sample_rate * 0.35)
    assert (end - start) < waveform.size


def test_prepare_reference_audio_can_keep_full_speech_pool(tmp_path) -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider(reference_conditioning_seconds=3.0)
    waveform = np.concatenate(
        [
            np.zeros(int(sample_rate * 0.4), dtype=np.float32),
            _tone(sample_rate, duration_seconds=7.0, frequency_hz=220.0, amplitude=0.2),
            np.zeros(int(sample_rate * 0.4), dtype=np.float32),
        ]
    )
    input_path = tmp_path / "reference.wav"
    sf.write(str(input_path), waveform, sample_rate)

    pooled = provider._prepare_reference_audio(
        input_path=input_path,
        output_path=tmp_path / "pooled.wav",
        keep_full_speech_pool=True,
    )
    windowed = provider._prepare_reference_audio(
        input_path=input_path,
        output_path=tmp_path / "windowed.wav",
        keep_full_speech_pool=False,
    )

    assert pooled.prepared_duration_seconds > windowed.prepared_duration_seconds * 1.8
    assert "full trimmed speech pool" in pooled.note
    assert "densest speech window" in windowed.note


def test_prepare_reference_audio_retrieval_pool_respects_duration_limit(tmp_path) -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider(reference_conditioning_seconds=9.0)
    waveform = np.concatenate(
        [
            np.zeros(int(sample_rate * 0.35), dtype=np.float32),
            _tone(sample_rate, duration_seconds=4.0, frequency_hz=210.0, amplitude=0.18),
            np.zeros(int(sample_rate * 0.30), dtype=np.float32),
            _tone(sample_rate, duration_seconds=4.2, frequency_hz=260.0, amplitude=0.22),
            np.zeros(int(sample_rate * 0.30), dtype=np.float32),
            _tone(sample_rate, duration_seconds=3.8, frequency_hz=190.0, amplitude=0.17),
        ]
    )
    input_path = tmp_path / "reference.wav"
    sf.write(str(input_path), waveform, sample_rate)

    pooled = provider._prepare_reference_audio(
        input_path=input_path,
        output_path=tmp_path / "limited_pool.wav",
        keep_full_speech_pool=True,
        max_pool_duration_seconds=5.0,
    )

    assert pooled.prepared_duration_seconds <= 5.05
    assert "retrieval speech pool" in pooled.note


def test_build_knn_matching_set_prefers_low_vad_then_escalates() -> None:
    class _FakeMatchingSet:
        def __init__(self, count: int) -> None:
            self._count = count

        def numel(self) -> int:
            return self._count

    class _FakeVCModel:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def get_matching_set(self, reference_tensors, vad_trigger_level: float):
            self.calls.append(float(vad_trigger_level))
            if vad_trigger_level < 3.0:
                raise RuntimeError("not selective enough")
            return _FakeMatchingSet(8)

    provider = NeuralVoiceConversionProvider()
    fake_model = _FakeVCModel()

    matching_set, used_vad = provider._build_knn_matching_set(fake_model, reference_tensors=[object()])

    assert matching_set.numel() == 8
    assert used_vad == 3.0
    assert fake_model.calls == [0.0, 1.0, 3.0]


def test_mkl_backend_resolves_to_knn_runtime() -> None:
    provider = NeuralVoiceConversionProvider(model_name=MKL_NEURAL_VC_MODEL)

    assert provider._backend_model_name_for_requested_model(MKL_NEURAL_VC_MODEL) == KNN_NEURAL_VC_MODEL
    assert provider._uses_retrieval_matching(MKL_NEURAL_VC_MODEL) is True
    assert provider._is_mkl_model(MKL_NEURAL_VC_MODEL) is True


def test_build_mkl_reference_features_prefers_low_vad() -> None:
    class _FakeFeatures:
        def __init__(self, frame_count: int) -> None:
            self.shape = (frame_count, 8)

    class _FakeVCModel:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def get_features(self, reference_tensor, vad_trigger_level: float):
            self.calls.append(float(vad_trigger_level))
            if vad_trigger_level > 0.0:
                raise RuntimeError("too aggressive")
            return _FakeFeatures(12)

    provider = NeuralVoiceConversionProvider(model_name=MKL_NEURAL_VC_MODEL)
    fake_model = _FakeVCModel()

    features, used_vad = provider._build_mkl_reference_features(fake_model, reference_tensor=object())

    assert features.shape == (12, 8)
    assert used_vad == 0.0
    assert fake_model.calls == [0.0]


def test_recommended_provider_overrides_for_mkl_biases_toward_reference_timbre() -> None:
    overrides = recommended_provider_overrides(
        MKL_NEURAL_VC_MODEL,
        timbre_closeness_ratio=0.60,
    )

    assert overrides["enable_post_tone_match"] is True
    assert round(float(overrides["tone_match_strength"]), 2) == 0.22
    assert round(float(overrides["mkl_identity_blend"]), 2) == 0.55


def test_recommended_provider_overrides_for_mkl_scale_with_slider() -> None:
    lower = recommended_provider_overrides(
        MKL_NEURAL_VC_MODEL,
        timbre_closeness_ratio=0.20,
    )
    higher = recommended_provider_overrides(
        MKL_NEURAL_VC_MODEL,
        timbre_closeness_ratio=0.90,
    )

    assert float(higher["tone_match_strength"]) > float(lower["tone_match_strength"])
    assert float(higher["mkl_identity_blend"]) > float(lower["mkl_identity_blend"])


def test_recommended_provider_overrides_support_advanced_timbre_boost() -> None:
    advanced = recommended_provider_overrides(
        MKL_NEURAL_VC_MODEL,
        timbre_closeness_ratio=1.30,
    )

    assert round(float(advanced["mkl_identity_blend"]), 2) > 0.75
    assert round(float(advanced["tone_match_strength"]), 2) > 0.34


def test_recommended_provider_overrides_include_clarity_amount() -> None:
    overrides = recommended_provider_overrides(
        MKL_NEURAL_VC_MODEL,
        timbre_closeness_ratio=0.60,
        clarity_amount=0.4,
    )

    assert round(float(overrides["clarity_amount"]), 2) == 0.40


def test_recommended_provider_overrides_for_knn_is_empty() -> None:
    assert recommended_provider_overrides(KNN_NEURAL_VC_MODEL) == {}


def test_apply_mkl_batched_preserves_shape() -> None:
    provider = NeuralVoiceConversionProvider()
    rng = np.random.default_rng(1234)
    source = rng.normal(size=(24, 8)).astype(np.float64)
    reference = rng.normal(size=(18, 8)).astype(np.float64)

    transformed = provider._apply_mkl_batched(
        source_embeddings=source,
        reference_embeddings=reference,
        batch_size=4,
    )

    assert transformed.shape == source.shape
    assert np.isfinite(transformed).all()


def test_blend_feature_sequences_interpolates_between_inputs() -> None:
    provider = NeuralVoiceConversionProvider()
    primary = np.full((3, 4), 2.0, dtype=np.float32)
    identity = np.full((3, 4), 6.0, dtype=np.float32)

    blended = provider._blend_feature_sequences(primary, identity, identity_blend=0.25)

    assert blended.shape == primary.shape
    assert np.allclose(blended, np.full((3, 4), 3.0, dtype=np.float32))


def test_smooth_knn_features_blends_temporal_neighbors() -> None:
    provider = NeuralVoiceConversionProvider(
        knn_temporal_smoothing_window=3,
        knn_temporal_smoothing_blend=0.5,
    )
    features = torch.tensor(
        [
            [[0.0, 0.0], [6.0, 6.0], [0.0, 0.0]],
        ],
        dtype=torch.float32,
    )

    smoothed = provider._smooth_knn_features(features)

    assert tuple(smoothed.shape) == tuple(features.shape)
    assert float(smoothed[0, 1, 0]) < float(features[0, 1, 0])
    assert float(smoothed[0, 0, 0]) > float(features[0, 0, 0])


def test_continuity_weighted_knn_match_reduces_large_reference_jumps() -> None:
    base_provider = NeuralVoiceConversionProvider(
        knn_topk=2,
        knn_continuity_bias=0.0,
        knn_distance_temperature=0.05,
    )
    continuity_provider = NeuralVoiceConversionProvider(
        knn_topk=2,
        knn_continuity_bias=1.2,
        knn_distance_temperature=0.05,
    )
    synth_set = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    large = 10.0
    dists = torch.tensor(
        [
            [0.0, 0.2, large, large, large, large, large, large, large, large],
            [large, 0.1, 0.2, large, large, large, large, large, large, 0.0],
            [0.0, large, 0.2, 0.1, large, large, large, large, large, large],
            [large, large, large, 0.1, 0.2, large, large, large, large, 0.0],
        ],
        dtype=torch.float32,
    )

    matched, base_center_indices = base_provider._continuity_weighted_knn_match(
        dists=dists,
        synth_set=synth_set,
        topk=2,
    )
    _matched_continuity, continuity_center_indices = continuity_provider._continuity_weighted_knn_match(
        dists=dists,
        synth_set=synth_set,
        topk=2,
    )

    assert tuple(matched.shape) == (4, 1)
    base_max_jump = float(torch.max(torch.abs(base_center_indices[1:] - base_center_indices[:-1])).item())
    continuity_max_jump = float(
        torch.max(torch.abs(continuity_center_indices[1:] - continuity_center_indices[:-1])).item()
    )
    assert continuity_max_jump < base_max_jump


def test_match_knn_features_blends_back_toward_source_content() -> None:
    class _FakeVCModel:
        device = "cpu"

        @staticmethod
        def fast_cosine_dist(source_feats, matching_pool):
            return torch.tensor(
                [
                    [0.0, 0.1, 1.0],
                    [1.0, 0.1, 0.0],
                ],
                dtype=torch.float32,
            )

    provider = NeuralVoiceConversionProvider(
        knn_topk=2,
        knn_continuity_bias=0.0,
        knn_distance_temperature=0.05,
        knn_source_feature_blend=0.5,
    )
    source_features = torch.tensor([[1.0], [3.0]], dtype=torch.float32)
    matching_set = torch.tensor([[10.0], [20.0], [30.0]], dtype=torch.float32)

    matched, details = provider._match_knn_features(
        vc_model=_FakeVCModel(),
        source_features=source_features,
        matching_set=matching_set,
    )

    assert tuple(matched.shape) == (1, 2, 1)
    assert "knn_avg_reference_jump" in details
    assert float(matched[0, 0, 0]) < 10.5
    assert float(matched[0, 1, 0]) < 18.5


def test_append_audio_segment_crossfades_boundary() -> None:
    provider = NeuralVoiceConversionProvider()
    base = np.ones(8, dtype=np.float32)
    segment = np.full(8, -1.0, dtype=np.float32)

    combined = provider._append_audio_segment(
        base_waveform=base,
        segment=segment,
        sample_rate=1000,
        crossfade_ms=4,
        allow_crossfade=True,
    )

    assert combined.shape[0] == 12
    assert -1.0 < float(combined[5]) < 1.0
    assert -1.0 < float(combined[6]) < 1.0


def test_apply_clarity_tilt_increases_centroid_for_positive_amount() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider()
    waveform = _tone(sample_rate, duration_seconds=1.0, frequency_hz=220.0, amplitude=0.18)
    waveform += _tone(sample_rate, duration_seconds=1.0, frequency_hz=1200.0, amplitude=0.04)

    brighter = provider._apply_clarity_tilt(
        waveform=waveform,
        sample_rate=sample_rate,
        clarity_amount=0.8,
    )

    assert provider._spectral_centroid(brighter, sample_rate) > provider._spectral_centroid(waveform, sample_rate)


def test_apply_clarity_tilt_decreases_centroid_for_negative_amount() -> None:
    sample_rate = 16000
    provider = NeuralVoiceConversionProvider()
    waveform = _tone(sample_rate, duration_seconds=1.0, frequency_hz=220.0, amplitude=0.18)
    waveform += _tone(sample_rate, duration_seconds=1.0, frequency_hz=1800.0, amplitude=0.05)

    softer = provider._apply_clarity_tilt(
        waveform=waveform,
        sample_rate=sample_rate,
        clarity_amount=-0.8,
    )

    assert provider._spectral_centroid(softer, sample_rate) < provider._spectral_centroid(waveform, sample_rate)
