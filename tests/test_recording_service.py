from __future__ import annotations

import numpy as np

from voice_mimic_app.services.recording_service import RecordingService, estimate_input_level


def test_estimate_input_level_increases_with_signal_strength() -> None:
    quiet = np.full((256, 1), 0.02, dtype=np.float32)
    loud = np.full((256, 1), 0.25, dtype=np.float32)

    assert estimate_input_level(quiet) < estimate_input_level(loud)
    assert 0.0 <= estimate_input_level(loud) <= 1.0


def test_meter_levels_snapshot_pads_with_silence() -> None:
    service = RecordingService()
    service._recent_levels.extend([0.2, 0.4, 0.6])  # noqa: SLF001

    snapshot = service.meter_levels_snapshot(sample_count=5)

    assert snapshot == (0.0, 0.0, 0.2, 0.4, 0.6)


def test_meter_levels_snapshot_returns_latest_window() -> None:
    service = RecordingService()
    service._recent_levels.extend([0.1, 0.2, 0.3, 0.4])  # noqa: SLF001

    snapshot = service.meter_levels_snapshot(sample_count=2)

    assert snapshot == (0.3, 0.4)
