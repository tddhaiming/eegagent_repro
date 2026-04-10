"""Tests for rule-based exploration."""

from __future__ import annotations

from eegagent_mini.exploration import RuleBasedExplorer
from eegagent_mini.models import ChannelSignal, RecordingData, RecordingMetadata


def test_explorer_flags_low_variability_and_high_amplitude() -> None:
    """Explorer should emit findings for simple heuristic triggers."""
    recording = RecordingData(
        metadata=RecordingMetadata(
            source_path="synthetic.edf",
            duration_seconds=20.0,
            channel_count=2,
        ),
        channels=[
            ChannelSignal(name="Fp1", sample_rate_hz=256.0, samples_uv=[0.0] * 32),
            ChannelSignal(name="Fp2", sample_rate_hz=256.0, samples_uv=[0.0, 25.0, 175.0, -10.0]),
        ],
    )

    result = RuleBasedExplorer().analyze(recording)

    finding_ids = {finding.finding_id for finding in result.findings}
    assert "low_variability:Fp1" in finding_ids
    assert "high_amplitude:Fp2" in finding_ids


def test_explorer_adds_quality_flags_for_short_single_channel_recording() -> None:
    """Explorer should note major context limitations."""
    recording = RecordingData(
        metadata=RecordingMetadata(
            source_path="short.edf",
            duration_seconds=5.0,
            channel_count=1,
        ),
        channels=[
            ChannelSignal(name="C3", sample_rate_hz=256.0, samples_uv=[1.0, -1.0, 1.0, -1.0]),
        ],
    )

    result = RuleBasedExplorer().analyze(recording)

    assert len(result.quality_flags) == 2
