"""Tests for conservative reporting."""

from __future__ import annotations

from eegagent_mini.models import ExplorationResult, Finding, RecordingMetadata
from eegagent_mini.reporting import ConservativeReporter


def test_reporter_uses_conservative_language() -> None:
    """Reporter should avoid strong clinical wording."""
    exploration = ExplorationResult(
        metadata=RecordingMetadata(
            source_path="synthetic.edf",
            duration_seconds=30.0,
            channel_count=2,
        ),
        findings=[
            Finding(
                finding_id="high_amplitude:Fp1",
                category="amplitude",
                channel_names=["Fp1"],
                severity="moderate",
                summary="Channel Fp1 contains activity that suggests artifact and requires expert review.",
                evidence={"peak_abs_uv": 200.0},
            )
        ],
    )

    report = ConservativeReporter().build(exploration)

    assert "suggests" in report.impression
    assert "not diagnostic" in report.impression
    assert any("expert EEG review" in item for item in report.recommendations)
