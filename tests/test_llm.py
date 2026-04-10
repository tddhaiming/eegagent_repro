"""Tests for the offline-safe LLM abstraction layer."""

from __future__ import annotations

from eegagent_mini.llm.client import (
    MockLLMClient,
    OpenAICompatibleLLMClient,
    build_llm_client,
)
from eegagent_mini.llm.schemas import (
    ExplorationSummaryInput,
    ReportGenerationInput,
)


def test_mock_llm_client_returns_conservative_summary() -> None:
    """Mock client should produce deterministic conservative text."""
    client = MockLLMClient()
    result = client.summarize_exploration(
        ExplorationSummaryInput(
            file_info={"file_name": "sample.edf"},
            aggregate_band_powers={"delta": 1.0, "theta": 0.6, "alpha": 0.2, "beta": 0.1},
            aggregate_mean_correlation=0.7,
            n_windows=4,
            window_highlights=[],
        )
    )

    assert "suggests" in result.summary_text
    assert "diagnosis" in result.summary_text
    assert "delta_theta_dominance" in result.rationale


def test_mock_llm_client_generates_report_sections() -> None:
    """Mock client should return structured report text."""
    client = MockLLMClient()
    result = client.generate_report(
        ReportGenerationInput(
            file_info={"file_name": "sample.edf"},
            recording_info={"n_windows": 4},
            background_activity_summary="Background text.",
            exploration_summary="Exploration text.",
            possible_abnormal_findings=[],
            aggregate_band_powers={"delta": 1.0},
            aggregate_mean_correlation=0.8,
        )
    )

    assert result.background_activity_summary == "Background text."
    assert "diagnosis" in result.conclusion
    assert result.markdown_report is not None


def test_openai_compatible_client_skips_requests_by_default() -> None:
    """OpenAI-compatible client should not require network calls by default."""
    client = OpenAICompatibleLLMClient(
        api_key="test-key",
        base_url="http://localhost:1234/v1",
        model="test-model",
    )

    summary = client.summarize_exploration(
        ExplorationSummaryInput(
            file_info={"file_name": "sample.edf"},
            aggregate_band_powers={"delta": 0.1, "theta": 0.1, "alpha": 0.1, "beta": 0.1},
            aggregate_mean_correlation=None,
            n_windows=1,
            window_highlights=[],
        )
    )
    report = client.generate_report(
        ReportGenerationInput(
            file_info={"file_name": "sample.edf"},
            recording_info={"n_windows": 1},
            background_activity_summary="Background text.",
            exploration_summary="Exploration text.",
            possible_abnormal_findings=[],
            aggregate_band_powers={},
            aggregate_mean_correlation=None,
        )
    )

    assert "disabled" in summary.summary_text
    assert "disabled" in report.conclusion


def test_build_llm_client_supports_mock_provider(monkeypatch) -> None:
    """Config helper should build a mock client without network settings."""
    monkeypatch.setenv("EEGAGENT_LLM_PROVIDER", "mock")
    client = build_llm_client()
    assert isinstance(client, MockLLMClient)
