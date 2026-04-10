"""Structured schemas for future LLM-based summarization and reporting.

Example:
    >>> payload = ExplorationSummaryInput(
    ...     file_info={"file_name": "sample.edf"},
    ...     aggregate_band_powers={"delta": 1.0, "theta": 0.5, "alpha": 0.2, "beta": 0.1},
    ...     aggregate_mean_correlation=0.82,
    ...     n_windows=6,
    ...     window_highlights=[],
    ... )
    >>> payload.file_info["file_name"]
    'sample.edf'
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ExplorationSummaryInput(BaseModel):
    """Structured input for exploration summarization."""

    file_info: dict[str, Any]
    aggregate_band_powers: dict[str, float]
    aggregate_mean_correlation: float | None
    n_windows: int
    window_highlights: list[dict[str, Any]] = Field(default_factory=list)


class ExplorationSummaryOutput(BaseModel):
    """Structured output for exploration summarization."""

    summary_text: str
    rationale: list[str] = Field(default_factory=list)


class ReportGenerationInput(BaseModel):
    """Structured input for report generation."""

    file_info: dict[str, Any]
    recording_info: dict[str, Any]
    background_activity_summary: str
    exploration_summary: str
    possible_abnormal_findings: list[dict[str, Any]] = Field(default_factory=list)
    aggregate_band_powers: dict[str, float] = Field(default_factory=dict)
    aggregate_mean_correlation: float | None = None


class ReportGenerationOutput(BaseModel):
    """Structured output for report generation."""

    background_activity_summary: str
    exploration_summary: str
    conclusion: str
    markdown_report: str | None = None
