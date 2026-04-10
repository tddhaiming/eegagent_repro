"""Structured models used across loading, exploration, and reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ChannelSignal:
    """In-memory representation of one EEG channel."""

    name: str
    sample_rate_hz: float
    samples_uv: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(slots=True)
class RecordingMetadata:
    """Metadata extracted from the recording source."""

    source_path: str
    duration_seconds: float
    channel_count: int
    start_datetime: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(slots=True)
class RecordingData:
    """Container for recording metadata and channel signals."""

    metadata: RecordingMetadata
    channels: list[ChannelSignal]


@dataclass(slots=True)
class Finding:
    """A structured exploratory finding."""

    finding_id: str
    category: str
    channel_names: list[str]
    severity: str
    summary: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return asdict(self)


@dataclass(slots=True)
class ExplorationResult:
    """Deterministic analysis output."""

    metadata: RecordingMetadata
    findings: list[Finding]
    quality_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "metadata": self.metadata.to_dict(),
            "findings": [finding.to_dict() for finding in self.findings],
            "quality_flags": self.quality_flags,
        }


@dataclass(slots=True)
class ReportResult:
    """Conservative report generated from an exploration result."""

    metadata: RecordingMetadata
    impression: str
    narrative: list[str]
    recommendations: list[str]
    findings: list[Finding]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "metadata": self.metadata.to_dict(),
            "impression": self.impression,
            "narrative": self.narrative,
            "recommendations": self.recommendations,
            "findings": [finding.to_dict() for finding in self.findings],
        }
