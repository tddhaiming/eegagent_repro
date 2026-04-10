"""Future-facing interfaces for LLM-assisted extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from eegagent_mini.models import ExplorationResult, ReportResult


@dataclass(slots=True)
class LlmMessage:
    """A simple JSON-friendly chat message."""

    role: str
    content: str


class LlmProvider(Protocol):
    """Extension point for future OpenAI-compatible or Qwen-compatible backends."""

    def generate_structured_report(
        self,
        messages: list[LlmMessage],
        exploration: ExplorationResult,
    ) -> dict[str, Any]:
        """Generate a structured report payload from exploratory context."""


class DisabledLlmProvider:
    """Default placeholder used until an LLM backend is integrated."""

    def generate_structured_report(
        self,
        messages: list[LlmMessage],
        exploration: ExplorationResult,
    ) -> dict[str, Any]:
        """Fail explicitly because LLM integration is not enabled in this milestone."""
        raise NotImplementedError(
            "LLM integration is intentionally disabled in the current milestone."
        )


def merge_llm_report_stub(report: ReportResult) -> dict[str, Any]:
    """Return the current report as a future LLM handoff payload."""
    return report.to_dict()
