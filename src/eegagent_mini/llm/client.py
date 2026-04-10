"""LLM client abstractions for offline-safe development.

Example:
    >>> from eegagent_mini.llm.schemas import ExplorationSummaryInput
    >>> client = MockLLMClient()
    >>> output = client.summarize_exploration(
    ...     ExplorationSummaryInput(
    ...         file_info={"file_name": "sample.edf"},
    ...         aggregate_band_powers={"delta": 1.0, "theta": 0.5, "alpha": 0.2, "beta": 0.1},
    ...         aggregate_mean_correlation=0.7,
    ...         n_windows=3,
    ...         window_highlights=[],
    ...     )
    ... )
    >>> "suggests" in output.summary_text
    True
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv
import yaml

from eegagent_mini.llm.schemas import (
    ExplorationSummaryInput,
    ExplorationSummaryOutput,
    ReportGenerationInput,
    ReportGenerationOutput,
)


class LLMClient(ABC):
    """Generic client interface for future LLM-based text generation."""

    @abstractmethod
    def summarize_exploration(
        self,
        payload: ExplorationSummaryInput,
        prompt_text: str | None = None,
    ) -> ExplorationSummaryOutput:
        """Return a structured exploration summary."""

    @abstractmethod
    def generate_report(
        self,
        payload: ReportGenerationInput,
        prompt_text: str | None = None,
    ) -> ReportGenerationOutput:
        """Return structured report text sections."""


class MockLLMClient(LLMClient):
    """Local deterministic LLM stub for tests and offline development."""

    def summarize_exploration(
        self,
        payload: ExplorationSummaryInput,
        prompt_text: str | None = None,
    ) -> ExplorationSummaryOutput:
        """Return a conservative deterministic summary."""
        slow_power = payload.aggregate_band_powers.get("delta", 0.0) + payload.aggregate_band_powers.get("theta", 0.0)
        fast_power = payload.aggregate_band_powers.get("alpha", 0.0) + payload.aggregate_band_powers.get("beta", 0.0)
        parts: list[str] = []
        rationale: list[str] = []

        if slow_power > fast_power:
            parts.append("Mock LLM summary suggests relatively increased slow activity in the reviewed interval.")
            rationale.append("delta_theta_dominance")
        if payload.aggregate_band_powers.get("alpha", 0.0) > 0.0:
            parts.append("Alpha activity remains visible and may suggest some preserved background organization.")
            rationale.append("alpha_visible")
        if payload.aggregate_mean_correlation is not None and payload.aggregate_mean_correlation < 0.8:
            parts.append("Reduced left-right similarity may indicate possible asymmetry and requires expert review.")
            rationale.append("reduced_symmetry")
        if not parts:
            parts.append("Mock LLM summary did not identify a strong descriptive pattern in the provided exploration input.")
            rationale.append("no_dominant_pattern")

        parts.append("This text is supportive only and should not be interpreted as a diagnosis.")
        return ExplorationSummaryOutput(summary_text=" ".join(parts), rationale=rationale)

    def generate_report(
        self,
        payload: ReportGenerationInput,
        prompt_text: str | None = None,
    ) -> ReportGenerationOutput:
        """Return deterministic report text sections without network calls."""
        conclusion = (
            "This mock generated report suggests descriptive features that may warrant expert review. "
            "It should not be interpreted as a diagnosis."
        )
        markdown = "\n".join(
            [
                "# Mock Report",
                "",
                "## Background Activity Summary",
                payload.background_activity_summary,
                "",
                "## Exploration Summary",
                payload.exploration_summary,
                "",
                "## Conclusion",
                conclusion,
            ]
        )
        return ReportGenerationOutput(
            background_activity_summary=payload.background_activity_summary,
            exploration_summary=payload.exploration_summary,
            conclusion=conclusion,
            markdown_report=markdown,
        )


class OpenAICompatibleLLMClient(LLMClient):
    """Wrapper for an OpenAI-compatible API.

    This class is safe to construct offline. Network calls occur only if the
    public methods are invoked with `perform_request=True`.
    """

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        """Store connection settings for a future OpenAI-compatible backend."""
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def _extract_chat_text(self, response: object) -> str:
        """Extract text from a chat completions response."""
        choices = getattr(response, "choices", None)
        if not choices:
            return ""
        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        if message is None:
            return ""
        content = getattr(message, "content", "")
        return content if isinstance(content, str) else ""

    def _request_text(self, prompt_text: str, user_text: str) -> str:
        """Request text from an OpenAI-compatible backend with a fallback path."""
        combined_prompt = f"{prompt_text}\n\n{user_text}".strip()

        response = self._client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": combined_prompt}],
        )
        output_text = getattr(response, "output_text", "") or ""
        if output_text.strip():
            return output_text.strip()

        chat_response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": combined_prompt}],
        )
        chat_text = self._extract_chat_text(chat_response).strip()
        if chat_text:
            return chat_text

        return ""

    def summarize_exploration(
        self,
        payload: ExplorationSummaryInput,
        prompt_text: str | None = None,
        perform_request: bool = False,
    ) -> ExplorationSummaryOutput:
        """Return a summary or a safe stub when network use is disabled."""
        if not perform_request:
            return ExplorationSummaryOutput(
                summary_text=(
                    "OpenAI-compatible client configured, but request execution is disabled. "
                    "Use perform_request=True in a real integration path."
                ),
                rationale=["request_skipped"],
            )

        output_text = self._request_text(
            prompt_text or "",
            f"Summarize this EEG exploration payload conservatively: {payload.model_dump_json()}",
        )
        return ExplorationSummaryOutput(
            summary_text=output_text,
            rationale=["openai_compatible_response"],
        )

    def generate_report(
        self,
        payload: ReportGenerationInput,
        prompt_text: str | None = None,
        perform_request: bool = False,
    ) -> ReportGenerationOutput:
        """Return report text or a safe stub when network use is disabled."""
        if not perform_request:
            return ReportGenerationOutput(
                background_activity_summary=payload.background_activity_summary,
                exploration_summary=payload.exploration_summary,
                conclusion=(
                    "OpenAI-compatible client configured, but request execution is disabled. "
                    "Use perform_request=True in a real integration path."
                ),
                markdown_report=None,
            )

        output_text = self._request_text(
            prompt_text or "",
            f"Generate a conservative EEG report from: {payload.model_dump_json()}",
        )
        return ReportGenerationOutput(
            background_activity_summary=payload.background_activity_summary,
            exploration_summary=payload.exploration_summary,
            conclusion=output_text,
            markdown_report=output_text,
        )


def load_llm_settings(config_path: str | Path | None = None) -> dict[str, str]:
    """Load LLM settings from environment variables and optional YAML config."""
    load_dotenv()
    resolved_config_path = Path(
        config_path or os.getenv("EEGAGENT_CONFIG_PATH", "configs/default.yaml")
    )
    config_data: dict[str, object] = {}
    if resolved_config_path.exists():
        config_data = yaml.safe_load(resolved_config_path.read_text(encoding="utf-8")) or {}

    llm_config = config_data.get("llm", {}) if isinstance(config_data, dict) else {}
    if not isinstance(llm_config, dict):
        llm_config = {}

    return {
        "enabled": str(os.getenv("EEGAGENT_LLM_ENABLED", llm_config.get("enabled", ""))).lower(),
        "provider": str(os.getenv("EEGAGENT_LLM_PROVIDER", llm_config.get("provider", ""))),
        "api_key": str(os.getenv("OPENAI_API_KEY", llm_config.get("api_key", ""))),
        "base_url": str(os.getenv("OPENAI_BASE_URL", llm_config.get("base_url", ""))),
        "model": str(os.getenv("EEGAGENT_LLM_MODEL", llm_config.get("model", ""))),
    }


def build_llm_client(
    *,
    config_path: str | Path | None = None,
    model: str | None = None,
) -> LLMClient:
    """Build an LLM client from environment variables or YAML configuration."""
    settings = load_llm_settings(config_path=config_path)
    provider = settings["provider"].strip().lower()
    selected_model = model or settings["model"].strip()

    if provider in {"mock", "test"}:
        return MockLLMClient()
    if provider in {"openai", "openai_compatible", "openai-compatible"}:
        if not settings["api_key"].strip():
            raise ValueError("LLM mode requested but OPENAI_API_KEY is missing.")
        if not settings["base_url"].strip():
            raise ValueError("LLM mode requested but OPENAI_BASE_URL is missing.")
        if not selected_model:
            raise ValueError("LLM mode requested but no model was provided.")
        return OpenAICompatibleLLMClient(
            api_key=settings["api_key"],
            base_url=settings["base_url"],
            model=selected_model,
        )
    raise ValueError(
        "LLM mode requested but no valid provider was configured. "
        "Set EEGAGENT_LLM_PROVIDER to 'mock' or an OpenAI-compatible provider."
    )
