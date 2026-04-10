"""Natural-language command parsing for eegagent-mini."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eegagent_mini.agent.schemas import ParsedCommand
from eegagent_mini.llm import OpenAICompatibleLLMClient, build_llm_client
from eegagent_mini.prompts import load_prompt_text


def _detect_intent(text: str) -> str | None:
    """Infer the command intent from the user text."""
    lowered = text.lower()
    if "report" in lowered:
        return "report"
    if "analyze" in lowered or "analyse" in lowered or "explore" in lowered:
        return "explore"
    return None


def _extract_file(text: str) -> str | None:
    """Extract an EDF file path from free text."""
    match = re.search(r"([\w./\\-]+\.edf)\b", text, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _extract_interval(text: str) -> tuple[float | None, float | None]:
    """Extract a simple time interval from free text."""
    lowered = text.lower()
    if "first minute" in lowered or "first 60 seconds" in lowered:
        return 0.0, 60.0

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*seconds?",
        lowered,
    )
    if match:
        return float(match.group(1)), float(match.group(2))

    return None, None


def _extract_output(text: str) -> str | None:
    """Extract an output path for reporting commands."""
    match = re.search(r"save it to\s+([\w./\\-]+\.md)\b", text, flags=re.IGNORECASE)
    return match.group(1) if match else None


def parse_rule_based_command(text: str) -> ParsedCommand:
    """Parse a small set of supported command patterns without using an LLM."""
    intent = _detect_intent(text)
    file_path = _extract_file(text)
    start, end = _extract_interval(text)
    use_llm = "with llm" in text.lower() or "use llm" in text.lower()
    output = _extract_output(text)

    if intent is None:
        raise ValueError("Could not determine intent. Supported intents are explore and report.")
    if file_path is None:
        raise ValueError("Could not determine EEG file path from the command text.")

    if intent == "explore":
        if start is None or end is None:
            raise ValueError("Explore commands require a start and end interval.")
        return ParsedCommand(
            intent="explore",
            file=file_path,
            start=start,
            end=end,
            use_llm=use_llm,
            parser_mode="rule_based",
        )

    return ParsedCommand(
        intent="report",
        file=file_path,
        start=start,
        end=end,
        use_llm=use_llm,
        output=output,
        max_scan_duration=end if end is not None else 120.0,
        parser_mode="rule_based",
    )


def parse_llm_command(
    text: str,
    *,
    model: str | None = None,
    config_path: str | None = None,
) -> ParsedCommand:
    """Parse a command via the optional LLM abstraction layer.

    The model must return JSON only.
    """
    llm_client = build_llm_client(config_path=config_path, model=model)
    if not isinstance(llm_client, OpenAICompatibleLLMClient):
        raise ValueError("LLM parser currently requires an OpenAI-compatible provider.")

    prompt_text = load_prompt_text("parser_prompt.txt")
    json_text = llm_client._request_text(  # noqa: SLF001
        prompt_text,
        f"Parse this EEG command into JSON only: {text}",
    )
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM parser did not return valid JSON.") from exc

    payload["parser_mode"] = "llm"
    return ParsedCommand.model_validate(payload)


def parse_command(
    text: str,
    *,
    use_llm_parser: bool = False,
    model: str | None = None,
    config_path: str | None = None,
) -> ParsedCommand:
    """Parse natural-language text into a structured command."""
    if use_llm_parser:
        return parse_llm_command(text, model=model, config_path=config_path)
    return parse_rule_based_command(text)
