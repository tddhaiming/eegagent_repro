"""Schemas for natural-language command parsing and dispatch."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ParsedCommand(BaseModel):
    """Structured representation of one parsed user command."""

    intent: Literal["explore", "report"]
    file: str
    start: float | None = None
    end: float | None = None
    use_llm: bool = False
    output: str | None = None
    max_scan_duration: float | None = None
    window: float = 10.0
    parser_mode: Literal["rule_based", "llm"] = "rule_based"


class DispatchResult(BaseModel):
    """Structured dispatch result for CLI presentation."""

    intent: Literal["explore", "report"]
    mode_used: str
    summary: str | None = None
    output_path: str | None = None
    structured_preview: dict = Field(default_factory=dict)
