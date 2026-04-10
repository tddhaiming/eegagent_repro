"""Lightweight state helpers for future conversational agent support."""

from __future__ import annotations

from pydantic import BaseModel


class AgentState(BaseModel):
    """Placeholder state model for future multi-turn command handling."""

    last_command_text: str | None = None
