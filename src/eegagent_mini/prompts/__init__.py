"""Prompt assets and prompt-loading helpers for future LLM workflows."""

from pathlib import Path


def load_prompt_text(name: str) -> str:
    """Load a prompt file from the package prompts directory."""
    prompt_path = Path(__file__).resolve().parent / name
    return prompt_path.read_text(encoding="utf-8")


__all__ = ["load_prompt_text"]
