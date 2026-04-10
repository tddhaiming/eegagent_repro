"""Minimal environment inspection script for LLM settings."""

from __future__ import annotations

import os

from dotenv import load_dotenv


def _mask_api_key(api_key: str | None) -> str:
    """Return a safely masked API key preview."""
    if not api_key:
        return "<missing>"
    return f"{api_key[:5]}..."


def main() -> int:
    """Load environment variables and print a safe summary."""
    load_dotenv()
    model = os.getenv("OPENAI_MODEL") or os.getenv("EEGAGENT_LLM_MODEL") or "<missing>"
    base_url = os.getenv("OPENAI_BASE_URL") or "<missing>"
    api_key = os.getenv("OPENAI_API_KEY")

    print(f"OPENAI_MODEL={model}")
    print(f"OPENAI_BASE_URL={base_url}")
    print(f"OPENAI_API_KEY={_mask_api_key(api_key)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
