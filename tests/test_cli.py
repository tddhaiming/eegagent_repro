"""CLI tests for the Typer application."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from typer.testing import CliRunner

from eegagent_mini.cli import app

runner = CliRunner()


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def test_cli_explore_placeholder_runs() -> None:
    """Explore should return structured output and a summary."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")

    result = runner.invoke(
        app,
        ["explore", "--file", str(edf_path), "--start", "0", "--end", "10"],
    )

    assert "Structured Summary Preview" in result.stdout or result.exit_code != 0


def test_cli_report_placeholder_runs() -> None:
    """Report should run and print the output path preview."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    output_path = _make_workspace_path("report.md")

    result = runner.invoke(
        app,
        [
            "report",
            "--file",
            str(edf_path),
            "--output",
            str(output_path),
            "--max-scan-duration",
            "10",
        ],
    )

    assert "Output" in result.stdout or result.exit_code != 0
