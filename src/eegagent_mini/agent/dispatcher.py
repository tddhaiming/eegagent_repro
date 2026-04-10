"""Dispatcher from parsed commands to existing pipelines."""

from __future__ import annotations

from pathlib import Path

from eegagent_mini.agent.schemas import DispatchResult, ParsedCommand
from eegagent_mini.pipelines.exploration import run_exploration
from eegagent_mini.pipelines.reporting import run_reporting, write_report_markdown


def dispatch_command(command: ParsedCommand, *, model: str | None = None) -> DispatchResult:
    """Dispatch a parsed command to the appropriate pipeline."""
    if command.intent == "explore":
        if command.start is None or command.end is None:
            raise ValueError("Explore command is missing start or end.")
        result = run_exploration(
            command.file,
            start_sec=command.start,
            end_sec=command.end,
            window_sec=command.window,
            use_llm=command.use_llm,
            model=model,
        )
        return DispatchResult(
            intent="explore",
            mode_used=result.summary_mode,
            summary=result.summary,
            structured_preview={
                "file_info": result.file_info,
                "requested_interval": result.requested_interval,
                "n_windows": result.n_windows,
                "summary_mode": result.summary_mode,
            },
        )

    output_path = command.output or str(Path("data/reports/nl_report.md"))
    report = run_reporting(
        command.file,
        window_sec=command.window,
        max_scan_duration_sec=command.max_scan_duration or 120.0,
        use_llm=command.use_llm,
        model=model,
    )
    written_path = write_report_markdown(report, output_path)
    return DispatchResult(
        intent="report",
        mode_used=report.text_generation_mode,
        output_path=str(written_path),
        structured_preview={
            "file_info": report.file_info,
            "recording_info": report.recording_info,
            "n_possible_findings": len(report.possible_abnormal_findings),
            "text_generation_mode": report.text_generation_mode,
        },
    )
