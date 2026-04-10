"""Typer command-line interface for eegagent-mini."""

from __future__ import annotations

from json import dumps
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from eegagent_mini.agent.dispatcher import dispatch_command
from eegagent_mini.agent.parser import parse_command
from eegagent_mini.pipelines.exploration import run_exploration
from eegagent_mini.pipelines.reporting import run_reporting, write_report_markdown

app = typer.Typer(
    help="Minimal EEGAgent scaffold with exploration and reporting commands."
)
console = Console()


@app.command()
def explore(
    file: Path = typer.Option(..., "--file", help="Path to an EEG file."),
    start: float = typer.Option(..., "--start", help="Start time in seconds."),
    end: float = typer.Option(..., "--end", help="End time in seconds."),
    window: float = typer.Option(10.0, "--window", help="Window size in seconds."),
    use_llm: bool = typer.Option(False, "--use-llm", help="Use configured LLM summarization."),
    model: str | None = typer.Option(None, "--model", help="Optional LLM model override."),
) -> None:
    """Run the minimal exploration workflow for a selected interval."""
    try:
        result = run_exploration(
            str(file),
            start_sec=start,
            end_sec=end,
            window_sec=window,
            use_llm=use_llm,
            model=model,
        )
    except ValueError as exc:
        console.print(f"LLM configuration error: {exc}")
        raise typer.Exit(code=1)
    preview = {
        "file_info": result.file_info,
        "requested_interval": result.requested_interval,
        "analyzed_interval": result.analyzed_interval,
        "window_sec": result.window_sec,
        "n_windows": result.n_windows,
        "aggregate_band_powers": result.aggregate_band_powers,
        "aggregate_mean_correlation": result.aggregate_mean_correlation,
        "summary_mode": result.summary_mode,
    }
    console.print(Panel(dumps(preview, indent=2), title="Structured Summary Preview"))
    console.print(Panel(result.summary, title="Natural-Language Summary"))
    console.print(f"Mode used: {result.summary_mode}")


@app.command()
def report(
    file: Path = typer.Option(..., "--file", help="Path to an EEG file."),
    output: Path = typer.Option(..., "--output", help="Path to write the markdown report."),
    window: float = typer.Option(10.0, "--window", help="Window size in seconds."),
    max_scan_duration: float = typer.Option(
        120.0,
        "--max-scan-duration",
        help="Maximum duration in seconds to scan for this early reporting version.",
    ),
    use_llm: bool = typer.Option(False, "--use-llm", help="Use configured LLM report text generation."),
    model: str | None = typer.Option(None, "--model", help="Optional LLM model override."),
) -> None:
    """Run the minimal reporting workflow and write a markdown report."""
    try:
        report_result = run_reporting(
            str(file),
            window_sec=window,
            max_scan_duration_sec=max_scan_duration,
            use_llm=use_llm,
            model=model,
        )
    except ValueError as exc:
        console.print(f"LLM configuration error: {exc}")
        raise typer.Exit(code=1)
    written_path = write_report_markdown(report_result, output)
    preview = {
        "file_info": report_result.file_info,
        "recording_info": report_result.recording_info,
        "aggregate_band_powers": report_result.aggregate_band_powers,
        "aggregate_mean_correlation": report_result.aggregate_mean_correlation,
        "n_possible_findings": len(report_result.possible_abnormal_findings),
        "text_generation_mode": report_result.text_generation_mode,
    }
    console.print(Panel(dumps(preview, indent=2), title="Structured Report Preview"))
    console.print(Panel(f"Report written to: {written_path}", title="Output"))
    console.print(f"Mode used: {report_result.text_generation_mode}")


@app.command()
def ask(
    text: str = typer.Option(..., "--text", help="Natural-language command text."),
    use_llm_parser: bool = typer.Option(
        False,
        "--use-llm-parser",
        help="Use the optional LLM parser instead of the rule-based parser.",
    ),
    model: str | None = typer.Option(None, "--model", help="Optional LLM model override."),
) -> None:
    """Parse a natural-language request and dispatch it to the existing pipelines."""
    try:
        parsed = parse_command(text, use_llm_parser=use_llm_parser, model=model)
    except ValueError as exc:
        console.print(f"Parse error: {exc}")
        raise typer.Exit(code=1)

    console.print(Panel(parsed.model_dump_json(indent=2), title="Parsed Command"))

    try:
        result = dispatch_command(parsed, model=model)
    except ValueError as exc:
        console.print(f"Dispatch error: {exc}")
        raise typer.Exit(code=1)

    console.print(Panel(dumps(result.structured_preview, indent=2), title="Dispatch Result"))
    if result.summary is not None:
        console.print(Panel(result.summary, title="Summary"))
    if result.output_path is not None:
        console.print(Panel(f"Report written to: {result.output_path}", title="Output"))
    console.print(f"Mode used: {result.mode_used}")


def main() -> None:
    """Run the Typer application."""
    app()


if __name__ == "__main__":
    main()
