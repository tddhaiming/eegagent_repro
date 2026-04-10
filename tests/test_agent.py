"""Tests for natural-language parsing and dispatch."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import mne
import numpy as np

from eegagent_mini.agent.dispatcher import dispatch_command
from eegagent_mini.agent.parser import parse_rule_based_command
from eegagent_mini.agent.schemas import ParsedCommand
from eegagent_mini.io.loader import LoadedEeg


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def _make_raw() -> mne.io.RawArray:
    """Create a deterministic raw object for dispatch tests."""
    sfreq = 100.0
    seconds = 20.0
    times = np.arange(0.0, seconds, 1.0 / sfreq)
    fp1 = np.sin(2 * np.pi * 2.0 * times)
    fp2 = np.sin(2 * np.pi * 2.0 * times + 0.2)
    o1 = 0.2 * np.sin(2 * np.pi * 10.0 * times)
    o2 = 0.2 * np.sin(2 * np.pi * 10.0 * times + 0.1)
    data = np.vstack([fp1, fp2, o1, o2])
    info = mne.create_info(
        ch_names=["EEG FP1-REF", "EEG FP2-REF", "EEG O1-REF", "EEG O2-REF"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg", "eeg", "eeg"],
    )
    return mne.io.RawArray(data, info, verbose="ERROR")


def _loaded(path: Path) -> LoadedEeg:
    raw = _make_raw()
    return LoadedEeg(
        raw=raw,
        sfreq=float(raw.info["sfreq"]),
        channel_names=list(raw.ch_names),
        duration_sec=float(raw.n_times / raw.info["sfreq"]),
        n_channels=len(raw.ch_names),
        file_path=str(path.resolve()),
    )


def test_parse_rule_based_explore_command() -> None:
    """Rule-based parser should handle a first-minute explore command."""
    command = parse_rule_based_command(
        "Analyze the first minute of data/raw/aaaaabdo_s003_t000.edf"
    )

    assert command.intent == "explore"
    assert command.file.endswith("aaaaabdo_s003_t000.edf")
    assert command.start == 0.0
    assert command.end == 60.0


def test_parse_rule_based_report_command_with_output() -> None:
    """Rule-based parser should extract report output paths."""
    command = parse_rule_based_command(
        "Generate a report for data/raw/aaaaabdo_s003_t000.edf and save it to data/reports/nl_report.md"
    )

    assert command.intent == "report"
    assert command.output == "data/reports/nl_report.md"


def test_dispatch_explore_command(monkeypatch) -> None:
    """Dispatcher should route explore commands to the exploration pipeline."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("eegagent_mini.pipelines.exploration.load_eeg_file", lambda path: _loaded(edf_path))

    result = dispatch_command(
        ParsedCommand(
            intent="explore",
            file=str(edf_path),
            start=0.0,
            end=10.0,
            use_llm=False,
        )
    )

    assert result.intent == "explore"
    assert result.summary is not None
    assert result.mode_used == "rule_based"


def test_dispatch_report_command(monkeypatch) -> None:
    """Dispatcher should route report commands and write markdown output."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    output_path = _make_workspace_path("nl_report.md")
    monkeypatch.setattr("eegagent_mini.pipelines.reporting.load_eeg_file", lambda path: _loaded(edf_path))

    result = dispatch_command(
        ParsedCommand(
            intent="report",
            file=str(edf_path),
            output=str(output_path),
            max_scan_duration=20.0,
            use_llm=False,
        )
    )

    assert result.intent == "report"
    assert result.output_path is not None
    assert Path(result.output_path).exists()
