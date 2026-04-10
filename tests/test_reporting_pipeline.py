"""Tests for minimal reporting pipeline behavior."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import mne
import numpy as np

from eegagent_mini.io.loader import LoadedEeg
from eegagent_mini.pipelines.reporting import (
    render_report_markdown,
    run_reporting,
    write_report_markdown,
)


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def _make_raw() -> mne.io.RawArray:
    """Create a deterministic raw object for reporting tests."""
    sfreq = 100.0
    seconds = 30.0
    times = np.arange(0.0, seconds, 1.0 / sfreq)
    fp1 = 1.5 * np.sin(2 * np.pi * 2.0 * times)
    fp2 = 1.5 * np.sin(2 * np.pi * 2.0 * times + 1.2)
    o1 = 0.3 * np.sin(2 * np.pi * 10.0 * times)
    o2 = 0.3 * np.sin(2 * np.pi * 10.0 * times + 0.1)
    data = np.vstack([fp1, fp2, o1, o2])
    info = mne.create_info(
        ch_names=["EEG FP1-REF", "EEG FP2-REF", "EEG O1-REF", "EEG O2-REF"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg", "eeg", "eeg"],
    )
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_run_reporting_returns_structured_report(monkeypatch) -> None:
    """Reporting pipeline should return a structured conservative report."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    raw = _make_raw()

    monkeypatch.setattr(
        "eegagent_mini.pipelines.reporting.load_eeg_file",
        lambda path: LoadedEeg(
            raw=raw,
            sfreq=float(raw.info["sfreq"]),
            channel_names=list(raw.ch_names),
            duration_sec=float(raw.n_times / raw.info["sfreq"]),
            n_channels=len(raw.ch_names),
            file_path=str(edf_path.resolve()),
        ),
    )

    report = run_reporting(str(edf_path), window_sec=10.0, max_scan_duration_sec=20.0)

    assert report.recording_info["n_windows"] == 2
    assert "suggest" in report.conclusion.lower() or "diagnosis" in report.conclusion.lower()
    assert isinstance(report.possible_abnormal_findings, list)


def test_report_markdown_render_and_write(monkeypatch) -> None:
    """Markdown report should render and write to disk."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    output_path = _make_workspace_path("report.md")
    raw = _make_raw()

    monkeypatch.setattr(
        "eegagent_mini.pipelines.reporting.load_eeg_file",
        lambda path: LoadedEeg(
            raw=raw,
            sfreq=float(raw.info["sfreq"]),
            channel_names=list(raw.ch_names),
            duration_sec=float(raw.n_times / raw.info["sfreq"]),
            n_channels=len(raw.ch_names),
            file_path=str(edf_path.resolve()),
        ),
    )

    report = run_reporting(str(edf_path), window_sec=10.0, max_scan_duration_sec=20.0)
    markdown = render_report_markdown(report)
    written_path = write_report_markdown(report, output_path)

    assert "## 1. File Information" in markdown
    assert "## 6. Conclusion" in markdown
    assert written_path.exists()
    assert "EEGAgent Mini Report" in written_path.read_text(encoding="utf-8")
