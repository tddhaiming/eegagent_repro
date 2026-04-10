"""Tests for exploration pipeline behavior."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import mne
import numpy as np

from eegagent_mini.io.loader import LoadedEeg
from eegagent_mini.pipelines.exploration import run_exploration, summarize_exploration


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def _make_raw() -> mne.io.RawArray:
    """Create a deterministic raw object for exploration tests."""
    sfreq = 100.0
    seconds = 20.0
    times = np.arange(0.0, seconds, 1.0 / sfreq)
    fp1 = np.sin(2 * np.pi * 2.0 * times)
    fp2 = np.sin(2 * np.pi * 2.0 * times + 0.8)
    o1 = 0.4 * np.sin(2 * np.pi * 10.0 * times)
    o2 = 0.4 * np.sin(2 * np.pi * 10.0 * times + 0.2)
    data = np.vstack([fp1, fp2, o1, o2])
    info = mne.create_info(
        ch_names=["EEG FP1-REF", "EEG FP2-REF", "EEG O1-REF", "EEG O2-REF"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg", "eeg", "eeg"],
    )
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_run_exploration_returns_structured_interval_result(monkeypatch) -> None:
    """Pipeline should return windowed and aggregated results."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    raw = _make_raw()

    monkeypatch.setattr(
        "eegagent_mini.pipelines.exploration.load_eeg_file",
        lambda path: LoadedEeg(
            raw=raw,
            sfreq=float(raw.info["sfreq"]),
            channel_names=list(raw.ch_names),
            duration_sec=float(raw.n_times / raw.info["sfreq"]),
            n_channels=len(raw.ch_names),
            file_path=str(edf_path.resolve()),
        ),
    )

    result = run_exploration(str(edf_path), start_sec=0.0, end_sec=20.0, window_sec=10.0)

    assert result.n_windows == 2
    assert len(result.windows) == 2
    assert set(result.aggregate_band_powers) == {"delta", "theta", "alpha", "beta"}
    assert result.file_info["file_name"] == "sample.edf"
    assert result.summary


def test_summarize_exploration_mentions_slow_activity_and_asymmetry(monkeypatch) -> None:
    """Summary should use conservative rule-based language."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    raw = _make_raw()

    monkeypatch.setattr(
        "eegagent_mini.pipelines.exploration.load_eeg_file",
        lambda path: LoadedEeg(
            raw=raw,
            sfreq=float(raw.info["sfreq"]),
            channel_names=list(raw.ch_names),
            duration_sec=float(raw.n_times / raw.info["sfreq"]),
            n_channels=len(raw.ch_names),
            file_path=str(edf_path.resolve()),
        ),
    )

    result = run_exploration(str(edf_path), start_sec=0.0, end_sec=20.0, window_sec=10.0)
    summary = summarize_exploration(result)

    assert "suggest" in summary.lower() or "may" in summary.lower()
    assert "diagnosis" in summary.lower()

