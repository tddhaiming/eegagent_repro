"""Tests for optional LLM pipeline modes."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import mne
import numpy as np
import pytest

from eegagent_mini.io.loader import LoadedEeg
from eegagent_mini.pipelines.exploration import run_exploration
from eegagent_mini.pipelines.reporting import run_reporting


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def _make_raw() -> mne.io.RawArray:
    """Create a deterministic raw object for pipeline mode tests."""
    sfreq = 100.0
    seconds = 20.0
    times = np.arange(0.0, seconds, 1.0 / sfreq)
    fp1 = np.sin(2 * np.pi * 2.0 * times)
    fp2 = np.sin(2 * np.pi * 2.0 * times + 0.4)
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


def test_exploration_uses_mock_llm_when_requested(monkeypatch) -> None:
    """Exploration should switch text generation mode when a mock LLM is configured."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("eegagent_mini.pipelines.exploration.load_eeg_file", lambda path: _loaded(edf_path))
    monkeypatch.setenv("EEGAGENT_LLM_PROVIDER", "mock")

    result = run_exploration(str(edf_path), 0.0, 10.0, use_llm=True)

    assert result.summary_mode == "llm"
    assert "suggest" in result.summary.lower()


def test_reporting_fails_clearly_when_llm_config_missing(monkeypatch) -> None:
    """Reporting should raise a clear error if LLM mode is requested without config."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr("eegagent_mini.pipelines.reporting.load_eeg_file", lambda path: _loaded(edf_path))
    monkeypatch.delenv("EEGAGENT_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("EEGAGENT_LLM_MODEL", raising=False)
    monkeypatch.setenv("EEGAGENT_CONFIG_PATH", "configs/does_not_exist.yaml")

    with pytest.raises(ValueError, match="LLM mode requested"):
        run_reporting(str(edf_path), use_llm=True)
