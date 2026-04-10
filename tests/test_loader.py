"""Tests for EEG loading and metadata extraction."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import mne
import numpy as np
import pytest

from eegagent_mini.io.loader import LoadedEeg, load_eeg_file, select_analysis_channels
from eegagent_mini.io.metadata import extract_base_info


def _make_workspace_path(name: str) -> Path:
    """Create a unique workspace-local path for a test artifact."""
    base_dir = Path("test_artifacts") / uuid4().hex
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / name


def _make_synthetic_raw() -> mne.io.RawArray:
    """Create a small synthetic MNE raw object for tests."""
    sfreq = 100.0
    data = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0, 0.0],
        ]
    )
    info = mne.create_info(ch_names=["F3", "F4"], sfreq=sfreq, ch_types=["eeg", "eeg"])
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_load_eeg_file_returns_structured_object(monkeypatch: pytest.MonkeyPatch) -> None:
    """EDF loading should return a structured object with derived metadata."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")

    def _fake_read_raw_edf(path: str, preload: bool, verbose: str) -> mne.io.RawArray:
        assert path.endswith("sample.edf")
        assert preload is True
        assert verbose == "ERROR"
        return _make_synthetic_raw()

    monkeypatch.setattr(mne.io, "read_raw_edf", _fake_read_raw_edf)

    loaded = load_eeg_file(edf_path)

    assert isinstance(loaded, LoadedEeg)
    assert loaded.sfreq == 100.0
    assert loaded.n_channels == 2
    assert loaded.channel_names == ["F3", "F4"]
    assert loaded.duration_sec == pytest.approx(0.04)
    assert loaded.file_path.endswith("sample.edf")


def test_select_analysis_channels_excludes_auxiliary_channels() -> None:
    """Channel selection should keep canonical EEG channels and drop auxiliary ones."""
    selected = select_analysis_channels(
        [
            "EEG FP1-REF",
            "EEG FP2-REF",
            "EEG EKG1-REF",
            "EEG ROC-REF",
            "IBI",
            "BURSTS",
            "PHOTIC-REF",
        ]
    )

    assert selected == ["EEG FP1-REF", "EEG FP2-REF"]


def test_load_eeg_file_rejects_missing_files() -> None:
    """Missing files should raise a clear error."""
    missing_path = _make_workspace_path("missing.edf")

    with pytest.raises(FileNotFoundError, match="EEG file does not exist"):
        load_eeg_file(missing_path)


def test_load_eeg_file_rejects_unsupported_extensions() -> None:
    """Unsupported EEG file types should raise a clear error."""
    invalid_path = _make_workspace_path("sample.txt")
    invalid_path.write_text("placeholder", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported EEG file type"):
        load_eeg_file(invalid_path)


def test_extract_base_info_returns_json_friendly_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extracted metadata should be serializable and free of MNE objects."""
    edf_path = _make_workspace_path("sample.edf")
    edf_path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda path, preload, verbose: _make_synthetic_raw())

    loaded = load_eeg_file(edf_path)
    metadata = extract_base_info(loaded, edf_path)

    assert metadata["file_name"] == "sample.edf"
    assert metadata["file_path"] == str(edf_path.resolve())
    assert metadata["sfreq"] == 100.0
    assert metadata["n_channels"] == 2
    assert metadata["duration_sec"] == pytest.approx(0.04)
    assert metadata["channel_names"] == ["F3", "F4"]
    assert "raw" not in metadata
