"""Tests for minimal EEG tools."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from eegagent_mini.tools.amplitude import compute_amplitude_features
from eegagent_mini.tools.psd import compute_band_psd
from eegagent_mini.tools.segmenter import segment_time_interval
from eegagent_mini.tools.symmetry import (
    DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS,
    compute_left_right_symmetry,
)


def _make_raw() -> mne.io.RawArray:
    """Create a small deterministic raw object for tests."""
    sfreq = 100.0
    seconds = 4.0
    times = np.arange(0.0, seconds, 1.0 / sfreq)
    fp1 = np.sin(2 * np.pi * 10.0 * times)
    fp2 = np.sin(2 * np.pi * 10.0 * times + 0.05)
    f3 = np.sin(2 * np.pi * 3.0 * times)
    f4 = np.sin(2 * np.pi * 3.0 * times)
    data = np.vstack([fp1, fp2, f3, f4])
    info = mne.create_info(
        ch_names=["EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg", "eeg", "eeg"],
    )
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_segment_time_interval_splits_and_truncates() -> None:
    """Segmentation should create contiguous windows."""
    windows = segment_time_interval(0.0, 5.0, 2.0)

    assert windows == [
        {"start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0},
        {"start_sec": 2.0, "end_sec": 4.0, "duration_sec": 2.0},
        {"start_sec": 4.0, "end_sec": 5.0, "duration_sec": 1.0},
    ]


def test_segment_time_interval_rejects_invalid_ranges() -> None:
    """Invalid segmentation inputs should return empty windows."""
    assert segment_time_interval(5.0, 1.0, 1.0) == []
    assert segment_time_interval(-1.0, 1.0, 1.0) == []
    assert segment_time_interval(0.0, 1.0, 0.0) == []


def test_compute_amplitude_features_returns_channel_metrics() -> None:
    """Amplitude summaries should be produced per channel."""
    result = compute_amplitude_features(_make_raw(), 0.0, 1.0, picks=["EEG FP1-REF"])

    assert result["duration_sec"] == 1.0
    assert "EEG FP1-REF" in result["channel_features"]
    assert result["channel_features"]["EEG FP1-REF"]["rms"] > 0.0


def test_compute_amplitude_features_handles_invalid_window() -> None:
    """Invalid windows should return a safe empty result."""
    result = compute_amplitude_features(_make_raw(), 2.0, 1.0)

    assert result["channel_features"] == {}
    assert "Invalid" in result["explanation"]


def test_compute_band_psd_returns_band_summaries() -> None:
    """PSD summaries should include standard EEG bands."""
    result = compute_band_psd(_make_raw(), 0.0, 2.0, picks=["EEG FP1-REF"])

    channel = result["channel_band_powers"]["EEG FP1-REF"]
    assert set(channel) == {"delta", "theta", "alpha", "beta"}
    assert result["aggregate_band_powers"]["alpha"] >= 0.0


def test_compute_left_right_symmetry_returns_correlations() -> None:
    """Symmetry should compute Pearson correlation for valid channel pairs."""
    result = compute_left_right_symmetry(
        _make_raw(),
        0.0,
        2.0,
        channel_pairs=[("EEG FP1-REF", "EEG FP2-REF"), ("EEG F3-REF", "EEG F4-REF")],
    )

    assert len(result["pair_correlations"]) == 2
    assert result["pair_correlations"][0]["status"] == "ok"
    assert result["mean_correlation"] is not None


def test_compute_left_right_symmetry_handles_missing_pairs_safely() -> None:
    """Symmetry should return a safe explanation when no pairs are provided."""
    result = compute_left_right_symmetry(_make_raw(), 0.0, 2.0, channel_pairs=None)

    assert result["pair_correlations"] == []
    assert result["mean_correlation"] is None
    assert "No channel pairs" in result["explanation"]


def test_default_channel_pairs_is_available() -> None:
    """Default left-right pairs should be exposed for reuse."""
    assert ("EEG FP1-REF", "EEG FP2-REF") in DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS
