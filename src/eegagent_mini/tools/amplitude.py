"""Amplitude feature helpers for EEG segments."""

from __future__ import annotations

from typing import Any

import mne
import numpy as np


def _resolve_segment(
    raw: mne.io.BaseRaw,
    start_sec: float,
    end_sec: float,
    picks: list[str] | None = None,
) -> tuple[np.ndarray, list[str], float, float] | None:
    """Return segment data, names, and clipped bounds for a valid window."""
    if end_sec <= start_sec:
        return None

    recording_end_sec = float(raw.n_times / raw.info["sfreq"])
    clipped_start = max(0.0, float(start_sec))
    clipped_end = min(float(end_sec), recording_end_sec)
    if clipped_end <= clipped_start:
        return None

    data = raw.get_data(picks=picks, tmin=clipped_start, tmax=clipped_end)
    selected_names = raw.copy().pick(picks).ch_names if picks is not None else list(raw.ch_names)
    return data, [str(name) for name in selected_names], clipped_start, clipped_end


def compute_amplitude_features(
    raw: mne.io.BaseRaw,
    start_sec: float,
    end_sec: float,
    picks: list[str] | None = None,
) -> dict[str, Any]:
    """Compute simple amplitude features for each selected channel."""
    resolved = _resolve_segment(raw, start_sec, end_sec, picks=picks)
    if resolved is None:
        return {
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "duration_sec": 0.0,
            "channel_features": {},
            "explanation": "Invalid or empty time window.",
        }

    data, channel_names, clipped_start, clipped_end = resolved
    channel_features: dict[str, dict[str, float]] = {}
    for index, channel_name in enumerate(channel_names):
        channel_data = data[index]
        channel_features[channel_name] = {
            "mean_abs": float(np.mean(np.abs(channel_data))),
            "rms": float(np.sqrt(np.mean(np.square(channel_data)))),
            "max_val": float(np.max(channel_data)),
            "min_val": float(np.min(channel_data)),
        }

    return {
        "start_sec": clipped_start,
        "end_sec": clipped_end,
        "duration_sec": float(clipped_end - clipped_start),
        "channel_features": channel_features,
    }
