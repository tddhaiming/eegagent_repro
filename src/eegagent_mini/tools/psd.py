"""PSD band summary helpers for EEG segments."""

from __future__ import annotations

from typing import Any

import mne
import numpy as np
from scipy.signal import welch


BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def compute_band_psd(
    raw: mne.io.BaseRaw,
    start_sec: float,
    end_sec: float,
    picks: list[str] | None = None,
) -> dict[str, Any]:
    """Compute band-power summaries for a selected EEG segment."""
    if end_sec <= start_sec:
        return {
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "duration_sec": 0.0,
            "channel_band_powers": {},
            "aggregate_band_powers": {},
            "explanation": "Invalid or empty time window.",
        }

    recording_end_sec = float(raw.n_times / raw.info["sfreq"])
    clipped_start = max(0.0, float(start_sec))
    clipped_end = min(float(end_sec), recording_end_sec)
    if clipped_end <= clipped_start:
        return {
            "start_sec": clipped_start,
            "end_sec": clipped_end,
            "duration_sec": 0.0,
            "channel_band_powers": {},
            "aggregate_band_powers": {},
            "explanation": "Invalid or empty time window.",
        }

    data = raw.get_data(picks=picks, tmin=clipped_start, tmax=clipped_end)
    channel_names = raw.copy().pick(picks).ch_names if picks is not None else list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])
    nperseg = min(data.shape[1], max(8, int(sfreq * 2)))

    channel_band_powers: dict[str, dict[str, float]] = {}
    for index, channel_name in enumerate(channel_names):
        freqs, power = welch(data[index], fs=sfreq, nperseg=nperseg)
        band_powers: dict[str, float] = {}
        for band_name, (low, high) in BANDS.items():
            mask = (freqs >= low) & (freqs < high)
            band_powers[band_name] = (
                float(np.trapezoid(power[mask], freqs[mask])) if np.any(mask) else 0.0
            )
        channel_band_powers[str(channel_name)] = band_powers

    aggregate_band_powers = {
        band_name: float(np.mean([values[band_name] for values in channel_band_powers.values()]))
        for band_name in BANDS
    }

    return {
        "start_sec": clipped_start,
        "end_sec": clipped_end,
        "duration_sec": float(clipped_end - clipped_start),
        "channel_band_powers": channel_band_powers,
        "aggregate_band_powers": aggregate_band_powers,
    }
