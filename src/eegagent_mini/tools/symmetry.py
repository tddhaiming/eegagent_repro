"""Left-right symmetry helpers for EEG segments."""

from __future__ import annotations

from typing import Any

import mne
import numpy as np


DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS: list[tuple[str, str]] = [
    ("EEG FP1-REF", "EEG FP2-REF"),
    ("EEG F3-REF", "EEG F4-REF"),
    ("EEG C3-REF", "EEG C4-REF"),
    ("EEG P3-REF", "EEG P4-REF"),
    ("EEG O1-REF", "EEG O2-REF"),
    ("EEG F7-REF", "EEG F8-REF"),
    ("EEG T3-REF", "EEG T4-REF"),
    ("EEG T5-REF", "EEG T6-REF"),
]


def compute_left_right_symmetry(
    raw: mne.io.BaseRaw,
    start_sec: float,
    end_sec: float,
    channel_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute Pearson correlation across left-right channel pairs."""
    if not channel_pairs:
        return {
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "duration_sec": 0.0 if end_sec <= start_sec else float(end_sec - start_sec),
            "pair_correlations": [],
            "mean_correlation": None,
            "explanation": "No channel pairs were provided for symmetry analysis.",
        }

    if end_sec <= start_sec:
        return {
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "duration_sec": 0.0,
            "pair_correlations": [],
            "mean_correlation": None,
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
            "pair_correlations": [],
            "mean_correlation": None,
            "explanation": "Invalid or empty time window.",
        }

    available = set(raw.ch_names)
    pair_correlations: list[dict[str, Any]] = []
    for left_name, right_name in channel_pairs:
        if left_name not in available or right_name not in available:
            pair_correlations.append(
                {
                    "left_channel": left_name,
                    "right_channel": right_name,
                    "correlation": None,
                    "status": "missing_channel",
                }
            )
            continue

        pair_data = raw.get_data(picks=[left_name, right_name], tmin=clipped_start, tmax=clipped_end)
        left_data = pair_data[0]
        right_data = pair_data[1]
        if left_data.size < 2 or right_data.size < 2:
            correlation = None
            status = "insufficient_data"
        elif np.std(left_data) == 0.0 or np.std(right_data) == 0.0:
            correlation = None
            status = "constant_signal"
        else:
            correlation = float(np.corrcoef(left_data, right_data)[0, 1])
            status = "ok"

        pair_correlations.append(
            {
                "left_channel": left_name,
                "right_channel": right_name,
                "correlation": correlation,
                "status": status,
            }
        )

    valid = [item["correlation"] for item in pair_correlations if item["correlation"] is not None]
    return {
        "start_sec": clipped_start,
        "end_sec": clipped_end,
        "duration_sec": float(clipped_end - clipped_start),
        "pair_correlations": pair_correlations,
        "mean_correlation": float(np.mean(valid)) if valid else None,
    }
