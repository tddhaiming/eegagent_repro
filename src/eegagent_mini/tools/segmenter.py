"""Time window segmentation helpers."""

from __future__ import annotations


def segment_time_interval(start_sec: float, end_sec: float, window_sec: float) -> list[dict[str, float]]:
    """Split a time interval into contiguous windows.

    Invalid or empty ranges return an empty list.
    """
    if window_sec <= 0:
        return []
    if end_sec <= start_sec:
        return []
    if start_sec < 0:
        return []

    windows: list[dict[str, float]] = []
    current_start = float(start_sec)
    final_end = float(end_sec)
    step = float(window_sec)

    while current_start < final_end:
        current_end = min(current_start + step, final_end)
        windows.append(
            {
                "start_sec": round(current_start, 6),
                "end_sec": round(current_end, 6),
                "duration_sec": round(current_end - current_start, 6),
            }
        )
        current_start = current_end

    return windows
