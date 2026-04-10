"""Metadata extraction helpers for loaded EEG recordings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eegagent_mini.io.loader import LoadedEeg


def extract_base_info(loaded_eeg: LoadedEeg, path: str | Path) -> dict[str, Any]:
    """Extract JSON-friendly metadata from a loaded EEG object."""
    file_path = Path(path).expanduser().resolve()
    return {
        "file_name": file_path.name,
        "file_path": str(file_path),
        "sfreq": float(loaded_eeg.sfreq),
        "n_channels": int(loaded_eeg.n_channels),
        "duration_sec": float(loaded_eeg.duration_sec),
        "channel_names": [str(name) for name in loaded_eeg.channel_names],
    }
