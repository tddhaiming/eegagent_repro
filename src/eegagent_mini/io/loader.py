"""EEG file loading helpers."""

from __future__ import annotations

from pathlib import Path
import re

import mne
from pydantic import BaseModel, ConfigDict


class LoadedEeg(BaseModel):
    """Structured container for a loaded EEG recording."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    raw: mne.io.BaseRaw
    sfreq: float
    channel_names: list[str]
    duration_sec: float
    n_channels: int
    file_path: str


def select_analysis_channels(channel_names: list[str]) -> list[str]:
    """Return canonical EEG analysis channels and exclude auxiliary channels."""
    excluded_patterns = [
        r"EKG",
        r"ECG",
        r"EMG",
        r"EOG",
        r"ROC",
        r"LOC",
        r"PHOTIC",
        r"IBI",
        r"BURSTS",
        r"SUPPR",
        r"DC",
        r"TRIG",
        r"MARK",
        r"EVENT",
    ]
    selected: list[str] = []
    for name in channel_names:
        upper_name = name.upper()
        if not upper_name.startswith("EEG "):
            continue
        if any(re.search(pattern, upper_name) for pattern in excluded_patterns):
            continue
        selected.append(name)
    return selected


def load_eeg_file(path: str | Path) -> LoadedEeg:
    """Load an EEG recording from disk and return a structured object.

    Currently only EDF files are supported.
    """
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"EEG file does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix != ".edf":
        raise ValueError(
            f"Unsupported EEG file type: {suffix or '<no extension>'}. "
            "Currently supported file types: .edf"
        )

    try:
        raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose="ERROR")
    except Exception as exc:
        raise RuntimeError(f"Failed to load EDF file with MNE: {file_path}") from exc

    selected_channels = select_analysis_channels([str(name) for name in raw.ch_names])
    if selected_channels:
        raw.pick(selected_channels)

    sfreq = float(raw.info["sfreq"])
    channel_names = [str(name) for name in raw.ch_names]
    duration_sec = float(raw.n_times / sfreq) if sfreq > 0 else 0.0

    return LoadedEeg(
        raw=raw,
        sfreq=sfreq,
        channel_names=channel_names,
        duration_sec=duration_sec,
        n_channels=len(channel_names),
        file_path=str(file_path),
    )
