"""Inspect supported EEG files under ``data/raw``.

Example:
    python scripts/inspect_data.py
"""

from __future__ import annotations

from pathlib import Path

from eegagent_mini.io.loader import load_eeg_file
from eegagent_mini.io.metadata import extract_base_info


def main() -> int:
    """Scan ``data/raw`` and print basic info for each supported EEG file."""
    data_dir = Path("data/raw")
    supported_files = sorted(data_dir.glob("*.edf"))
    if not supported_files:
        print("No supported EEG files were found in data/raw.")
        return 0

    print(f"Found {len(supported_files)} supported EEG file(s) in {data_dir}:")
    for path in supported_files:
        try:
            loaded = load_eeg_file(path)
            info = extract_base_info(loaded, path)
        except Exception as exc:
            print(f"- {path.name}: failed to inspect ({exc})")
            continue

        print(
            "- "
            f"{info['file_name']} | sfreq={info['sfreq']} Hz | "
            f"channels={info['n_channels']} | duration={info['duration_sec']} sec"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
