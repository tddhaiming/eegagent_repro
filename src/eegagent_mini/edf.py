"""EDF loading utilities."""

from __future__ import annotations

from pathlib import Path

from eegagent_mini.models import ChannelSignal, RecordingData, RecordingMetadata


class EdfLoadError(RuntimeError):
    """Raised when an EDF file cannot be loaded."""


class EdfReaderProtocol:
    """Protocol-like adapter interface for future loader substitutions."""

    def load(self, path: Path) -> RecordingData:
        """Load EDF data from the provided path."""
        raise NotImplementedError


class EdfioReader(EdfReaderProtocol):
    """EDF reader backed by `edfio`."""

    def load(self, path: Path) -> RecordingData:
        """Load channel data and metadata from an EDF file."""
        try:
            from edfio import read_edf
        except ImportError as exc:
            raise EdfLoadError(
                "edfio is required for EDF support. Install project dependencies first."
            ) from exc

        try:
            edf = read_edf(path)
        except Exception as exc:  # pragma: no cover - depends on library internals
            raise EdfLoadError(f"Unable to open EDF file: {path}") from exc

        channel_signals = [
            ChannelSignal(
                name=str(signal.label),
                sample_rate_hz=float(signal.sampling_frequency),
                samples_uv=[float(value) for value in signal.data],
            )
            for signal in edf.signals
        ]
        start_datetime = getattr(edf, "starttime", None)
        metadata = RecordingMetadata(
            source_path=str(path),
            duration_seconds=float(edf.duration.total_seconds()),
            channel_count=len(channel_signals),
            start_datetime=start_datetime.isoformat() if start_datetime else None,
        )
        return RecordingData(metadata=metadata, channels=channel_signals)


def load_edf(path: str | Path, reader: EdfReaderProtocol | None = None) -> RecordingData:
    """Load EDF data from disk using the provided or default reader."""
    edf_path = Path(path).expanduser().resolve()
    if not edf_path.exists():
        raise FileNotFoundError(f"EDF file does not exist: {edf_path}")
    if edf_path.suffix.lower() != ".edf":
        raise ValueError(f"Expected an EDF file, got: {edf_path.name}")
    return (reader or EdfioReader()).load(edf_path)
