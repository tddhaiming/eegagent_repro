"""Rule-based exploration pipeline for EEG recordings."""

from __future__ import annotations

from statistics import mean

from eegagent_mini.models import ChannelSignal, ExplorationResult, Finding, RecordingData


def _safe_max_abs(samples: list[float]) -> float:
    """Return the maximum absolute amplitude for a channel."""
    return max((abs(value) for value in samples), default=0.0)


def _sample_std(samples: list[float]) -> float:
    """Return the population standard deviation for a sample sequence."""
    if not samples:
        return 0.0
    avg = mean(samples)
    variance = sum((value - avg) ** 2 for value in samples) / len(samples)
    return variance ** 0.5


class RuleBasedExplorer:
    """Produce transparent exploratory findings from EEG channel signals."""

    def __init__(
        self,
        low_variability_std_threshold_uv: float = 0.5,
        high_amplitude_threshold_uv: float = 150.0,
        dc_shift_mean_threshold_uv: float = 100.0,
    ) -> None:
        """Initialize rule thresholds for exploration."""
        self.low_variability_std_threshold_uv = low_variability_std_threshold_uv
        self.high_amplitude_threshold_uv = high_amplitude_threshold_uv
        self.dc_shift_mean_threshold_uv = dc_shift_mean_threshold_uv

    def analyze(self, recording: RecordingData) -> ExplorationResult:
        """Analyze a recording and return structured findings."""
        findings: list[Finding] = []
        quality_flags: list[str] = []

        for channel in recording.channels:
            findings.extend(self._channel_findings(channel))

        if recording.metadata.channel_count < 2:
            quality_flags.append("Very limited channel count may reduce interpretability.")

        if recording.metadata.duration_seconds < 10.0:
            quality_flags.append("Short recording duration may limit exploratory confidence.")

        return ExplorationResult(
            metadata=recording.metadata,
            findings=findings,
            quality_flags=quality_flags,
        )

    def _channel_findings(self, channel: ChannelSignal) -> list[Finding]:
        """Generate findings for a single channel."""
        findings: list[Finding] = []
        channel_std = _sample_std(channel.samples_uv)
        channel_mean = mean(channel.samples_uv) if channel.samples_uv else 0.0
        channel_peak = _safe_max_abs(channel.samples_uv)

        if channel_std < self.low_variability_std_threshold_uv:
            findings.append(
                Finding(
                    finding_id=f"low_variability:{channel.name}",
                    category="signal_quality",
                    channel_names=[channel.name],
                    severity="moderate",
                    summary=(
                        f"Channel {channel.name} shows very low variability, which may indicate "
                        "attenuated signal, disconnection, or another recording issue."
                    ),
                    evidence={
                        "std_uv": round(channel_std, 3),
                        "threshold_uv": self.low_variability_std_threshold_uv,
                    },
                )
            )

        if channel_peak >= self.high_amplitude_threshold_uv:
            findings.append(
                Finding(
                    finding_id=f"high_amplitude:{channel.name}",
                    category="amplitude",
                    channel_names=[channel.name],
                    severity="moderate",
                    summary=(
                        f"Channel {channel.name} contains high-amplitude activity that suggests "
                        "artifact or a pattern requiring expert review."
                    ),
                    evidence={
                        "peak_abs_uv": round(channel_peak, 3),
                        "threshold_uv": self.high_amplitude_threshold_uv,
                    },
                )
            )

        if abs(channel_mean) >= self.dc_shift_mean_threshold_uv:
            findings.append(
                Finding(
                    finding_id=f"dc_shift:{channel.name}",
                    category="baseline_shift",
                    channel_names=[channel.name],
                    severity="low",
                    summary=(
                        f"Channel {channel.name} has a sustained baseline offset that may indicate "
                        "drift or electrode-related artifact."
                    ),
                    evidence={
                        "mean_uv": round(channel_mean, 3),
                        "threshold_uv": self.dc_shift_mean_threshold_uv,
                    },
                )
            )

        return findings
