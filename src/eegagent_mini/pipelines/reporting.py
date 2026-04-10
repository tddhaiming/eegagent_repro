"""Minimal reporting pipeline for eegagent-mini."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel

from eegagent_mini.llm import OpenAICompatibleLLMClient, build_llm_client
from eegagent_mini.llm.schemas import ReportGenerationInput
from eegagent_mini.io.loader import load_eeg_file
from eegagent_mini.io.metadata import extract_base_info
from eegagent_mini.prompts import load_prompt_text
from eegagent_mini.tools.amplitude import compute_amplitude_features
from eegagent_mini.tools.psd import BANDS, compute_band_psd
from eegagent_mini.tools.segmenter import segment_time_interval
from eegagent_mini.tools.symmetry import (
    DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS,
    compute_left_right_symmetry,
)


class ReportFinding(BaseModel):
    """Possible abnormal or quality-related finding identified during scanning."""

    window_start_sec: float
    window_end_sec: float
    category: str
    summary: str
    evidence: dict[str, Any]


class ReportResult(BaseModel):
    """Structured reporting result for a scanned EEG recording."""

    file_info: dict[str, Any]
    recording_info: dict[str, Any]
    background_activity_summary: str
    exploration_summary: str
    possible_abnormal_findings: list[ReportFinding]
    conclusion: str
    aggregate_amplitude: dict[str, float]
    aggregate_band_powers: dict[str, float]
    aggregate_mean_correlation: float | None
    scanned_windows: list[dict[str, float]]
    max_scan_duration_sec: float | None
    text_generation_mode: str


def _available_pairs(channel_names: list[str]) -> list[tuple[str, str]]:
    """Return canonical left-right pairs present in the recording."""
    available = set(channel_names)
    return [
        (left_name, right_name)
        for left_name, right_name in DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS
        if left_name in available and right_name in available
    ]


def _mean_channel_metric(amplitude_result: dict[str, Any], metric_name: str) -> float | None:
    """Return the mean of one amplitude metric across available channels."""
    features = amplitude_result.get("channel_features", {})
    if not features:
        return None
    values = [float(channel_values[metric_name]) for channel_values in features.values()]
    return float(mean(values)) if values else None


def _render_background_summary(aggregate_band_powers: dict[str, float]) -> str:
    """Generate a conservative background summary from aggregated PSD trends."""
    slow_power = aggregate_band_powers.get("delta", 0.0) + aggregate_band_powers.get("theta", 0.0)
    alpha_power = aggregate_band_powers.get("alpha", 0.0)
    beta_power = aggregate_band_powers.get("beta", 0.0)

    parts: list[str] = []
    if slow_power > (alpha_power + beta_power):
        parts.append(
            "Aggregated spectral trends suggest relatively increased slow activity, with delta/theta power exceeding faster bands."
        )
    if alpha_power > 0.0:
        parts.append(
            "Alpha-band activity remains visible in the scanned data, which may suggest some preserved background organization."
        )
    if not parts:
        parts.append(
            "Aggregated spectral trends do not show a dominant heuristic pattern in the scanned interval."
        )
    return " ".join(parts)


def _render_exploration_summary(
    n_windows: int,
    suspicious_count: int,
    aggregate_mean_correlation: float | None,
) -> str:
    """Generate a conservative exploration summary."""
    parts = [
        f"The recording was scanned across {n_windows} fixed analysis windows using amplitude, band-power, and symmetry summaries."
    ]
    if suspicious_count > 0:
        parts.append(
            f"{suspicious_count} window(s) met simple conservative review rules and are listed as possible findings rather than definite abnormalities."
        )
    else:
        parts.append(
            "No windows met the current conservative flagging rules during this limited scan."
        )
    if aggregate_mean_correlation is not None and aggregate_mean_correlation < 0.8:
        parts.append(
            "Reduced average left-right correlation may indicate possible asymmetry and requires expert review."
        )
    return " ".join(parts)


def _render_conclusion(suspicious_count: int) -> str:
    """Generate a conservative conclusion."""
    if suspicious_count > 0:
        return (
            "This automated report suggests features that may warrant closer expert EEG review. "
            "The listed windows are descriptive only and should not be interpreted as a diagnosis."
        )
    return (
        "This automated scan did not identify strong heuristic flags within the reviewed interval. "
        "Absence of flags does not exclude clinically relevant abnormalities, and expert review remains necessary."
    )


def _identify_findings(
    windows: list[dict[str, Any]],
    aggregate_rms: float | None,
) -> list[ReportFinding]:
    """Identify conservative possible findings from per-window metrics."""
    findings: list[ReportFinding] = []
    for window in windows:
        band_powers = window["band_psd"]["aggregate_band_powers"]
        delta_theta = band_powers.get("delta", 0.0) + band_powers.get("theta", 0.0)
        alpha_beta = band_powers.get("alpha", 0.0) + band_powers.get("beta", 0.0)
        mean_corr = window["symmetry"].get("mean_correlation")
        mean_rms = _mean_channel_metric(window["amplitude"], "rms")

        if delta_theta > alpha_beta and delta_theta > 0.0:
            findings.append(
                ReportFinding(
                    window_start_sec=window["start_sec"],
                    window_end_sec=window["end_sec"],
                    category="slow_activity",
                    summary=(
                        "This window shows relatively increased slow-band power, which may indicate slowing or state-related change and requires expert review."
                    ),
                    evidence={
                        "delta_theta_power": float(delta_theta),
                        "alpha_beta_power": float(alpha_beta),
                    },
                )
            )

        if mean_corr is not None and mean_corr < 0.7:
            findings.append(
                ReportFinding(
                    window_start_sec=window["start_sec"],
                    window_end_sec=window["end_sec"],
                    category="asymmetry",
                    summary=(
                        "Left-right correlation is reduced in this window, which may indicate possible asymmetry and requires expert review."
                    ),
                    evidence={"mean_correlation": float(mean_corr)},
                )
            )

        if aggregate_rms is not None and mean_rms is not None and mean_rms > aggregate_rms * 2.0:
            findings.append(
                ReportFinding(
                    window_start_sec=window["start_sec"],
                    window_end_sec=window["end_sec"],
                    category="high_amplitude",
                    summary=(
                        "This window has relatively elevated amplitude compared with the scanned interval, which may indicate artifact or another pattern requiring expert review."
                    ),
                    evidence={
                        "window_mean_rms": float(mean_rms),
                        "scan_mean_rms": float(aggregate_rms),
                    },
                )
            )

    return findings


def _template_environment() -> Environment:
    """Create a template environment rooted at the package templates directory."""
    templates_dir = Path(__file__).resolve().parents[1] / "templates"
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_report_markdown(report: ReportResult) -> str:
    """Render a markdown report from a structured report object."""
    template = _template_environment().get_template("report_template.md.j2")
    return template.render(report=report.model_dump())


def write_report_markdown(report: ReportResult, output_path: str | Path) -> Path:
    """Render and write a markdown report to disk."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    content = render_report_markdown(report)
    path.write_text(content, encoding="utf-8")
    return path.resolve()


def run_reporting(
    path: str,
    window_sec: float = 10.0,
    max_scan_duration_sec: float | None = 120.0,
    use_llm: bool = False,
    model: str | None = None,
    config_path: str | None = None,
) -> ReportResult:
    """Run the minimal reporting workflow over a recording."""
    loaded = load_eeg_file(path)
    file_info = extract_base_info(loaded, path)
    total_duration = float(file_info["duration_sec"])
    scan_end = min(total_duration, max_scan_duration_sec) if max_scan_duration_sec is not None else total_duration
    scanned_windows = segment_time_interval(0.0, scan_end, window_sec)
    channel_pairs = _available_pairs(loaded.channel_names)

    per_window: list[dict[str, Any]] = []
    rms_values: list[float] = []
    band_aggregates: list[dict[str, float]] = []
    corr_values: list[float] = []
    for window in scanned_windows:
        amplitude = compute_amplitude_features(loaded.raw, window["start_sec"], window["end_sec"])
        band_psd = compute_band_psd(loaded.raw, window["start_sec"], window["end_sec"])
        symmetry = compute_left_right_symmetry(
            loaded.raw,
            window["start_sec"],
            window["end_sec"],
            channel_pairs=channel_pairs,
        )
        per_window.append(
            {
                "start_sec": window["start_sec"],
                "end_sec": window["end_sec"],
                "duration_sec": window["duration_sec"],
                "amplitude": amplitude,
                "band_psd": band_psd,
                "symmetry": symmetry,
            }
        )
        mean_rms = _mean_channel_metric(amplitude, "rms")
        if mean_rms is not None:
            rms_values.append(mean_rms)
        band_aggregates.append(band_psd["aggregate_band_powers"])
        if symmetry.get("mean_correlation") is not None:
            corr_values.append(float(symmetry["mean_correlation"]))

    aggregate_amplitude = {
        "mean_rms": float(mean(rms_values)) if rms_values else 0.0,
    }
    aggregate_band_powers = {
        band_name: float(mean([window.get(band_name, 0.0) for window in band_aggregates])) if band_aggregates else 0.0
        for band_name in BANDS
    }
    aggregate_mean_correlation = float(mean(corr_values)) if corr_values else None
    findings = _identify_findings(per_window, aggregate_amplitude["mean_rms"] if rms_values else None)

    recording_info = {
        "scanned_duration_sec": float(scan_end),
        "window_sec": float(window_sec),
        "n_windows": len(scanned_windows),
        "max_scan_duration_sec": max_scan_duration_sec,
    }
    background_summary = _render_background_summary(aggregate_band_powers)
    exploration_summary = _render_exploration_summary(
        len(scanned_windows),
        len(findings),
        aggregate_mean_correlation,
    )
    conclusion = _render_conclusion(len(findings))

    report = ReportResult(
        file_info=file_info,
        recording_info=recording_info,
        background_activity_summary=background_summary,
        exploration_summary=exploration_summary,
        possible_abnormal_findings=findings,
        conclusion=conclusion,
        aggregate_amplitude=aggregate_amplitude,
        aggregate_band_powers=aggregate_band_powers,
        aggregate_mean_correlation=aggregate_mean_correlation,
        scanned_windows=scanned_windows,
        max_scan_duration_sec=max_scan_duration_sec,
        text_generation_mode="rule_based",
    )
    if use_llm:
        llm_client = build_llm_client(config_path=config_path, model=model)
        prompt_text = load_prompt_text("reporting_prompt.txt")
        llm_payload = ReportGenerationInput(
            file_info=file_info,
            recording_info=recording_info,
            background_activity_summary=background_summary,
            exploration_summary=exploration_summary,
            possible_abnormal_findings=[finding.model_dump() for finding in findings],
            aggregate_band_powers=aggregate_band_powers,
            aggregate_mean_correlation=aggregate_mean_correlation,
        )
        if isinstance(llm_client, OpenAICompatibleLLMClient):
            llm_output = llm_client.generate_report(
                llm_payload,
                prompt_text=prompt_text,
                perform_request=True,
            )
        else:
            llm_output = llm_client.generate_report(
                llm_payload,
                prompt_text=prompt_text,
            )
        report.background_activity_summary = llm_output.background_activity_summary
        report.exploration_summary = llm_output.exploration_summary
        report.conclusion = llm_output.conclusion
        report.text_generation_mode = "llm"
    return report
