"""Minimal exploration pipeline for eegagent-mini."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from eegagent_mini.llm import OpenAICompatibleLLMClient, build_llm_client
from eegagent_mini.llm.schemas import ExplorationSummaryInput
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


class WindowExplorationResult(BaseModel):
    """Structured exploration result for a single analysis window."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    start_sec: float
    end_sec: float
    duration_sec: float
    amplitude: dict[str, Any]
    band_psd: dict[str, Any]
    symmetry: dict[str, Any]


class IntervalExplorationResult(BaseModel):
    """Structured exploration result for an analysis interval."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    file_info: dict[str, Any]
    requested_interval: dict[str, float]
    analyzed_interval: dict[str, float]
    window_sec: float
    n_windows: int
    windows: list[WindowExplorationResult]
    aggregate_band_powers: dict[str, float]
    aggregate_mean_correlation: float | None
    summary: str
    summary_mode: str


def _available_pairs(channel_names: list[str]) -> list[tuple[str, str]]:
    """Return canonical left-right pairs present in the recording."""
    available = set(channel_names)
    return [
        (left_name, right_name)
        for left_name, right_name in DEFAULT_LEFT_RIGHT_CHANNEL_PAIRS
        if left_name in available and right_name in available
    ]


def _aggregate_band_powers(windows: list[WindowExplorationResult]) -> dict[str, float]:
    """Aggregate per-window band powers into interval-level summaries."""
    if not windows:
        return {band_name: 0.0 for band_name in BANDS}
    return {
        band_name: float(
            sum(window.band_psd["aggregate_band_powers"].get(band_name, 0.0) for window in windows)
            / len(windows)
        )
        for band_name in BANDS
    }


def _aggregate_mean_correlation(windows: list[WindowExplorationResult]) -> float | None:
    """Aggregate valid symmetry correlations across windows."""
    values = [
        window.symmetry.get("mean_correlation")
        for window in windows
        if window.symmetry.get("mean_correlation") is not None
    ]
    if not values:
        return None
    return float(sum(float(value) for value in values) / len(values))


def summarize_exploration(result: IntervalExplorationResult) -> str:
    """Generate a conservative rule-based summary from exploration results."""
    aggregate = result.aggregate_band_powers
    mean_corr = result.aggregate_mean_correlation
    statements: list[str] = []

    slow_power = aggregate.get("delta", 0.0) + aggregate.get("theta", 0.0)
    fast_reference = aggregate.get("alpha", 0.0) + aggregate.get("beta", 0.0)
    if slow_power > fast_reference and slow_power > 0.0:
        statements.append(
            "Windowed spectral summaries suggest relatively increased slow activity, with delta/theta power exceeding faster bands."
        )

    if aggregate.get("alpha", 0.0) > aggregate.get("delta", 0.0) * 0.2:
        statements.append(
            "Alpha-band activity remains visible in the analyzed interval, which may suggest some preserved alpha tendency."
        )

    if mean_corr is not None and mean_corr < 0.8:
        statements.append(
            "Left-right correlation appears reduced across available channel pairs, which may indicate possible asymmetry and requires expert review."
        )

    if not statements:
        statements.append(
            "This limited exploratory review did not identify a strong heuristic pattern in the analyzed interval."
        )

    statements.append(
        "These automated findings are descriptive only and should not be interpreted as a diagnosis."
    )
    return " ".join(statements)


def run_exploration(
    path: str,
    start_sec: float,
    end_sec: float,
    window_sec: float = 10.0,
    use_llm: bool = False,
    model: str | None = None,
    config_path: str | None = None,
) -> IntervalExplorationResult:
    """Run the minimal exploration workflow over a selected interval."""
    loaded_eeg = load_eeg_file(path)
    file_info = extract_base_info(loaded_eeg, path)
    windows = segment_time_interval(start_sec, end_sec, window_sec)
    channel_pairs = _available_pairs(loaded_eeg.channel_names)

    window_results: list[WindowExplorationResult] = []
    for window in windows:
        amplitude = compute_amplitude_features(
            loaded_eeg.raw,
            window["start_sec"],
            window["end_sec"],
        )
        band_psd = compute_band_psd(
            loaded_eeg.raw,
            window["start_sec"],
            window["end_sec"],
        )
        symmetry = compute_left_right_symmetry(
            loaded_eeg.raw,
            window["start_sec"],
            window["end_sec"],
            channel_pairs=channel_pairs,
        )
        window_results.append(
            WindowExplorationResult(
                start_sec=window["start_sec"],
                end_sec=window["end_sec"],
                duration_sec=window["duration_sec"],
                amplitude=amplitude,
                band_psd=band_psd,
                symmetry=symmetry,
            )
        )

    analyzed_start = window_results[0].start_sec if window_results else float(start_sec)
    analyzed_end = window_results[-1].end_sec if window_results else float(start_sec)
    aggregate_band_powers = _aggregate_band_powers(window_results)
    aggregate_mean_correlation = _aggregate_mean_correlation(window_results)

    draft = IntervalExplorationResult(
        file_info=file_info,
        requested_interval={
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "duration_sec": max(0.0, float(end_sec - start_sec)),
        },
        analyzed_interval={
            "start_sec": float(analyzed_start),
            "end_sec": float(analyzed_end),
            "duration_sec": max(0.0, float(analyzed_end - analyzed_start)),
        },
        window_sec=float(window_sec),
        n_windows=len(window_results),
        windows=window_results,
        aggregate_band_powers=aggregate_band_powers,
        aggregate_mean_correlation=aggregate_mean_correlation,
        summary="",
        summary_mode="rule_based",
    )
    draft.summary = summarize_exploration(draft)
    if use_llm:
        llm_client = build_llm_client(config_path=config_path, model=model)
        prompt_text = load_prompt_text("exploration_prompt.txt")
        llm_payload = ExplorationSummaryInput(
            file_info=file_info,
            aggregate_band_powers=aggregate_band_powers,
            aggregate_mean_correlation=aggregate_mean_correlation,
            n_windows=len(window_results),
            window_highlights=[
                {
                    "start_sec": window.start_sec,
                    "end_sec": window.end_sec,
                    "aggregate_band_powers": window.band_psd.get("aggregate_band_powers", {}),
                    "mean_correlation": window.symmetry.get("mean_correlation"),
                }
                for window in window_results[:5]
            ],
        )
        if isinstance(llm_client, OpenAICompatibleLLMClient):
            llm_output = llm_client.summarize_exploration(
                llm_payload,
                prompt_text=prompt_text,
                perform_request=True,
            )
        else:
            llm_output = llm_client.summarize_exploration(
                llm_payload,
                prompt_text=prompt_text,
            )
        draft.summary = llm_output.summary_text
        draft.summary_mode = "llm"
    return draft
