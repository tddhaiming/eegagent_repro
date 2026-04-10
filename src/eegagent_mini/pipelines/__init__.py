"""Pipeline entrypoints for exploration and reporting workflows."""

from eegagent_mini.pipelines.exploration import (
    IntervalExplorationResult,
    WindowExplorationResult,
    run_exploration,
    summarize_exploration,
)
from eegagent_mini.pipelines.reporting import (
    ReportFinding,
    ReportResult,
    render_report_markdown,
    run_reporting,
    write_report_markdown,
)

__all__ = [
    "IntervalExplorationResult",
    "ReportFinding",
    "ReportResult",
    "WindowExplorationResult",
    "render_report_markdown",
    "run_exploration",
    "run_reporting",
    "summarize_exploration",
    "write_report_markdown",
]
