"""Run a minimal exploration and reporting demo on one EEG file.

Example:
    python scripts/run_demo.py --file data/raw/sample.edf --output data/reports/sample_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eegagent_mini.pipelines.exploration import run_exploration
from eegagent_mini.pipelines.reporting import run_reporting, write_report_markdown


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the demo script."""
    parser = argparse.ArgumentParser(prog="run_demo")
    parser.add_argument("--file", required=True, help="Path to an EEG file.")
    parser.add_argument(
        "--output",
        default="data/reports/demo_report.md",
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Exploration start time in seconds.",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=60.0,
        help="Exploration end time in seconds.",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=10.0,
        help="Window size in seconds.",
    )
    parser.add_argument(
        "--max-scan-duration",
        type=float,
        default=60.0,
        help="Maximum scan duration for report generation.",
    )
    return parser


def main() -> int:
    """Run the demo exploration and reporting flow."""
    args = build_parser().parse_args()
    file_path = Path(args.file)
    output_path = Path(args.output)

    exploration = run_exploration(
        str(file_path),
        start_sec=args.start,
        end_sec=args.end,
        window_sec=args.window,
    )
    report = run_reporting(
        str(file_path),
        window_sec=args.window,
        max_scan_duration_sec=args.max_scan_duration,
    )
    written_path = write_report_markdown(report, output_path)

    print("Demo completed.")
    print(f"- File: {exploration.file_info['file_name']}")
    print(f"- Exploration windows: {exploration.n_windows}")
    print(f"- Exploration summary: {exploration.summary}")
    print(f"- Possible report findings: {len(report.possible_abnormal_findings)}")
    print(f"- Report written to: {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
