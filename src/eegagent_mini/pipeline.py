"""End-to-end orchestration for exploration and reporting."""

from __future__ import annotations

from eegagent_mini.edf import EdfReaderProtocol, load_edf
from eegagent_mini.exploration import RuleBasedExplorer
from eegagent_mini.models import ExplorationResult, RecordingData, ReportResult
from eegagent_mini.reporting import ConservativeReporter


class EegAgentMiniPipeline:
    """Compose loading, exploration, and reporting for EEG recordings."""

    def __init__(
        self,
        explorer: RuleBasedExplorer | None = None,
        reporter: ConservativeReporter | None = None,
        edf_reader: EdfReaderProtocol | None = None,
    ) -> None:
        """Initialize pipeline components."""
        self.explorer = explorer or RuleBasedExplorer()
        self.reporter = reporter or ConservativeReporter()
        self.edf_reader = edf_reader

    def explore_file(self, path: str) -> ExplorationResult:
        """Load an EDF file from disk and analyze it."""
        recording = load_edf(path, reader=self.edf_reader)
        return self.explorer.analyze(recording)

    def report_file(self, path: str) -> ReportResult:
        """Load an EDF file, analyze it, and build a conservative report."""
        exploration = self.explore_file(path)
        return self.reporter.build(exploration)

    def explore_recording(self, recording: RecordingData) -> ExplorationResult:
        """Analyze preloaded recording data."""
        return self.explorer.analyze(recording)

    def report_recording(self, recording: RecordingData) -> ReportResult:
        """Report on preloaded recording data."""
        return self.reporter.build(self.explore_recording(recording))
