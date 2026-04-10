"""Conservative report generation from exploration results."""

from __future__ import annotations

from eegagent_mini.models import ExplorationResult, ReportResult


class ConservativeReporter:
    """Render structured exploration findings into cautious report text."""

    def build(self, exploration: ExplorationResult) -> ReportResult:
        """Create a conservative report from exploration findings."""
        if exploration.findings:
            impression = (
                "Rule-based exploratory review suggests signal features that may warrant expert review. "
                "These results are not diagnostic."
            )
        else:
            impression = (
                "Rule-based exploratory review did not identify notable heuristic flags in this recording. "
                "Absence of flags does not exclude clinically relevant abnormalities."
            )

        narrative = [finding.summary for finding in exploration.findings]
        if not narrative:
            narrative = [
                "No heuristic exploration flags were produced by the current rule set."
            ]

        recommendations = [
            "Correlate these exploratory findings with expert EEG review and clinical context.",
            "Treat automated outputs as supportive evidence only, not as a clinical conclusion.",
        ]
        if exploration.quality_flags:
            recommendations.append(
                "Review recording quality limitations because they may reduce interpretability."
            )

        return ReportResult(
            metadata=exploration.metadata,
            impression=impression,
            narrative=narrative,
            recommendations=recommendations,
            findings=exploration.findings,
        )
