"""
agents/analysis_agent.py — Deep analysis of retrieved papers.

Responsibilities
----------------
1. Identify key findings across retrieved papers.
2. Extract methodology patterns.
3. Detect research gaps (papers pointing to open problems).
4. Score the overall quality and diversity of the retrieved set.
5. Produce a structured AnalysisResult for downstream synthesis.

This agent has no RL component — it applies deterministic analytical functions
to the retrieved document set.  Its quality depends on what the RetrievalAgent
found, making it a downstream consumer of DQN-learned retrieval.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from agents.base_agent import BaseAgent
from config import QUERY_TYPE_NAMES
from environment.corpus import SimulatedPaper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Analysis result container
# ---------------------------------------------------------------------------

class AnalysisResult:
    """Structured output of the AnalysisAgent."""

    def __init__(
        self,
        task_id: int,
        query_type: int,
        papers: List[SimulatedPaper],
        relevances: List[float],
        key_findings: List[str],
        methodology_summary: Dict[str, float],
        gap_indicators: List[str],
        quality_score: float,
        diversity_score: float,
        coverage_score: float,
    ) -> None:
        self.task_id = task_id
        self.query_type = query_type
        self.papers = papers
        self.relevances = relevances
        self.key_findings = key_findings
        self.methodology_summary = methodology_summary
        self.gap_indicators = gap_indicators
        self.quality_score = quality_score
        self.diversity_score = diversity_score
        self.coverage_score = coverage_score

    @property
    def overall_score(self) -> float:
        """Composite score used by the ControllerAgent as task quality signal."""
        return 0.5 * self.quality_score + 0.3 * self.coverage_score + 0.2 * self.diversity_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "query_type": QUERY_TYPE_NAMES[self.query_type],
            "num_papers": len(self.papers),
            "quality_score": self.quality_score,
            "diversity_score": self.diversity_score,
            "coverage_score": self.coverage_score,
            "overall_score": self.overall_score,
            "key_findings": self.key_findings,
            "methodology_summary": self.methodology_summary,
            "gap_indicators": self.gap_indicators,
        }


# ---------------------------------------------------------------------------
# Analysis Agent
# ---------------------------------------------------------------------------

class AnalysisAgent(BaseAgent):
    """
    Performs deep structural analysis of the retrieved document set.

    Output quality is directly tied to retrieval quality, creating a strong
    incentive gradient for the upstream DQN to retrieve high-quality papers.
    """

    METHODOLOGY_LABELS = {0: "empirical", 1: "theoretical", 2: "survey", 3: "benchmark"}

    def __init__(self, rng: np.random.Generator = None) -> None:
        super().__init__("analysis_agent")
        self.rng = rng or np.random.default_rng(42)

    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Input keys
        ----------
        task_id          : int
        query_type       : int
        retrieved_papers : List[SimulatedPaper]
        relevances       : List[float]

        Output keys
        -----------
        analysis : AnalysisResult
        """
        task_id: int = task_input["task_id"]
        query_type: int = task_input["query_type"]
        papers: List[SimulatedPaper] = task_input["retrieved_papers"]
        relevances: List[float] = task_input.get("relevances", [1.0] * len(papers))

        self.on_task_start(task_id, f"Analysing {len(papers)} papers")

        result = self._analyse(task_id, query_type, papers, relevances)
        self.on_task_end(task_id, reward=result.overall_score)
        return {"analysis": result}

    # ------------------------------------------------------------------
    # Analysis pipeline
    # ------------------------------------------------------------------

    def _analyse(
        self,
        task_id: int,
        query_type: int,
        papers: List[SimulatedPaper],
        relevances: List[float],
    ) -> AnalysisResult:

        quality_score   = self._compute_quality_score(papers, relevances)
        diversity_score = self._compute_diversity(papers)
        coverage_score  = self._compute_coverage(papers, query_type)
        key_findings    = self._extract_findings(papers, query_type)
        method_summary  = self._summarise_methodologies(papers)
        gaps            = self._identify_gaps(papers, query_type)

        return AnalysisResult(
            task_id=task_id,
            query_type=query_type,
            papers=papers,
            relevances=relevances,
            key_findings=key_findings,
            methodology_summary=method_summary,
            gap_indicators=gaps,
            quality_score=quality_score,
            diversity_score=diversity_score,
            coverage_score=coverage_score,
        )

    def _compute_quality_score(
        self, papers: List[SimulatedPaper], relevances: List[float]
    ) -> float:
        if not papers:
            return 0.0
        qualities = np.array([p.quality for p in papers])
        rels = np.array(relevances)
        # Weighted average: quality × relevance
        weights = np.clip(rels, 0, 1)
        if weights.sum() < 1e-8:
            return float(qualities.mean())
        return float(np.average(qualities, weights=weights))

    def _compute_diversity(self, papers: List[SimulatedPaper]) -> float:
        """Diversity = fraction of unique topics covered."""
        if not papers:
            return 0.0
        topics = set(p.topic_id for p in papers)
        return min(len(topics) / 10.0, 1.0)

    def _compute_coverage(self, papers: List[SimulatedPaper], query_type: int) -> float:
        """
        Coverage = how well the retrieved set spans the expected knowledge space
        for the given query type.

        Approximated by the fraction of methodology types present × avg novelty.
        """
        if not papers:
            return 0.0
        method_types = len(set(p.methodology_type for p in papers))
        method_coverage = method_types / 4.0
        avg_novelty = float(np.mean([p.novelty for p in papers]))
        return 0.5 * method_coverage + 0.5 * avg_novelty

    def _extract_findings(
        self, papers: List[SimulatedPaper], query_type: int
    ) -> List[str]:
        """Simulated finding extraction: surface top papers by quality × novelty."""
        if not papers:
            return ["No papers retrieved — cannot extract findings."]

        top = sorted(papers, key=lambda p: p.quality * p.novelty, reverse=True)[:5]
        findings = []
        for i, p in enumerate(top):
            label = self.METHODOLOGY_LABELS.get(p.methodology_type, "unknown")
            findings.append(
                f"[Finding {i+1}] Paper #{p.paper_id} ({label}, year={p.year}): "
                f"quality={p.quality:.2f}, novelty={p.novelty:.2f}, "
                f"citations={p.citation_count}"
            )
        return findings

    def _summarise_methodologies(
        self, papers: List[SimulatedPaper]
    ) -> Dict[str, float]:
        """Return fraction of each methodology type in the retrieved set."""
        if not papers:
            return {}
        counts: Dict[str, int] = {}
        for p in papers:
            label = self.METHODOLOGY_LABELS.get(p.methodology_type, "unknown")
            counts[label] = counts.get(label, 0) + 1
        total = len(papers)
        return {k: v / total for k, v in counts.items()}

    def _identify_gaps(
        self, papers: List[SimulatedPaper], query_type: int
    ) -> List[str]:
        """
        Heuristic gap detection: subtopics or years with no coverage signal a gap.
        """
        if not papers:
            return ["No papers to analyse for gaps."]

        gaps = []
        # Year gap: no papers from last 3 years
        max_year = max(p.year for p in papers)
        if max_year < 2022:
            gaps.append(f"Temporal gap: no papers after {max_year} (possible recent developments missed)")

        # Methodology gap
        method_types_present = set(p.methodology_type for p in papers)
        all_types = {0, 1, 2, 3}
        missing = all_types - method_types_present
        labels = {0: "empirical", 1: "theoretical", 2: "survey", 3: "benchmark"}
        for m in missing:
            gaps.append(f"Methodology gap: no {labels[m]} papers found")

        # Low novelty signal
        avg_novelty = float(np.mean([p.novelty for p in papers]))
        if avg_novelty < 0.3:
            gaps.append("Innovation gap: retrieved papers have low novelty scores")

        if not gaps:
            gaps.append("No obvious gaps detected in the retrieved set")
        return gaps
