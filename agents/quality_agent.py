"""
agents/quality_agent.py — Quality assessment and final synthesis agent.

Responsibilities
----------------
1. De-duplicate the retrieved paper set.
2. Score source reliability (quality × citation proxy).
3. Produce a confidence-weighted final synthesis.
4. Generate a structured final answer with confidence bounds.

This agent acts as the terminal stage in the pipeline.
Its output is the final deliverable to the user.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

from agents.base_agent import BaseAgent
from agents.analysis_agent import AnalysisResult
from environment.corpus import SimulatedPaper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthesis result
# ---------------------------------------------------------------------------

class SynthesisResult:
    """Final answer produced by the QualityAgent."""

    def __init__(
        self,
        task_id: int,
        top_papers: List[SimulatedPaper],
        confidence: float,
        reliability_scores: List[float],
        synthesis_summary: str,
        quality_flags: List[str],
        final_quality_score: float,
    ) -> None:
        self.task_id = task_id
        self.top_papers = top_papers
        self.confidence = confidence
        self.reliability_scores = reliability_scores
        self.synthesis_summary = synthesis_summary
        self.quality_flags = quality_flags
        self.final_quality_score = final_quality_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "num_top_papers": len(self.top_papers),
            "confidence": self.confidence,
            "avg_reliability": float(np.mean(self.reliability_scores)) if self.reliability_scores else 0.0,
            "synthesis_summary": self.synthesis_summary,
            "quality_flags": self.quality_flags,
            "final_quality_score": self.final_quality_score,
        }


# ---------------------------------------------------------------------------
# Quality Agent
# ---------------------------------------------------------------------------

class QualityAgent(BaseAgent):
    """
    Final-stage quality gate.

    Takes the AnalysisResult from the AnalysisAgent, removes duplicates,
    scores reliability, and produces a concise synthesis.
    """

    # Reliability weights
    W_QUALITY  = 0.6
    W_CITATION = 0.3
    W_RECENCY  = 0.1

    def __init__(self, dedup_threshold: float = 0.92) -> None:
        super().__init__("quality_agent")
        self.dedup_threshold = dedup_threshold   # cosine similarity threshold for de-dup

    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Input keys
        ----------
        analysis : AnalysisResult

        Output keys
        -----------
        synthesis : SynthesisResult
        """
        analysis: AnalysisResult = task_input["analysis"]
        self.on_task_start(analysis.task_id, "Quality assessment & synthesis")

        synthesis = self._synthesise(analysis)
        self.on_task_end(analysis.task_id, reward=synthesis.final_quality_score)
        return {"synthesis": synthesis}

    # ------------------------------------------------------------------
    # Synthesis pipeline
    # ------------------------------------------------------------------

    def _synthesise(self, analysis: AnalysisResult) -> SynthesisResult:
        papers = analysis.papers

        # 1. De-duplicate
        unique_papers = self._deduplicate(papers)

        # 2. Reliability scoring
        reliability_scores = [self._reliability(p) for p in unique_papers]

        # 3. Select top papers weighted by reliability
        top_n = min(10, len(unique_papers))
        ranked = sorted(
            zip(unique_papers, reliability_scores),
            key=lambda x: x[1], reverse=True
        )
        top_papers = [p for p, _ in ranked[:top_n]]
        top_rels   = [r for _, r in ranked[:top_n]]

        # 4. Confidence estimate
        if not top_rels:
            confidence = 0.0
        else:
            confidence = float(np.mean(top_rels)) * min(len(top_papers) / 5.0, 1.0)

        # 5. Quality flags
        flags = self._quality_flags(unique_papers, analysis)

        # 6. Text synthesis summary
        summary = self._generate_summary(top_papers, analysis, confidence)

        # 7. Final quality score
        # Dedup ratio: fraction of papers that survived deduplication
        dedup_ratio = len(unique_papers) / (len(papers) + 1e-8)
        fqs = (
            0.4 * analysis.overall_score
            + 0.4 * confidence
            + 0.2 * min(dedup_ratio, 1.0)
        )

        return SynthesisResult(
            task_id=analysis.task_id,
            top_papers=top_papers,
            confidence=confidence,
            reliability_scores=top_rels,
            synthesis_summary=summary,
            quality_flags=flags,
            final_quality_score=float(np.clip(fqs, 0, 1)),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _deduplicate(self, papers: List[SimulatedPaper]) -> List[SimulatedPaper]:
        """Remove near-duplicate papers using cosine similarity."""
        if not papers:
            return []

        embs = np.array([p.embedding for p in papers], dtype=np.float64)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        embs_n = embs / norms

        keep = []
        kept_embs: List[np.ndarray] = []

        for i, paper in enumerate(papers):
            is_dup = False
            for ke in kept_embs:
                sim = float(np.dot(embs_n[i], ke))
                if sim > self.dedup_threshold:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(paper)
                kept_embs.append(embs_n[i])

        removed = len(papers) - len(keep)
        if removed > 0:
            logger.debug("De-duplicated %d/%d papers", removed, len(papers))
        return keep

    def _reliability(self, paper: SimulatedPaper) -> float:
        """Composite reliability score for one paper."""
        quality = paper.quality
        citation_score = np.log1p(paper.citation_count) / np.log1p(100)  # normalise to ~[0,1]
        recency = (paper.year - 2000) / 24.0
        return (
            self.W_QUALITY  * quality
            + self.W_CITATION * float(citation_score)
            + self.W_RECENCY  * recency
        )

    def _quality_flags(
        self,
        papers: List[SimulatedPaper],
        analysis: AnalysisResult,
    ) -> List[str]:
        flags = []
        if analysis.quality_score < 0.4:
            flags.append("LOW_QUALITY: retrieved papers have below-average peer-review scores")
        if analysis.diversity_score < 0.3:
            flags.append("LOW_DIVERSITY: retrieved papers are from a narrow topic range")
        if len(papers) < 5:
            flags.append("LOW_COVERAGE: fewer than 5 unique papers retrieved")
        if analysis.coverage_score > 0.8:
            flags.append("HIGH_COVERAGE: excellent methodological spread")
        if not flags:
            flags.append("QUALITY_OK: no major quality issues detected")
        return flags

    def _generate_summary(
        self,
        papers: List[SimulatedPaper],
        analysis: AnalysisResult,
        confidence: float,
    ) -> str:
        if not papers:
            return "Synthesis failed: no papers retrieved."
        top_year = max(p.year for p in papers)
        avg_qual = float(np.mean([p.quality for p in papers]))
        return (
            f"Synthesised {len(papers)} high-quality papers "
            f"(avg quality={avg_qual:.2f}, most recent={top_year}). "
            f"Confidence: {confidence:.0%}. "
            f"Key findings: {'; '.join(analysis.key_findings[:2])}."
        )
