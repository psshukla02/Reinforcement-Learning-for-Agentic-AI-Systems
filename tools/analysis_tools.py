"""
tools/analysis_tools.py — Methodology extraction and fact verification tools.

These tools do not retrieve new papers; instead they analyse papers already
in the retrieved set and return structured metadata.

MethodologyExtractionTool : extracts methodology signals from paper attributes.
FactVerificationTool      : cross-checks factual claims across multiple papers.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

from config import SimulationConfig
from environment.corpus import SimulatedPaper
from tools.base_tool import BaseTool, ToolInput, ToolResult

logger = logging.getLogger(__name__)

# Methodology type labels (mirror corpus.py constants)
METHODOLOGY_LABELS = {0: "empirical", 1: "theoretical", 2: "survey", 3: "benchmark"}


class MethodologyExtractionTool(BaseTool):
    """
    Analyses the methodology distribution of retrieved papers.

    Returns papers sorted by methodological richness (papers with methodology
    type == 1 [theoretical] or 3 [benchmark] score higher for methodology queries).
    Optimal for: methodology query type.
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        super().__init__("methodology_extraction", cost=cfg.tool_costs["methodology_extraction"])

    def run(self, tool_input: ToolInput) -> ToolResult:
        papers = tool_input.already_retrieved
        if not papers:
            return ToolResult(
                tool_name=self.name,
                papers_found=[],
                relevance_scores=[],
                cost=self.cost,
                success=False,
                error_message="No papers to extract methodology from",
            )

        # Score: theoretical + benchmark papers get higher weight for methodology queries
        def method_score(p: SimulatedPaper) -> float:
            base = p.quality * p.novelty
            # Theoretical and benchmark papers are more methodologically informative
            method_bonus = {0: 0.8, 1: 1.5, 2: 0.5, 3: 1.3}.get(p.methodology_type, 1.0)
            return base * method_bonus

        scored = sorted(papers, key=method_score, reverse=True)

        # Return the top-8 most methodology-rich papers
        top_papers = scored[:8]
        relevances = [method_score(p) for p in top_papers]
        # Normalise relevance to [0,1]
        max_r = max(relevances) if relevances else 1.0
        relevances = [r / (max_r + 1e-8) for r in relevances]

        # Build methodology distribution metadata
        method_dist: Dict[str, int] = {}
        for p in papers:
            label = METHODOLOGY_LABELS.get(p.methodology_type, "unknown")
            method_dist[label] = method_dist.get(label, 0) + 1

        logger.debug("MethodologyExtraction: %s", method_dist)
        return ToolResult(
            tool_name=self.name,
            papers_found=top_papers,
            relevance_scores=relevances,
            metadata={"methodology_distribution": method_dist},
            cost=self.cost,
        )


class FactVerificationTool(BaseTool):
    """
    Simulates fact-checking by looking for papers that corroborate high-quality
    claims.  Returns papers with the highest quality × citation_count product,
    as heavily-cited, high-quality papers are proxies for verified facts.

    Optimal for: specific_fact query type.
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        super().__init__("fact_verification", cost=cfg.tool_costs["fact_verification"])

    def run(self, tool_input: ToolInput) -> ToolResult:
        papers = tool_input.already_retrieved
        if not papers:
            return ToolResult(
                tool_name=self.name,
                papers_found=[],
                relevance_scores=[],
                cost=self.cost,
                success=False,
                error_message="No papers to verify facts against",
            )

        # Score: quality × log(citation_count + 1) — verifiability proxy
        def verify_score(p: SimulatedPaper) -> float:
            return p.quality * np.log1p(p.citation_count)

        scored = sorted(papers, key=verify_score, reverse=True)
        top_papers = scored[:4]
        relevances = [float(verify_score(p)) for p in top_papers]
        max_r = max(relevances) if relevances else 1.0
        relevances = [r / (max_r + 1e-8) for r in relevances]

        return ToolResult(
            tool_name=self.name,
            papers_found=top_papers,
            relevance_scores=relevances,
            metadata={"verification_mode": "citation_quality_proxy"},
            cost=self.cost,
        )
