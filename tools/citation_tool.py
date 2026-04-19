"""
tools/citation_tool.py — Citation network traversal tool.

Follows citation links from seed papers to discover related work.
This is particularly effective for gap_analysis and broad_survey queries
because citation graphs encode semantic proximity that keyword search misses.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from config import SimulationConfig
from environment.corpus import CorpusGenerator, SimulatedPaper
from tools.base_tool import BaseTool, ToolInput, ToolResult

logger = logging.getLogger(__name__)


class CitationAnalysisTool(BaseTool):
    """
    Citation graph traversal.

    Strategy
    --------
    1. Select the highest-quality seed paper from already-retrieved set.
    2. BFS over the citation graph for up to `depth` hops.
    3. Score discovered papers by (quality × topic_relevance).
    4. Return top-k new papers not already in the retrieved set.

    Optimal query types: gap_analysis (depth-2), broad_survey (depth-1).
    """

    def __init__(
        self,
        corpus: CorpusGenerator,
        cfg: SimulationConfig,
        depth: int = 2,
    ) -> None:
        super().__init__("citation_analysis", cost=cfg.tool_costs["citation_analysis"])
        self.corpus = corpus
        self.depth = depth
        self.cfg = cfg

    def run(self, tool_input: ToolInput) -> ToolResult:
        task = tool_input.task
        seen_ids = tool_input.already_retrieved_ids
        already_retrieved = tool_input.already_retrieved

        if not already_retrieved:
            # No seed papers: do a targeted search first as fallback
            candidates = self.corpus.search_by_embedding(
                task.query_embedding, top_k=5, noise_std=self.cfg.tool_noise_std
            )
            seed_papers = [p for p, _ in candidates]
        else:
            # Pick up to 3 highest-quality seeds
            seed_papers = sorted(
                already_retrieved, key=lambda p: p.quality, reverse=True
            )[:3]

        # BFS over citation graph
        discovered: List[SimulatedPaper] = []
        visited_ids = set(seen_ids)
        for seed in seed_papers:
            cited = self.corpus.get_citations(seed.paper_id, depth=self.depth)
            for p in cited:
                if p.paper_id not in visited_ids:
                    discovered.append(p)
                    visited_ids.add(p.paper_id)

        if not discovered:
            return ToolResult(
                tool_name=self.name,
                papers_found=[],
                relevance_scores=[],
                metadata={"depth": self.depth, "seeds": len(seed_papers)},
                cost=self.cost,
                success=False,
                error_message="No new papers found via citation traversal",
            )

        # Score by quality × topic relevance
        scored = [
            (p, p.quality * p.relevance_per_topic[task.topic_id])
            for p in discovered
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top_papers    = [p for p, _ in scored[:15]]
        top_relevances = [float(r) for _, r in scored[:15]]

        logger.debug("CitationTool found %d papers via BFS (depth=%d)", len(top_papers), self.depth)
        return ToolResult(
            tool_name=self.name,
            papers_found=top_papers,
            relevance_scores=top_relevances,
            metadata={"depth": self.depth, "seeds": len(seed_papers), "total_explored": len(discovered)},
            cost=self.cost,
        )
