"""
tools/search_tool.py — Simulated academic search tools.

BroadSemanticSearch : high recall, lower precision (like a wide keyword search).
TargetedSearch      : high precision, lower recall (like an exact-match query).

Both tools call CorpusGenerator.search_by_embedding() with different
top_k and noise_std values, simulating the precision/recall tradeoff of
real academic databases such as Semantic Scholar, ArXiv, or PubMed.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from config import SimulationConfig
from environment.corpus import CorpusGenerator, SimulatedPaper
from tools.base_tool import BaseTool, ToolInput, ToolResult

logger = logging.getLogger(__name__)


class BroadSemanticSearch(BaseTool):
    """
    Wide semantic search — retrieves many papers with moderate relevance.

    Mimics searching with broad keyword clusters or embedding neighbourhoods.
    Optimal for: broad_survey, comparison, gap_analysis query types.
    """

    def __init__(self, corpus: CorpusGenerator, cfg: SimulationConfig) -> None:
        super().__init__("broad_search", cost=cfg.tool_costs["broad_search"])
        self.corpus = corpus
        self.cfg = cfg

    def run(self, tool_input: ToolInput) -> ToolResult:
        task = tool_input.task
        seen_ids = tool_input.already_retrieved_ids

        # Broad search: high top_k, more noise
        candidates = self.corpus.search_by_embedding(
            task.query_embedding,
            top_k=30,
            noise_std=self.cfg.tool_noise_std * 2.0,  # noisier retrieval
        )

        # Filter already-seen papers
        new_papers: List[SimulatedPaper] = []
        relevances: List[float] = []
        for paper, rel in candidates:
            if paper.paper_id not in seen_ids:
                new_papers.append(paper)
                relevances.append(max(0.0, float(rel)))

        # Cap at 20 results
        new_papers  = new_papers[:20]
        relevances  = relevances[:20]

        logger.debug("BroadSearch found %d new papers", len(new_papers))
        return ToolResult(
            tool_name=self.name,
            papers_found=new_papers,
            relevance_scores=relevances,
            metadata={"query_type": task.query_type, "search_radius": "broad"},
            cost=self.cost,
        )


class TargetedSearch(BaseTool):
    """
    Narrow targeted search — fewer but highly relevant papers.

    Mimics an expert query with exact phrases or narrow subject headings.
    Optimal for: specific_fact, methodology query types.
    """

    def __init__(self, corpus: CorpusGenerator, cfg: SimulationConfig) -> None:
        super().__init__("targeted_search", cost=cfg.tool_costs["targeted_search"])
        self.corpus = corpus
        self.cfg = cfg

    def run(self, tool_input: ToolInput) -> ToolResult:
        task = tool_input.task
        seen_ids = tool_input.already_retrieved_ids

        # Targeted: low top_k, low noise → high precision
        candidates = self.corpus.search_by_embedding(
            task.query_embedding,
            top_k=12,
            noise_std=self.cfg.tool_noise_std * 0.5,  # precise retrieval
        )

        new_papers: List[SimulatedPaper] = []
        relevances: List[float] = []
        for paper, rel in candidates:
            if paper.paper_id not in seen_ids:
                new_papers.append(paper)
                relevances.append(max(0.0, float(rel)))

        new_papers = new_papers[:8]
        relevances = relevances[:8]

        logger.debug("TargetedSearch found %d new papers", len(new_papers))
        return ToolResult(
            tool_name=self.name,
            papers_found=new_papers,
            relevance_scores=relevances,
            metadata={"query_type": task.query_type, "search_radius": "narrow"},
            cost=self.cost,
        )


class CrossReferenceSearch(BaseTool):
    """
    Cross-reference search — compares papers against each other.

    Takes the top retrieved papers, finds the centroid of their embeddings,
    and searches around that centroid.  Useful for finding related/competing
    work.  Optimal for: comparison, broad_survey query types.
    """

    def __init__(self, corpus: CorpusGenerator, cfg: SimulationConfig) -> None:
        super().__init__("cross_reference", cost=cfg.tool_costs["cross_reference"])
        self.corpus = corpus
        self.cfg = cfg

    def run(self, tool_input: ToolInput) -> ToolResult:
        task = tool_input.task
        seen_ids = tool_input.already_retrieved_ids
        already_retrieved = tool_input.already_retrieved

        if not already_retrieved:
            # Fall back to broad search if no context
            candidates = self.corpus.search_by_embedding(
                task.query_embedding, top_k=20, noise_std=self.cfg.tool_noise_std
            )
        else:
            # Centroid of existing retrieved papers
            embs = np.array([p.embedding for p in already_retrieved[:10]])
            centroid = embs.mean(axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-8
            candidates = self.corpus.search_by_embedding(
                centroid, top_k=20, noise_std=self.cfg.tool_noise_std
            )

        new_papers: List[SimulatedPaper] = []
        relevances: List[float] = []
        for paper, rel in candidates:
            if paper.paper_id not in seen_ids:
                new_papers.append(paper)
                relevances.append(max(0.0, float(rel)))

        new_papers = new_papers[:12]
        relevances = relevances[:12]

        return ToolResult(
            tool_name=self.name,
            papers_found=new_papers,
            relevance_scores=relevances,
            metadata={"pivot_papers": len(already_retrieved)},
            cost=self.cost,
        )
