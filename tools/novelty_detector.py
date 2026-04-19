"""
tools/novelty_detector.py — ★ CUSTOM TOOL: Contextual Novelty Detector.

Motivation
----------
Standard retrieval tools optimise for relevance (are these papers topically
related?) but not for novelty (do these papers add NEW information?).  In
research synthesis, redundancy is costly: reading 10 papers saying the same
thing wastes time and inflates the perceived evidence base.

The NoveltyDetector addresses this by:
  1. Embedding-based deduplication — clusters near-duplicate papers.
  2. Knowledge frontier estimation — approximates the "knowledge boundary"
     of the retrieved set and scores new papers by how far outside that
     boundary they lie.
  3. Temporal novelty — recent papers that cite known papers but extend them
     are flagged as high-novelty.

This tool is called preferentially for gap_analysis and comparison queries
where finding genuinely new perspectives is the primary goal.

Algorithm
---------
Let E = {e_1, …, e_n} be the embeddings of already-retrieved papers.
Let centroid μ = (1/n) Σ e_i.
Let r = (1/n) Σ ||e_i − μ||  (average radius of the knowledge cluster).

For each candidate paper c with embedding e_c:
  dist_to_centroid = ||e_c − μ||
  novelty_score    = tanh((dist_to_centroid − r) / r)  ∈ (−1, 1)

Papers with novelty_score > threshold are considered novel contributions.
Score is further boosted by the paper's own 'novelty' attribute (editorial
novelty as assigned by simulated peer review).

Combined novelty:
  N(c) = 0.6 · tanh_score_normalised  +  0.4 · p.novelty
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from config import SimulationConfig
from environment.corpus import CorpusGenerator, SimulatedPaper
from tools.base_tool import BaseTool, ToolInput, ToolResult

logger = logging.getLogger(__name__)


class NoveltyDetectorTool(BaseTool):
    """
    Identifies papers that push beyond the current knowledge frontier.

    Unlike search tools (which maximise relevance) or analysis tools
    (which inspect paper attributes), the NoveltyDetector measures
    *information gain* — the marginal contribution of each candidate paper
    relative to what the system already knows.

    This is especially valuable for:
    - gap_analysis: finding what has NOT been studied
    - comparison: finding genuinely different approaches
    - broad_survey: avoiding echo-chamber retrieval
    """

    # Weights for combined novelty score
    W_GEOMETRIC  = 0.6   # distance-based novelty
    W_INTRINSIC  = 0.4   # paper's own novelty attribute

    # Threshold: papers below this combined novelty are considered redundant
    NOVELTY_THRESHOLD = 0.35

    def __init__(
        self,
        corpus: CorpusGenerator,
        cfg: SimulationConfig,
        candidate_pool_size: int = 40,
    ) -> None:
        super().__init__("novelty_assessment", cost=cfg.tool_costs["novelty_assessment"])
        self.corpus = corpus
        self.cfg = cfg
        self.candidate_pool_size = candidate_pool_size

    def run(self, tool_input: ToolInput) -> ToolResult:
        task = tool_input.task
        seen_ids = tool_input.already_retrieved_ids
        already_retrieved = tool_input.already_retrieved

        # --- Step 1: gather candidate papers ---
        # Broad search for candidates
        candidates_raw = self.corpus.search_by_embedding(
            task.query_embedding,
            top_k=self.candidate_pool_size,
            noise_std=self.cfg.tool_noise_std,
        )
        candidates = [
            (p, r) for p, r in candidates_raw
            if p.paper_id not in seen_ids
        ]

        if not candidates:
            return ToolResult(
                tool_name=self.name,
                papers_found=[],
                relevance_scores=[],
                cost=self.cost,
                success=False,
                error_message="No unseen candidates available",
            )

        # --- Step 2: compute knowledge frontier ---
        if already_retrieved:
            embs = np.array([p.embedding for p in already_retrieved], dtype=np.float64)
            centroid = embs.mean(axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-8
            # Average radius of existing knowledge cluster
            dists_existing = np.array([
                float(np.linalg.norm(e - centroid)) for e in embs
            ])
            cluster_radius = float(dists_existing.mean()) + 1e-8
        else:
            # No context: use query embedding as centroid, default radius
            centroid = task.query_embedding.copy()
            cluster_radius = 0.5

        # --- Step 3: score each candidate ---
        novelty_scores: List[float] = []
        for paper, relevance in candidates:
            # Geometric novelty
            dist = float(np.linalg.norm(paper.embedding - centroid))
            geom_raw = (dist - cluster_radius) / (cluster_radius + 1e-8)
            geom_score = float(np.tanh(geom_raw))             # ∈ (−1, 1)
            geom_score_norm = (geom_score + 1) / 2.0          # → [0, 1]

            # Temporal novelty boost: recent papers citing known work
            recency = (paper.year - 2000) / 24.0
            cites_known = any(c in seen_ids for c in self.corpus.citation_graph.get(paper.paper_id, []))
            temporal_boost = 0.1 * recency * float(cites_known)

            # Combined novelty score
            combined = (
                self.W_GEOMETRIC * geom_score_norm
                + self.W_INTRINSIC * paper.novelty
                + temporal_boost
            )
            novelty_scores.append(combined)

        # --- Step 4: filter and rank ---
        scored_candidates = list(zip(
            [p for p, _ in candidates],
            [r for _, r in candidates],
            novelty_scores,
        ))

        # Keep only papers above the novelty threshold
        filtered = [
            (p, rel, nov)
            for p, rel, nov in scored_candidates
            if nov >= self.NOVELTY_THRESHOLD
        ]

        if not filtered:
            # Relax threshold if nothing passes
            filtered = sorted(scored_candidates, key=lambda x: x[2], reverse=True)[:3]

        # Sort by combined novelty (primary) then relevance (secondary)
        filtered.sort(key=lambda x: (x[2], x[1]), reverse=True)
        top_n = filtered[:10]

        new_papers    = [p  for p, _, _  in top_n]
        relevances    = [r  for _, r, _  in top_n]
        nov_scores    = [n  for _, _, n  in top_n]

        logger.debug(
            "NoveltyDetector: %d/%d candidates passed threshold (avg_nov=%.3f)",
            len(filtered), len(candidates),
            float(np.mean(nov_scores)) if nov_scores else 0.0,
        )

        # Also compute the fraction of the existing set that is redundant
        redundancy_fraction = self._compute_redundancy(already_retrieved)

        return ToolResult(
            tool_name=self.name,
            papers_found=new_papers,
            relevance_scores=relevances,
            metadata={
                "novelty_scores": nov_scores,
                "cluster_radius": cluster_radius,
                "threshold": self.NOVELTY_THRESHOLD,
                "candidates_evaluated": len(candidates),
                "candidates_passed": len(filtered),
                "existing_set_redundancy": redundancy_fraction,
            },
            cost=self.cost,
        )

    # ------------------------------------------------------------------
    # Auxiliary: redundancy analysis of existing retrieved set
    # ------------------------------------------------------------------

    def _compute_redundancy(self, papers: List[SimulatedPaper]) -> float:
        """
        Estimates fraction of already-retrieved papers that are near-duplicates.

        Uses pairwise cosine similarity; papers with similarity > 0.95 are
        considered duplicates.
        """
        if len(papers) < 2:
            return 0.0

        embs = np.array([p.embedding for p in papers], dtype=np.float64)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        embs_n = embs / norms
        sim_matrix = embs_n @ embs_n.T   # (N, N) cosine similarities

        n = len(papers)
        duplicate_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                if sim_matrix[i, j] > 0.95:
                    duplicate_count += 1

        max_pairs = n * (n - 1) / 2
        return float(duplicate_count / (max_pairs + 1e-8))
