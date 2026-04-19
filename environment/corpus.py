"""
environment/corpus.py — Synthetic research corpus.

Generates 500 simulated papers, each with a semantic embedding, quality score,
novelty score, citation graph, and per-topic relevance vector.  No external API
is needed; everything is deterministically seeded NumPy.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SimulatedPaper:
    """One entry in the synthetic corpus."""

    paper_id: int
    topic_id: int                  # primary topic  (0 … num_topics-1)
    subtopic_id: int               # finer category (0 … num_subtopics-1)
    year: int                      # publication year 2000–2024
    quality: float                 # 0-1  — peer-review / impact proxy
    novelty: float                 # 0-1  — how much new knowledge it adds
    methodology_type: int          # 0=empirical 1=theoretical 2=survey 3=benchmark
    citation_count: int            # out-degree in citation graph
    cited_by: List[int]            # paper_ids that cite this paper
    embedding: np.ndarray          # shape (embedding_dim,)
    relevance_per_topic: np.ndarray  # shape (num_topics,) — topic relevance


@dataclass
class ResearchTask:
    """A single research query episode."""

    task_id: int
    query_type: int                # 0-4 as defined in config.QUERY_TYPE_NAMES
    topic_id: int
    complexity: float              # 0-1
    ground_truth_paper_ids: List[int]   # ideal answer set
    query_embedding: np.ndarray    # shape (embedding_dim,)
    description: str               # human-readable query string


# ---------------------------------------------------------------------------
# Corpus generator
# ---------------------------------------------------------------------------

class CorpusGenerator:
    """
    Generates a deterministic synthetic corpus of SimulatedPapers and a
    citation adjacency list.

    Design rationale
    ----------------
    Papers are positioned in a continuous embedding space.  Each topic cluster
    has a centroid; papers are normally distributed around it.  Topic relevance
    is computed as the softmax-normalised negative distance to each centroid.
    This gives the DQN a meaningful signal: targeted_search in the right region
    retrieves high-relevance papers, while broad_search may retrieve many
    low-relevance ones.
    """

    def __init__(
        self,
        corpus_size: int = 500,
        embedding_dim: int = 64,
        num_topics: int = 10,
        num_subtopics: int = 5,
        seed: int = 42,
    ) -> None:
        self.corpus_size = corpus_size
        self.embedding_dim = embedding_dim
        self.num_topics = num_topics
        self.num_subtopics = num_subtopics
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)

        self.papers: List[SimulatedPaper] = []
        self.citation_graph: Dict[int, List[int]] = {}  # paper_id → cited paper_ids
        self.topic_centroids: np.ndarray = np.array([])

        self._build()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_paper(self, paper_id: int) -> SimulatedPaper:
        return self.papers[paper_id]

    def get_papers_by_topic(self, topic_id: int) -> List[SimulatedPaper]:
        return [p for p in self.papers if p.topic_id == topic_id]

    def search_by_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        noise_std: float = 0.05,
    ) -> List[Tuple[SimulatedPaper, float]]:
        """
        Return top-k papers ranked by cosine similarity to query_embedding.
        Gaussian noise simulates real retrieval imperfection.
        """
        q = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        sims = np.array([
            float(np.dot(p.embedding / (np.linalg.norm(p.embedding) + 1e-8), q))
            for p in self.papers
        ])
        # Add retrieval noise
        sims += self.rng.normal(0, noise_std, size=len(sims))
        idx = np.argsort(sims)[::-1][:top_k]
        return [(self.papers[i], float(sims[i])) for i in idx]

    def get_citations(self, paper_id: int, depth: int = 1) -> List[SimulatedPaper]:
        """BFS over citation graph up to `depth` hops."""
        visited = set()
        frontier = [paper_id]
        for _ in range(depth):
            next_frontier = []
            for pid in frontier:
                for cited_id in self.citation_graph.get(pid, []):
                    if cited_id not in visited:
                        visited.add(cited_id)
                        next_frontier.append(cited_id)
            frontier = next_frontier
        return [self.papers[i] for i in visited if i != paper_id]

    def generate_task(
        self,
        task_id: int,
        query_type: Optional[int] = None,
        topic_id: Optional[int] = None,
    ) -> ResearchTask:
        """Create a research task with a query embedding and ground-truth set."""
        qt = query_type if query_type is not None else self.py_rng.randint(0, 4)
        tid = topic_id if topic_id is not None else self.py_rng.randint(0, self.num_topics - 1)
        complexity = float(self.rng.uniform(0.2, 1.0))

        # Query embedding: centroid of the topic + noise scaled by complexity
        base = self.topic_centroids[tid].copy()
        noise = self.rng.normal(0, 0.3 * complexity, size=self.embedding_dim)
        query_emb = base + noise
        query_emb /= np.linalg.norm(query_emb) + 1e-8

        # Ground-truth papers: high-quality + high-relevance papers for this topic
        topic_papers = self.get_papers_by_topic(tid)
        scored = sorted(
            topic_papers,
            key=lambda p: p.quality * p.relevance_per_topic[tid] * p.novelty,
            reverse=True,
        )
        gt_count = max(3, int(len(scored) * 0.12))
        gt_ids = [p.paper_id for p in scored[:gt_count]]

        query_type_strs = [
            "broad_survey", "specific_fact", "methodology", "comparison", "gap_analysis"
        ]
        description = (
            f"[{query_type_strs[qt].upper()}] Research query on topic {tid} "
            f"(complexity={complexity:.2f})"
        )

        return ResearchTask(
            task_id=task_id,
            query_type=qt,
            topic_id=tid,
            complexity=complexity,
            ground_truth_paper_ids=gt_ids,
            query_embedding=query_emb,
            description=description,
        )

    # ------------------------------------------------------------------
    # Private build routines
    # ------------------------------------------------------------------

    def _build(self) -> None:
        logger.info("Building synthetic corpus (%d papers)…", self.corpus_size)
        self._build_centroids()
        self._build_papers()
        self._build_citation_graph()
        logger.info("Corpus ready.  Papers: %d  Citations edges: %d",
                    len(self.papers),
                    sum(len(v) for v in self.citation_graph.values()))

    def _build_centroids(self) -> None:
        """Place num_topics cluster centroids in embedding space."""
        self.topic_centroids = self.rng.normal(0, 1, (self.num_topics, self.embedding_dim))
        # Normalise centroids so they lie on the unit hypersphere
        norms = np.linalg.norm(self.topic_centroids, axis=1, keepdims=True)
        self.topic_centroids /= norms + 1e-8

    def _build_papers(self) -> None:
        """Generate papers distributed around topic centroids."""
        for pid in range(self.corpus_size):
            topic_id = pid % self.num_topics
            subtopic_id = self.py_rng.randint(0, self.num_subtopics - 1)

            # Embedding: centroid + Gaussian scatter
            spread = self.rng.uniform(0.1, 0.6)
            emb = self.topic_centroids[topic_id] + self.rng.normal(0, spread, self.embedding_dim)
            emb /= np.linalg.norm(emb) + 1e-8

            # Relevance to all topics via cosine similarity with centroids
            rel = np.array([float(np.dot(emb, c)) for c in self.topic_centroids])
            rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-8)  # [0,1]

            # Quality: Beta distribution — most papers are mediocre
            quality = float(self.rng.beta(2, 5))
            # Novelty: newer papers tend to be more novel (soft signal)
            year = self.py_rng.randint(2000, 2024)
            novelty_base = (year - 2000) / 24.0  # recency bonus
            novelty = float(np.clip(self.rng.beta(3, 4) * 0.7 + novelty_base * 0.3, 0, 1))

            methodology_type = self.py_rng.randint(0, 3)
            citation_count = int(self.rng.negative_binomial(2, 0.3))  # heavy tail

            paper = SimulatedPaper(
                paper_id=pid,
                topic_id=topic_id,
                subtopic_id=subtopic_id,
                year=year,
                quality=quality,
                novelty=novelty,
                methodology_type=methodology_type,
                citation_count=citation_count,
                cited_by=[],
                embedding=emb,
                relevance_per_topic=rel,
            )
            self.papers.append(paper)

    def _build_citation_graph(self) -> None:
        """
        Create a realistic citation graph: newer papers cite older ones,
        with a preference for high-quality, same-topic papers.
        """
        for pid, paper in enumerate(self.papers):
            if pid == 0:
                self.citation_graph[pid] = []
                continue

            # Number of references this paper makes
            n_refs = min(pid, int(self.rng.integers(2, 12)))
            candidates = list(range(pid))  # can only cite older papers

            # Score candidates: prefer same topic + high quality
            scores = np.array([
                self.papers[c].quality * (
                    2.0 if self.papers[c].topic_id == paper.topic_id else 1.0
                )
                for c in candidates
            ], dtype=float)
            scores = scores / scores.sum()
            # Numerical safety: re-normalise to ensure exact sum=1
            scores = scores / scores.sum()

            refs = list(
                self.rng.choice(candidates, size=min(n_refs, len(candidates)),
                                replace=False, p=scores)
            )
            self.citation_graph[pid] = [int(r) for r in refs]

            # Back-fill cited_by
            for r in refs:
                self.papers[r].cited_by.append(pid)
