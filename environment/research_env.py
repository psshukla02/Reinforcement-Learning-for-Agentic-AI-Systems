"""
environment/research_env.py — Gym-compatible research simulation environment.

Each episode represents one research task.  The environment tracks retrieved papers,
remaining budget, and step count, then returns scalar rewards after each tool use.

This is the ground truth simulator against which both the DQN (tool selection) and
PPO (agent routing) are trained.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    TOOL_INDEX, TOOL_NAMES, QUERY_TYPE_NAMES,
    OPTIMAL_TOOL_SEQUENCES, SimulationConfig,
)
from environment.corpus import CorpusGenerator, ResearchTask, SimulatedPaper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-episode episode state
# ---------------------------------------------------------------------------

class EpisodeState:
    """Mutable state for one research episode."""

    def __init__(self, task: ResearchTask, max_steps: int, initial_budget: float) -> None:
        self.task = task
        self.max_steps = max_steps
        self.budget = initial_budget

        self.step: int = 0
        self.done: bool = False

        self.retrieved_papers: List[SimulatedPaper] = []
        self.retrieved_relevances: List[float] = []
        self.retrieved_ids: set = set()

        # Per-tool tracking
        self.tool_history_mask = np.zeros(len(TOOL_NAMES), dtype=np.float32)
        self.tool_outcome_history = np.zeros(len(TOOL_NAMES), dtype=np.float32)
        self.tool_use_counts = np.zeros(len(TOOL_NAMES), dtype=np.int32)

        # Cumulative reward for this episode
        self.cumulative_reward: float = 0.0


# ---------------------------------------------------------------------------
# Main environment
# ---------------------------------------------------------------------------

class ResearchEnvironment:
    """
    Simulates a research task episode.

    The agent interacts by selecting a tool (integer action 0-6).
    The environment returns (next_state, reward, done, info).

    Reward shaping
    --------------
    r = α·quality_gain  +  β·novelty_bonus  +  γ·coverage_bonus
        - δ·cost  -  ε·redundancy_penalty  +  ζ·completion_bonus

    α=1.0, β=0.5, γ=0.3, δ=1.0, ε=0.4, ζ=2.0
    """

    ALPHA = 1.0   # quality weight
    BETA  = 0.5   # novelty weight
    GAMMA = 0.3   # coverage weight
    DELTA = 1.0   # cost penalty weight
    EPSILON = 0.4 # redundancy penalty weight
    ZETA  = 2.0   # completion bonus weight

    def __init__(self, corpus: CorpusGenerator, cfg: SimulationConfig, seed: int = 42) -> None:
        self.corpus = corpus
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._episode_state: Optional[EpisodeState] = None
        self._task_counter: int = 0

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(
        self,
        query_type: Optional[int] = None,
        topic_id: Optional[int] = None,
    ) -> Tuple[EpisodeState, ResearchTask]:
        """Start a new episode.  Returns (episode_state, task)."""
        task = self.corpus.generate_task(
            task_id=self._task_counter,
            query_type=query_type,
            topic_id=topic_id,
        )
        self._task_counter += 1
        self._episode_state = EpisodeState(
            task=task,
            max_steps=self.cfg.max_steps_per_episode,
            initial_budget=1.0,
        )
        return self._episode_state, task

    def step(self, tool_id: int) -> Tuple[EpisodeState, float, bool, Dict[str, Any]]:
        """
        Execute one tool and return (next_state, reward, done, info).

        Parameters
        ----------
        tool_id : int  0-6 as defined in config.TOOL_NAMES
        """
        assert self._episode_state is not None, "Call reset() before step()"
        es = self._episode_state

        if es.done:
            logger.warning("step() called on a completed episode")
            return es, 0.0, True, {}

        tool_name = TOOL_NAMES[tool_id]
        cost = self.cfg.tool_costs[tool_name]

        # Check budget
        if es.budget < cost:
            # Out of budget — terminate with small penalty
            es.done = True
            return es, -0.2, True, {"reason": "budget_exhausted"}

        # Execute tool → retrieve papers
        new_papers, relevances = self._execute_tool(tool_id, es)

        # Update episode state
        reward = self._compute_reward(tool_id, new_papers, relevances, cost, es)
        self._update_state(es, tool_id, new_papers, relevances, cost, reward)

        es.step += 1
        es.cumulative_reward += reward

        done = es.step >= es.max_steps or es.budget <= 0.0
        es.done = done

        info = {
            "tool": tool_name,
            "new_papers": len(new_papers),
            "total_retrieved": len(es.retrieved_papers),
            "budget_remaining": es.budget,
            "step": es.step,
        }
        return es, reward, done, info

    def compute_final_score(self) -> Dict[str, float]:
        """
        Called at episode end.  Computes precision, recall, F1 against
        the ground-truth paper set, plus quality and efficiency metrics.
        """
        assert self._episode_state is not None
        es = self._episode_state
        gt = set(es.task.ground_truth_paper_ids)
        retrieved = es.retrieved_ids

        tp = len(gt & retrieved)
        precision = tp / (len(retrieved) + 1e-8)
        recall = tp / (len(gt) + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        avg_quality = (
            float(np.mean([p.quality for p in es.retrieved_papers]))
            if es.retrieved_papers else 0.0
        )
        avg_novelty = (
            float(np.mean([p.novelty for p in es.retrieved_papers]))
            if es.retrieved_papers else 0.0
        )
        budget_efficiency = 1.0 - es.budget   # fraction of budget used

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "avg_quality": avg_quality,
            "avg_novelty": avg_novelty,
            "budget_used": budget_efficiency,
            "steps_used": es.step,
            "total_retrieved": len(es.retrieved_papers),
            "cumulative_reward": es.cumulative_reward,
        }

    # ------------------------------------------------------------------
    # Tool execution simulator
    # ------------------------------------------------------------------

    def _execute_tool(
        self,
        tool_id: int,
        es: EpisodeState,
    ) -> Tuple[List[SimulatedPaper], List[float]]:
        """
        Simulate what a tool returns.

        Each tool has different precision/recall characteristics depending on
        the query type.  This is the key non-stationarity the DQN must learn.
        """
        tool_name = TOOL_NAMES[tool_id]
        task = es.task

        # How well does this tool fit this query type?
        fit = self._tool_query_fit(tool_id, task.query_type)

        # Number of papers retrieved (tool-specific range)
        base_k = {
            "broad_search": 20,
            "targeted_search": 8,
            "citation_analysis": 15,
            "methodology_extraction": 6,
            "fact_verification": 4,
            "cross_reference": 12,
            "novelty_assessment": 5,
        }[tool_name]

        k = max(1, int(base_k * fit + self.rng.integers(-2, 3)))
        noise_std = self.cfg.tool_noise_std * (2.0 - fit)  # bad-fit tools are noisier

        # Retrieve papers from corpus using the query embedding
        candidates = self.corpus.search_by_embedding(
            task.query_embedding, top_k=k * 3, noise_std=noise_std
        )

        # Filter to top-k, excluding already retrieved papers
        new_results = [
            (paper, rel) for paper, rel in candidates
            if paper.paper_id not in es.retrieved_ids
        ][:k]

        new_papers = [p for p, _ in new_results]
        relevances = [r for _, r in new_results]

        # Citation_analysis follows citation links
        if tool_name == "citation_analysis" and es.retrieved_papers:
            seed_paper = self.rng.choice(es.retrieved_papers)
            cited = self.corpus.get_citations(seed_paper.paper_id, depth=1)
            for p in cited[:5]:
                if p.paper_id not in es.retrieved_ids:
                    new_papers.append(p)
                    rel = float(np.dot(p.embedding, task.query_embedding))
                    relevances.append(max(0.0, rel))

        return new_papers, relevances

    def _tool_query_fit(self, tool_id: int, query_type: int) -> float:
        """
        Returns a scalar in [0.5, 1.5] reflecting how appropriate
        tool_id is for query_type.

        This matrix is the ground truth the DQN must discover.
        """
        # rows = query_type (0-4), cols = tool_id (0-6)
        # Values > 1.0 → better than average, < 1.0 → worse
        FIT_MATRIX = np.array([
            # broad targeted citation method fact    crossref novelty
            [1.5,   0.7,     1.3,     0.6,   0.5,   1.2,     0.8],  # broad_survey
            [0.7,   1.5,     0.8,     0.9,   1.4,   0.9,     1.1],  # specific_fact
            [0.8,   1.4,     0.9,     1.5,   1.0,   1.2,     0.7],  # methodology
            [1.3,   0.9,     1.0,     0.8,   0.9,   1.5,     1.3],  # comparison
            [1.2,   0.8,     1.4,     0.7,   0.6,   1.0,     1.5],  # gap_analysis
        ], dtype=np.float32)
        return float(FIT_MATRIX[query_type, tool_id])

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        tool_id: int,
        new_papers: List[SimulatedPaper],
        relevances: List[float],
        cost: float,
        es: EpisodeState,
    ) -> float:
        """Multi-component shaped reward."""

        if not new_papers:
            return -cost * self.DELTA

        qualities = np.array([p.quality for p in new_papers])
        novelties = np.array([p.novelty for p in new_papers])
        rels = np.array(relevances)

        # How many new papers are in the ground truth set?
        gt_set = set(es.task.ground_truth_paper_ids)
        gt_hits = sum(1 for p in new_papers if p.paper_id in gt_set)
        gt_fraction = gt_hits / (len(gt_set) + 1e-8)

        # Quality gain: weighted sum of (quality × relevance)
        quality_gain = float(np.mean(qualities * np.clip(rels, 0, 1)))

        # Novelty bonus: new knowledge added
        novelty_bonus = float(np.mean(novelties))

        # Coverage bonus: ground-truth recall improvement
        coverage_bonus = gt_fraction

        # Cost penalty
        cost_penalty = cost

        # Redundancy penalty: fraction already seen
        already_seen = sum(
            1 for p in new_papers if p.paper_id in es.retrieved_ids
        )
        redundancy = already_seen / (len(new_papers) + 1e-8)
        redundancy_penalty = redundancy

        # Tool-fit bonus: reward aligns with how well the tool fits the query
        fit = self._tool_query_fit(tool_id, es.task.query_type)
        fit_bonus = (fit - 1.0) * 0.3  # range [-0.15, +0.15]

        # Exploration bonus: reward for using a new tool
        exploration_bonus = 0.1 if es.tool_history_mask[tool_id] == 0 else 0.0

        reward = (
            self.ALPHA  * quality_gain
            + self.BETA   * novelty_bonus
            + self.GAMMA  * coverage_bonus
            - self.DELTA  * cost_penalty
            - self.EPSILON * redundancy_penalty
            + fit_bonus
            + exploration_bonus
        )

        # Stochastic noise (real retrieval is noisy)
        noise = float(self.rng.normal(0, self.cfg.tool_noise_std))
        return float(np.clip(reward + noise, -1.0, 3.0))

    # ------------------------------------------------------------------
    # State update
    # ------------------------------------------------------------------

    def _update_state(
        self,
        es: EpisodeState,
        tool_id: int,
        new_papers: List[SimulatedPaper],
        relevances: List[float],
        cost: float,
        reward: float,
    ) -> None:
        for p, r in zip(new_papers, relevances):
            if p.paper_id not in es.retrieved_ids:
                es.retrieved_papers.append(p)
                es.retrieved_relevances.append(r)
                es.retrieved_ids.add(p.paper_id)

        # Running average of tool outcomes
        n = es.tool_use_counts[tool_id]
        es.tool_outcome_history[tool_id] = (
            es.tool_outcome_history[tool_id] * n + reward
        ) / (n + 1)
        es.tool_use_counts[tool_id] += 1
        es.tool_history_mask[tool_id] = 1.0
        es.budget -= cost
        es.budget = max(0.0, es.budget)
