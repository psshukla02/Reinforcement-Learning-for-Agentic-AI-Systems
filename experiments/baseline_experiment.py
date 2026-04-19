"""
experiments/baseline_experiment.py — Rule-based baseline (no RL).

The baseline uses a fixed, hand-crafted strategy:
  - RetrievalAgent always uses broad_search first, then cross_reference.
  - ControllerAgent always routes to retrieval_agent (index 1).
  - No learning; no epsilon exploration.

This establishes the floor for comparison with RL-enhanced variants.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from config import IRASConfig, DEFAULT_CONFIG, TOOL_INDEX, TOOL_NAMES
from environment.corpus import CorpusGenerator
from environment.research_env import ResearchEnvironment
from experiments.metrics import EpisodeMetrics, MetricsTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule-based policy
# ---------------------------------------------------------------------------

BASELINE_TOOL_SEQUENCE: List[int] = [
    TOOL_INDEX["broad_search"],     # always start with broad search
    TOOL_INDEX["cross_reference"],  # then cross-reference
    TOOL_INDEX["broad_search"],     # broad again if budget allows
    TOOL_INDEX["citation_analysis"],
    TOOL_INDEX["broad_search"],
    TOOL_INDEX["cross_reference"],
]


class RuleBasedRetrievalPolicy:
    """Deterministic rule: cycle through BASELINE_TOOL_SEQUENCE."""

    def __init__(self) -> None:
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def select_action(self, step: int) -> int:
        return BASELINE_TOOL_SEQUENCE[step % len(BASELINE_TOOL_SEQUENCE)]


# ---------------------------------------------------------------------------
# Baseline experiment runner
# ---------------------------------------------------------------------------

def run_baseline(
    cfg: IRASConfig = DEFAULT_CONFIG,
    n_episodes: int = 500,
    seed: int = 42,
    verbose: bool = True,
) -> MetricsTracker:
    """
    Run the rule-based baseline for `n_episodes` episodes.

    Returns
    -------
    MetricsTracker  with all episode metrics recorded.
    """
    logger.info("=== BASELINE EXPERIMENT  (n=%d) ===", n_episodes)
    rng = np.random.default_rng(seed)

    corpus = CorpusGenerator(
        corpus_size=cfg.simulation.corpus_size,
        embedding_dim=cfg.simulation.embedding_dim,
        num_topics=cfg.simulation.num_topics,
        num_subtopics=cfg.simulation.num_subtopics,
        seed=seed,
    )
    env = ResearchEnvironment(corpus, cfg.simulation, seed=seed)
    policy = RuleBasedRetrievalPolicy()
    tracker = MetricsTracker(name="baseline")

    for ep in range(n_episodes):
        # Random query type for each episode (same distribution as RL)
        query_type = int(rng.integers(0, 5))
        episode_state, task = env.reset(query_type=query_type)
        policy.reset()

        while not episode_state.done:
            tool_id = policy.select_action(episode_state.step)
            episode_state, _, _, _ = env.step(tool_id)

        final = env.compute_final_score()

        metrics = EpisodeMetrics(
            episode_id=ep,
            query_type=task.query_type,
            task_complexity=task.complexity,
            precision=final["precision"],
            recall=final["recall"],
            f1=final["f1"],
            num_retrieved=final["total_retrieved"],
            cumulative_reward=final["cumulative_reward"],
            dqn_epsilon=1.0,  # no exploration decay in baseline
            dqn_loss=None,
            steps_used=final["steps_used"],
            budget_used=final["budget_used"],
            avg_quality=final["avg_quality"],
            avg_novelty=final["avg_novelty"],
            final_synthesis_score=final["avg_quality"] * final["recall"],
            routing_action=1,  # always retrieval_agent
            ppo_reward=0.0,
        )
        tracker.record(metrics)

        if verbose and (ep + 1) % 100 == 0:
            stats = tracker.compute_statistics(last_n=100)
            logger.info(
                "Baseline ep %4d  F1=%.3f  reward=%.3f  quality=%.3f",
                ep + 1,
                stats["f1_mean"],
                stats["reward_mean"],
                stats["quality_mean"],
            )

    final_stats = tracker.compute_statistics()
    logger.info(
        "Baseline FINAL  F1=%.3f±%.3f  reward=%.3f±%.3f  success=%.1f%%",
        final_stats["f1_mean"], final_stats["f1_std"],
        final_stats["reward_mean"], final_stats["reward_std"],
        final_stats["success_rate"] * 100,
    )
    return tracker
