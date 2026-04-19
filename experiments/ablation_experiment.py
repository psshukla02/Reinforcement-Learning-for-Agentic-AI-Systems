"""
experiments/ablation_experiment.py — Ablation studies.

Studies:
  A. DQN-only : RL tool selection, random routing (no PPO)
  B. PPO-only : RL routing, random tool selection (no DQN)
  C. Full RL  : both DQN + PPO (reference, from rl_experiment.py)
  D. Baseline : no RL (from baseline_experiment.py)
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np

from config import IRASConfig, DEFAULT_CONFIG, TOOL_NAMES
from experiments.metrics import EpisodeMetrics, MetricsTracker
from experiments.rl_experiment import build_system

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Random tool policy (replaces DQN in PPO-only ablation)
# ---------------------------------------------------------------------------

class RandomToolPolicy:
    """Selects tools uniformly at random (no learning)."""

    def __init__(self, n_actions: int = 7, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.epsilon = 1.0  # for metrics compat

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        return int(self.rng.integers(0, self.n_actions))

    def store_transition(self, *args) -> None:
        pass

    def update(self) -> None:
        return None

    def decay_epsilon(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Random routing policy (replaces PPO in DQN-only ablation)
# ---------------------------------------------------------------------------

class RandomRoutingPolicy:
    """Routes tasks uniformly at random (no learning)."""

    def __init__(self, n_agents: int = 4, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_agents = n_agents

    def get_action_and_value(
        self, state: np.ndarray, greedy: bool = False
    ) -> Tuple[int, float, float]:
        return int(self.rng.integers(0, self.n_agents)), 0.0, 0.0

    def store_transition(self, *args, **kwargs) -> None:
        pass

    def is_rollout_complete(self) -> bool:
        return False

    def update(self, last_value: float) -> Dict:
        return {}


# ---------------------------------------------------------------------------
# Ablation: DQN-only (no PPO routing)
# ---------------------------------------------------------------------------

def run_dqn_only(
    cfg: IRASConfig = DEFAULT_CONFIG,
    n_episodes: int = 2000,
    seed: int = 42,
    verbose: bool = True,
) -> MetricsTracker:
    """
    DQN-only ablation: tool selection is learned; routing is random.
    """
    logger.info("=== ABLATION: DQN-only  (n=%d) ===", n_episodes)
    controller, corpus, env = build_system(cfg=cfg, seed=seed, training=True)

    # Replace PPO with random routing
    controller.ppo = RandomRoutingPolicy(seed=seed)

    tracker = MetricsTracker(name="dqn_only")
    rng = np.random.default_rng(seed)

    for ep in range(n_episodes):
        query_type = int(rng.integers(0, 5))
        task = corpus.generate_task(task_id=ep, query_type=query_type)

        result = controller.process_task({"task": task, "training": True})
        synthesis  = result["synthesis"]
        retrieval  = result["retrieval"]
        final_score = retrieval["final_score"]

        m = EpisodeMetrics(
            episode_id=ep,
            query_type=task.query_type,
            task_complexity=task.complexity,
            precision=final_score["precision"],
            recall=final_score["recall"],
            f1=final_score["f1"],
            num_retrieved=final_score["total_retrieved"],
            cumulative_reward=final_score["cumulative_reward"],
            dqn_epsilon=controller.retrieval_agent.dqn.epsilon,
            dqn_loss=retrieval.get("dqn_loss"),
            steps_used=final_score["steps_used"],
            budget_used=final_score["budget_used"],
            avg_quality=final_score["avg_quality"],
            avg_novelty=final_score["avg_novelty"],
            final_synthesis_score=synthesis.final_quality_score,
            routing_action=result["routing_action"],
            ppo_reward=0.0,
        )
        tracker.record(m)

        if verbose and (ep + 1) % 400 == 0:
            stats = tracker.compute_statistics(last_n=200)
            logger.info(
                "DQN-only ep %4d  F1=%.3f  reward=%.3f  ε=%.3f",
                ep + 1, stats["f1_mean"], stats["reward_mean"],
                controller.retrieval_agent.dqn.epsilon,
            )

    return tracker


# ---------------------------------------------------------------------------
# Ablation: PPO-only (no DQN tool selection)
# ---------------------------------------------------------------------------

def run_ppo_only(
    cfg: IRASConfig = DEFAULT_CONFIG,
    n_episodes: int = 2000,
    seed: int = 42,
    verbose: bool = True,
) -> MetricsTracker:
    """
    PPO-only ablation: routing is learned; tool selection is random.
    """
    logger.info("=== ABLATION: PPO-only  (n=%d) ===", n_episodes)
    controller, corpus, env = build_system(cfg=cfg, seed=seed, training=True)

    # Replace DQN with random tool selection
    controller.retrieval_agent.dqn = RandomToolPolicy(seed=seed)

    tracker = MetricsTracker(name="ppo_only")
    rng = np.random.default_rng(seed)

    for ep in range(n_episodes):
        query_type = int(rng.integers(0, 5))
        task = corpus.generate_task(task_id=ep, query_type=query_type)

        result = controller.process_task({"task": task, "training": True})
        synthesis  = result["synthesis"]
        retrieval  = result["retrieval"]
        final_score = retrieval["final_score"]

        m = EpisodeMetrics(
            episode_id=ep,
            query_type=task.query_type,
            task_complexity=task.complexity,
            precision=final_score["precision"],
            recall=final_score["recall"],
            f1=final_score["f1"],
            num_retrieved=final_score["total_retrieved"],
            cumulative_reward=final_score["cumulative_reward"],
            dqn_epsilon=1.0,
            dqn_loss=None,
            steps_used=final_score["steps_used"],
            budget_used=final_score["budget_used"],
            avg_quality=final_score["avg_quality"],
            avg_novelty=final_score["avg_novelty"],
            final_synthesis_score=synthesis.final_quality_score,
            routing_action=result["routing_action"],
            ppo_reward=result["ppo_reward"],
        )
        tracker.record(m)

        if verbose and (ep + 1) % 400 == 0:
            stats = tracker.compute_statistics(last_n=200)
            logger.info(
                "PPO-only ep %4d  F1=%.3f  reward=%.3f",
                ep + 1, stats["f1_mean"], stats["reward_mean"],
            )

    return tracker


# ---------------------------------------------------------------------------
# Run all ablations
# ---------------------------------------------------------------------------

def run_all_ablations(
    cfg: IRASConfig = DEFAULT_CONFIG,
    n_episodes: int = 2000,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, MetricsTracker]:
    """
    Run DQN-only and PPO-only ablations.
    Returns dict of tracker name → MetricsTracker.
    """
    dqn_tracker = run_dqn_only(cfg, n_episodes, seed, verbose)
    ppo_tracker = run_ppo_only(cfg, n_episodes, seed, verbose)
    return {
        "dqn_only": dqn_tracker,
        "ppo_only": ppo_tracker,
    }
