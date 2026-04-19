"""
rl/reward_calculator.py — Centralised reward computation with normalisation.

Provides two calculators:
  ToolRewardCalculator   — for the DQN (tool selection in RetrievalAgent)
  RoutingRewardCalculator — for the PPO (agent routing in ControllerAgent)

Both calculators maintain running statistics for online normalisation so
that the scale of rewards remains consistent throughout training.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from config import OPTIMAL_TOOL_SEQUENCES, AGENT_NAMES


# ---------------------------------------------------------------------------
# Running statistics
# ---------------------------------------------------------------------------

class RunningStats:
    """Welford online mean / std for reward normalisation."""

    def __init__(self, window: int = 1000) -> None:
        self._vals: deque = deque(maxlen=window)

    def update(self, x: float) -> None:
        self._vals.append(x)

    @property
    def mean(self) -> float:
        return float(np.mean(self._vals)) if self._vals else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self._vals)) + 1e-8 if len(self._vals) > 1 else 1.0

    def normalise(self, x: float) -> float:
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Tool reward calculator
# ---------------------------------------------------------------------------

class ToolRewardCalculator:
    """
    Computes per-step rewards for the DQN tool-selection agent.

    Components (all in ℝ)
    ---------------------
    base_reward        from environment (quality × relevance − cost etc.)
    sequence_bonus     if the chosen tool matches the optimal sequence position
    diversity_bonus    if the tool hasn't been used before this episode
    budget_shaping     small penalty proportional to remaining budget wasted
    """

    # Weights
    W_BASE       = 1.0
    W_SEQUENCE   = 0.3
    W_DIVERSITY  = 0.1
    W_BUDGET     = -0.05

    def __init__(self) -> None:
        self._stats = RunningStats(window=2000)

    def compute(
        self,
        base_reward: float,
        tool_id: int,
        query_type: int,
        step_index: int,        # 0-based step within episode
        tool_history_mask: np.ndarray,  # binary (7,)
        budget_remaining: float,
    ) -> float:
        """Return the shaped, normalised reward for this tool use."""

        # Sequence alignment bonus
        optimal_seq = OPTIMAL_TOOL_SEQUENCES.get(query_type, [])
        sequence_bonus = 0.0
        if step_index < len(optimal_seq) and tool_id == optimal_seq[step_index]:
            sequence_bonus = 1.0
        elif step_index < len(optimal_seq) and tool_id in optimal_seq:
            sequence_bonus = 0.3  # partial credit for using a relevant tool

        # Diversity bonus: first use of this tool
        diversity_bonus = float(tool_history_mask[tool_id] == 0)

        # Budget efficiency shaping
        budget_shaping = self.W_BUDGET * (1.0 - budget_remaining)

        raw = (
            self.W_BASE     * base_reward
            + self.W_SEQUENCE  * sequence_bonus
            + self.W_DIVERSITY * diversity_bonus
            + budget_shaping
        )

        self._stats.update(raw)
        return raw  # return un-normalised; normalisation happens at train time

    def normalise_batch(self, rewards: np.ndarray) -> np.ndarray:
        """Normalise a batch of raw rewards using running statistics."""
        return (rewards - self._stats.mean) / self._stats.std


# ---------------------------------------------------------------------------
# Routing reward calculator
# ---------------------------------------------------------------------------

# Optimal agent for each task type (based on agent specialisation)
OPTIMAL_AGENT_FOR_TASK: Dict[int, int] = {
    0: 1,  # broad_survey   → retrieval_agent
    1: 1,  # specific_fact  → retrieval_agent (then quality)
    2: 2,  # methodology    → analysis_agent
    3: 2,  # comparison     → analysis_agent
    4: 2,  # gap_analysis   → analysis_agent
}

# Secondary best agent
SECOND_BEST_AGENT_FOR_TASK: Dict[int, int] = {
    0: 2,  # broad_survey   → analysis as fallback
    1: 3,  # specific_fact  → quality for verification
    2: 1,  # methodology    → retrieval for extra papers
    3: 3,  # comparison     → quality for synthesis
    4: 1,  # gap_analysis   → retrieval for coverage
}


class RoutingRewardCalculator:
    """
    Computes per-routing rewards for the PPO agent.

    The reward signal reflects:
    1. task_completion_quality  — how well the routed agent completed the task
    2. routing_fit              — whether the chosen agent was optimal
    3. load_balance             — penalise if one agent is always overloaded
    4. latency_penalty          — penalise slow agents (proxy for efficiency)
    """

    W_QUALITY  = 1.5
    W_FIT      = 0.5
    W_BALANCE  = -0.2
    W_LATENCY  = -0.1

    def __init__(self) -> None:
        self._stats = RunningStats(window=2000)
        self._agent_task_counts = np.zeros(len(AGENT_NAMES), dtype=np.float32)

    def compute(
        self,
        task_completion_quality: float,   # 0-1
        agent_id: int,
        query_type: int,
        agent_steps_taken: int,           # proxy for latency
        max_steps: int = 15,
    ) -> float:
        """Return shaped routing reward."""
        self._agent_task_counts[agent_id] += 1

        # Routing fit
        optimal = OPTIMAL_AGENT_FOR_TASK.get(query_type, 1)
        second  = SECOND_BEST_AGENT_FOR_TASK.get(query_type, 2)
        if agent_id == optimal:
            routing_fit = 1.0
        elif agent_id == second:
            routing_fit = 0.5
        else:
            routing_fit = 0.0

        # Load balance: penalise high variance in agent utilisation
        total = self._agent_task_counts.sum() + 1e-8
        agent_fracs = self._agent_task_counts / total
        load_imbalance = float(np.std(agent_fracs))

        # Latency proxy
        latency_frac = agent_steps_taken / (max_steps + 1e-8)

        raw = (
            self.W_QUALITY * task_completion_quality
            + self.W_FIT     * routing_fit
            + self.W_BALANCE * load_imbalance
            + self.W_LATENCY * latency_frac
        )

        self._stats.update(raw)
        return raw

    @property
    def agent_utilisation(self) -> np.ndarray:
        """Fraction of tasks routed to each agent (for diagnostics)."""
        total = self._agent_task_counts.sum() + 1e-8
        return self._agent_task_counts / total
