"""
environment/state_encoder.py — Converts agent observations into fixed-length
numerical vectors suitable for neural network input.

Two encoders are provided:

  DQNStateEncoder  (128-dim)  — used by the RetrievalAgent's DQN
  PPOStateEncoder  (96-dim)   — used by the ControllerAgent's PPO
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config import (
    TOOL_NAMES, AGENT_NAMES, QUERY_TYPE_NAMES,
    DQNConfig, PPOConfig,
)
from environment.corpus import SimulatedPaper, ResearchTask


# ---------------------------------------------------------------------------
# Helper: running normaliser for online standardisation
# ---------------------------------------------------------------------------

class RunningNormaliser:
    """Online Welford mean/variance for normalising state features."""

    def __init__(self, dim: int) -> None:
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float32)
        self.M2 = np.zeros(dim, dtype=np.float32)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.M2 += delta * (x - self.mean)

    @property
    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.mean)
        return np.sqrt(self.M2 / (self.n - 1) + 1e-8)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# DQN State Encoder  (128-dim)
# ---------------------------------------------------------------------------

class DQNStateEncoder:
    """
    Encodes the retrieval agent's observation into a 128-dimensional vector.

    Components
    ----------
    query_features      : 8-dim  — type (one-hot 5) + complexity (1) + topic_norm (1) + budget_frac (1)
    retrieved_summary   : 8-dim  — count_norm, avg_quality, avg_novelty, avg_relevance,
                                   diversity_score, best_quality, worst_quality, coverage
    tool_history        : 7-dim  — binary mask of tools already used this episode
    tool_outcome_history: 7-dim  — average reward obtained each time a tool was used
    step_features       : 2-dim  — step_frac (current_step/max_steps), budget_remaining
    query_embedding     : 64-dim — projected query embedding (first 64 dims of 64-dim emb)
    padding             : 32-dim — future-proof zeros

    Total: 8 + 8 + 7 + 7 + 2 + 64 + 32 = 128
    """

    STATE_DIM: int = 128

    def __init__(self, cfg: DQNConfig, max_steps: int = 15) -> None:
        assert cfg.state_dim == self.STATE_DIM, (
            f"DQNConfig.state_dim must be {self.STATE_DIM}"
        )
        self.max_steps = max_steps
        self.normaliser = RunningNormaliser(self.STATE_DIM)

    def encode(
        self,
        task: ResearchTask,
        retrieved_papers: List[SimulatedPaper],
        retrieved_relevances: List[float],
        tool_history_mask: np.ndarray,        # shape (7,) binary
        tool_outcome_history: np.ndarray,     # shape (7,) avg rewards
        current_step: int,
        budget_remaining: float,
    ) -> np.ndarray:
        """Return a normalised 128-dim state vector."""

        # --- query features (8-dim) ---
        qt_onehot = np.zeros(5, dtype=np.float32)
        qt_onehot[task.query_type] = 1.0
        query_feats = np.concatenate([
            qt_onehot,
            [task.complexity],
            [task.topic_id / 9.0],           # normalise topic id
            [budget_remaining],
        ]).astype(np.float32)                 # 8-dim

        # --- retrieved document summary (8-dim) ---
        n = len(retrieved_papers)
        if n == 0:
            doc_feats = np.zeros(8, dtype=np.float32)
        else:
            qualities = np.array([p.quality for p in retrieved_papers])
            novelties = np.array([p.novelty for p in retrieved_papers])
            relevances = np.array(retrieved_relevances)
            topics = np.array([p.topic_id for p in retrieved_papers])
            diversity = len(np.unique(topics)) / 10.0
            doc_feats = np.array([
                min(n / 50.0, 1.0),           # count (normalised)
                float(qualities.mean()),
                float(novelties.mean()),
                float(relevances.mean()),
                diversity,
                float(qualities.max()),
                float(qualities.min()),
                float((relevances > 0.5).mean()),  # coverage fraction
            ], dtype=np.float32)               # 8-dim

        # --- tool usage features (7 + 7 = 14-dim) ---
        th_mask = tool_history_mask.astype(np.float32)    # 7-dim binary
        th_out  = tool_outcome_history.astype(np.float32)  # 7-dim avg reward

        # --- step features (2-dim) ---
        step_feats = np.array([
            current_step / self.max_steps,
            budget_remaining,
        ], dtype=np.float32)

        # --- query embedding (64-dim) ---
        q_emb = task.query_embedding.astype(np.float32)   # already 64-dim

        # --- padding (32-dim) ---
        padding = np.zeros(32, dtype=np.float32)

        state = np.concatenate([
            query_feats,    # 8
            doc_feats,      # 8
            th_mask,        # 7
            th_out,         # 7
            step_feats,     # 2
            q_emb,          # 64
            padding,        # 32
        ])                  # 128 total

        assert state.shape == (self.STATE_DIM,), state.shape
        self.normaliser.update(state)
        return state.copy()


# ---------------------------------------------------------------------------
# PPO State Encoder  (96-dim)
# ---------------------------------------------------------------------------

class PPOStateEncoder:
    """
    Encodes the controller's observation into a 96-dimensional vector.

    Components
    ----------
    task_features          : 8-dim  — query_type (one-hot 5) + complexity + topic_norm + task_id_mod
    agent_performance      : 16-dim — 4 agents × 4 metrics (success_rate, avg_quality, avg_steps, busy)
    routing_history        : 4-dim  — fraction of tasks routed to each agent this episode
    system_state           : 4-dim  — total_tasks, success_rate, avg_reward, budget_used
    task_queue_features    : 4-dim  — queue_length, avg_complexity, urgent_frac, type_entropy
    query_embedding_proj   : 32-dim — first 32 dims of the 64-dim query embedding
    padding                : 28-dim — zero-padded

    Total: 8 + 16 + 4 + 4 + 4 + 32 + 28 = 96
    """

    STATE_DIM: int = 96

    def __init__(self, cfg: PPOConfig) -> None:
        assert cfg.state_dim == self.STATE_DIM
        self.normaliser = RunningNormaliser(self.STATE_DIM)

    def encode(
        self,
        task: ResearchTask,
        agent_perf: Dict[str, Dict[str, float]],  # agent_name → {metric: value}
        routing_history: np.ndarray,               # shape (4,) — fraction per agent
        system_stats: Dict[str, float],
        task_queue_info: Dict[str, float],
    ) -> np.ndarray:
        """Return a normalised 96-dim state vector."""

        # --- task features (8-dim) ---
        qt = np.zeros(5, dtype=np.float32)
        qt[task.query_type] = 1.0
        task_feats = np.concatenate([
            qt,
            [task.complexity],
            [task.topic_id / 9.0],
            [(task.task_id % 100) / 100.0],
        ]).astype(np.float32)   # 8

        # --- per-agent performance (16-dim) ---
        agent_feats = []
        for aname in AGENT_NAMES:
            perf = agent_perf.get(aname, {})
            agent_feats.extend([
                perf.get("success_rate", 0.5),
                perf.get("avg_quality", 0.5),
                perf.get("avg_steps", 0.5),
                perf.get("busy", 0.0),
            ])
        agent_perf_vec = np.array(agent_feats, dtype=np.float32)  # 16

        # --- routing history (4-dim) ---
        rh = routing_history.astype(np.float32)   # 4

        # --- system state (4-dim) ---
        sys_feats = np.array([
            system_stats.get("total_tasks", 0) / 100.0,
            system_stats.get("success_rate", 0.5),
            system_stats.get("avg_reward", 0.0),
            system_stats.get("budget_used", 0.0),
        ], dtype=np.float32)   # 4

        # --- task queue (4-dim) ---
        q_feats = np.array([
            task_queue_info.get("queue_length", 0) / 10.0,
            task_queue_info.get("avg_complexity", 0.5),
            task_queue_info.get("urgent_frac", 0.0),
            task_queue_info.get("type_entropy", 1.0),
        ], dtype=np.float32)   # 4

        # --- projected query embedding (32-dim) ---
        q_emb_proj = task.query_embedding[:32].astype(np.float32)  # 32

        # --- padding (28-dim) ---
        padding = np.zeros(28, dtype=np.float32)

        state = np.concatenate([
            task_feats,       # 8
            agent_perf_vec,   # 16
            rh,               # 4
            sys_feats,        # 4
            q_feats,          # 4
            q_emb_proj,       # 32
            padding,          # 28
        ])   # 96 total

        assert state.shape == (self.STATE_DIM,), state.shape
        self.normaliser.update(state)
        return state.copy()
