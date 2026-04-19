"""
experiments/metrics.py — Evaluation metrics and tracking.

Provides:
  EpisodeMetrics     — per-episode data container
  MetricsTracker     — accumulates metrics, computes statistics
  compute_learning_curve() — smoothed reward over training
  generate_comparison_table() — formats baseline vs RL vs ablation
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Per-episode metrics
# ---------------------------------------------------------------------------

@dataclass
class EpisodeMetrics:
    episode_id: int
    query_type: int
    task_complexity: float

    # Retrieval quality
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    num_retrieved: int = 0

    # RL-specific
    cumulative_reward: float = 0.0
    dqn_epsilon: float = 1.0
    dqn_loss: Optional[float] = None

    # Efficiency
    steps_used: int = 0
    budget_used: float = 0.0

    # Quality
    avg_quality: float = 0.0
    avg_novelty: float = 0.0
    final_synthesis_score: float = 0.0

    # Routing
    routing_action: int = 0
    ppo_reward: float = 0.0


# ---------------------------------------------------------------------------
# Metrics tracker
# ---------------------------------------------------------------------------

class MetricsTracker:
    """Accumulates EpisodeMetrics and computes aggregate statistics."""

    def __init__(self, name: str = "experiment") -> None:
        self.name = name
        self.episodes: List[EpisodeMetrics] = []

    def record(self, metrics: EpisodeMetrics) -> None:
        self.episodes.append(metrics)

    def __len__(self) -> int:
        return len(self.episodes)

    # ------------------------------------------------------------------
    # Aggregate statistics
    # ------------------------------------------------------------------

    def compute_statistics(
        self, last_n: Optional[int] = None
    ) -> Dict[str, float]:
        """Compute mean and std of key metrics over the last `last_n` episodes."""
        eps = self.episodes[-last_n:] if last_n else self.episodes
        if not eps:
            return {}

        def _stat(vals: List[float]) -> Tuple[float, float]:
            a = np.array(vals, dtype=np.float64)
            return float(a.mean()), float(a.std())

        f1_vals     = [e.f1     for e in eps]
        rec_vals    = [e.recall for e in eps]
        pre_vals    = [e.precision for e in eps]
        rwd_vals    = [e.cumulative_reward for e in eps]
        qual_vals   = [e.final_synthesis_score for e in eps]
        steps_vals  = [e.steps_used for e in eps]
        budget_vals = [e.budget_used for e in eps]
        novelty_vals = [e.avg_novelty for e in eps]

        f1_m, f1_s       = _stat(f1_vals)
        rec_m, rec_s     = _stat(rec_vals)
        pre_m, pre_s     = _stat(pre_vals)
        rwd_m, rwd_s     = _stat(rwd_vals)
        qual_m, qual_s   = _stat(qual_vals)
        steps_m, steps_s = _stat(steps_vals)
        budget_m, budget_s = _stat(budget_vals)
        nov_m, nov_s     = _stat(novelty_vals)

        success_rate = float(np.mean([e.f1 > 0.3 for e in eps]))

        return {
            "n_episodes":      len(eps),
            "f1_mean":         f1_m,        "f1_std":         f1_s,
            "recall_mean":     rec_m,       "recall_std":     rec_s,
            "precision_mean":  pre_m,       "precision_std":  pre_s,
            "reward_mean":     rwd_m,       "reward_std":     rwd_s,
            "quality_mean":    qual_m,      "quality_std":    qual_s,
            "steps_mean":      steps_m,     "steps_std":      steps_s,
            "budget_mean":     budget_m,    "budget_std":     budget_s,
            "novelty_mean":    nov_m,       "novelty_std":    nov_s,
            "success_rate":    success_rate,
        }

    def get_learning_curve(
        self, metric: str = "cumulative_reward", window: int = 50
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (episode_indices, smoothed_metric_values).
        Uses a moving average with the given window.
        """
        vals = np.array([getattr(e, metric) for e in self.episodes], dtype=np.float64)
        if len(vals) < window:
            return np.arange(len(vals)), vals

        smoothed = np.convolve(vals, np.ones(window) / window, mode="valid")
        indices  = np.arange(window - 1, len(vals))
        return indices, smoothed

    def per_query_type_stats(self) -> Dict[int, Dict[str, float]]:
        """Break down metrics by query type."""
        from config import QUERY_TYPE_NAMES
        result: Dict[int, Dict[str, float]] = {}
        for qt in range(5):
            eps = [e for e in self.episodes if e.query_type == qt]
            if not eps:
                continue
            tracker = MetricsTracker(name=f"qt_{qt}")
            for e in eps:
                tracker.record(e)
            stats = tracker.compute_statistics()
            stats["query_type_name"] = QUERY_TYPE_NAMES[qt]
            result[qt] = stats
        return result

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "name": self.name,
            "stats": self.compute_statistics(),
            "per_query_type": {
                str(k): v for k, v in self.per_query_type_stats().items()
            },
            "learning_curve_reward": {
                "episodes": self.get_learning_curve("cumulative_reward")[0].tolist(),
                "values":   self.get_learning_curve("cumulative_reward")[1].tolist(),
            },
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Comparison table generator
# ---------------------------------------------------------------------------

def generate_comparison_table(
    trackers: Dict[str, MetricsTracker],
    last_n: int = 200,
) -> str:
    """
    Produce a formatted text table comparing multiple experiment runs.

    Parameters
    ----------
    trackers : dict mapping experiment_name → MetricsTracker
    last_n   : use only the last N episodes for statistics
    """
    metrics_to_show = [
        ("success_rate",   "Success Rate"),
        ("f1_mean",        "F1 Score"),
        ("recall_mean",    "Recall"),
        ("precision_mean", "Precision"),
        ("quality_mean",   "Synthesis Quality"),
        ("reward_mean",    "Avg Reward"),
        ("steps_mean",     "Avg Steps"),
        ("novelty_mean",   "Avg Novelty"),
    ]

    col_width = 18
    name_width = 22

    # Header
    header_names = list(trackers.keys())
    header = " " * name_width + "".join(f"{n:^{col_width}}" for n in header_names)
    sep = "-" * (name_width + col_width * len(header_names))

    rows = [header, sep]
    for metric_key, metric_label in metrics_to_show:
        row = f"{metric_label:<{name_width}}"
        for name, tracker in trackers.items():
            stats = tracker.compute_statistics(last_n=last_n)
            val = stats.get(metric_key, float("nan"))
            std_key = metric_key.replace("_mean", "_std")
            std = stats.get(std_key, 0.0)
            if "rate" in metric_key or "f1" in metric_key or "recall" in metric_key or "precision" in metric_key or "quality" in metric_key or "novelty" in metric_key:
                cell = f"{val:.3f}±{std:.3f}"
            else:
                cell = f"{val:.2f}±{std:.2f}"
            row += f"{cell:^{col_width}}"
        rows.append(row)

    return "\n".join(rows)
