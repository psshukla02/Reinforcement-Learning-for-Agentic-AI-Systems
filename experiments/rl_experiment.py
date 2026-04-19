"""
experiments/rl_experiment.py — Full RL training experiment.

Runs the complete IRAS system (DQN + PPO) for n_episodes, records metrics,
saves checkpoints, and returns the trained tracker for comparison.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np

from agents.analysis_agent import AnalysisAgent
from agents.controller_agent import ControllerAgent
from agents.quality_agent import QualityAgent
from agents.query_agent import QueryAgent
from agents.retrieval_agent import RetrievalAgent
from config import IRASConfig, DEFAULT_CONFIG
from environment.corpus import CorpusGenerator
from environment.research_env import ResearchEnvironment
from experiments.metrics import EpisodeMetrics, MetricsTracker

logger = logging.getLogger(__name__)


def build_system(
    cfg: IRASConfig = DEFAULT_CONFIG,
    seed: int = 42,
    training: bool = True,
) -> Tuple[ControllerAgent, CorpusGenerator, ResearchEnvironment]:
    """Construct the full agent system from scratch."""
    rng = np.random.default_rng(seed)

    corpus = CorpusGenerator(
        corpus_size=cfg.simulation.corpus_size,
        embedding_dim=cfg.simulation.embedding_dim,
        num_topics=cfg.simulation.num_topics,
        num_subtopics=cfg.simulation.num_subtopics,
        seed=seed,
    )
    env = ResearchEnvironment(corpus, cfg.simulation, seed=seed)

    query_agent    = QueryAgent(rng=np.random.default_rng(seed))
    retrieval_agent = RetrievalAgent(corpus=corpus, env=env, cfg=cfg, training=training, seed=seed)
    analysis_agent  = AnalysisAgent(rng=np.random.default_rng(seed))
    quality_agent   = QualityAgent()

    controller = ControllerAgent(
        query_agent=query_agent,
        retrieval_agent=retrieval_agent,
        analysis_agent=analysis_agent,
        quality_agent=quality_agent,
        env=env,
        cfg=cfg,
        training=training,
        seed=seed,
    )
    return controller, corpus, env


def run_rl_experiment(
    cfg: IRASConfig = DEFAULT_CONFIG,
    n_train_episodes: int = 2000,
    n_eval_episodes: int = 100,
    eval_freq: int = 100,
    seed: int = 42,
    verbose: bool = True,
    checkpoint_dir: str = "checkpoints",
) -> Tuple[MetricsTracker, MetricsTracker, ControllerAgent]:
    """
    Train the full RL system and evaluate periodically.

    Returns
    -------
    train_tracker : MetricsTracker  (all training episodes)
    eval_tracker  : MetricsTracker  (evaluation episodes at eval_freq intervals)
    controller    : trained ControllerAgent
    """
    logger.info("=== RL EXPERIMENT  (train=%d  eval_freq=%d) ===", n_train_episodes, eval_freq)

    controller, corpus, env = build_system(cfg=cfg, seed=seed, training=True)
    train_tracker = MetricsTracker(name="rl_train")
    eval_tracker  = MetricsTracker(name="rl_eval")
    rng = np.random.default_rng(seed)

    for ep in range(n_train_episodes):
        query_type = int(rng.integers(0, 5))
        result = controller.process_task({
            "task": corpus.generate_task(task_id=ep, query_type=query_type),
            "training": True,
        })

        synthesis  = result["synthesis"]
        retrieval  = result["retrieval"]
        final_score = retrieval["final_score"]

        metrics = EpisodeMetrics(
            episode_id=ep,
            query_type=result["query_analysis"].task.query_type,
            task_complexity=result["query_analysis"].task.complexity,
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
            ppo_reward=result["ppo_reward"],
        )
        train_tracker.record(metrics)

        # Periodic evaluation
        if (ep + 1) % eval_freq == 0:
            eval_metrics = _evaluate(controller, corpus, cfg, n_eval_episodes, seed, ep)
            for em in eval_metrics:
                eval_tracker.record(em)

            if verbose:
                stats = eval_tracker.compute_statistics(last_n=n_eval_episodes)
                logger.info(
                    "Train ep %4d | ε=%.3f  F1=%.3f  reward=%.3f  quality=%.3f  success=%.1f%%",
                    ep + 1,
                    controller.retrieval_agent.dqn.epsilon,
                    stats["f1_mean"],
                    stats["reward_mean"],
                    stats["quality_mean"],
                    stats["success_rate"] * 100,
                )

            # Save checkpoint
            ckpt_path = os.path.join(checkpoint_dir, f"ep_{ep+1}")
            os.makedirs(ckpt_path, exist_ok=True)
            controller.retrieval_agent.dqn.save(os.path.join(ckpt_path, "dqn.pt"))
            controller.ppo.save(os.path.join(ckpt_path, "ppo.pt"))

    final_stats = eval_tracker.compute_statistics()
    logger.info(
        "RL FINAL  F1=%.3f±%.3f  reward=%.3f±%.3f  success=%.1f%%",
        final_stats.get("f1_mean", 0), final_stats.get("f1_std", 0),
        final_stats.get("reward_mean", 0), final_stats.get("reward_std", 0),
        final_stats.get("success_rate", 0) * 100,
    )
    return train_tracker, eval_tracker, controller


def _evaluate(
    controller: ControllerAgent,
    corpus: CorpusGenerator,
    cfg: IRASConfig,
    n_episodes: int,
    base_seed: int,
    episode_offset: int,
) -> list:
    """Run n_episodes in greedy (eval) mode and return list of EpisodeMetrics."""
    rng = np.random.default_rng(base_seed + episode_offset + 10_000)
    metrics_list = []
    for i in range(n_episodes):
        query_type = int(rng.integers(0, 5))
        task = corpus.generate_task(task_id=episode_offset * 10000 + i, query_type=query_type)
        result = controller.process_task({"task": task, "training": False})

        synthesis = result["synthesis"]
        retrieval  = result["retrieval"]
        final_score = retrieval["final_score"]

        m = EpisodeMetrics(
            episode_id=episode_offset * 10000 + i,
            query_type=result["query_analysis"].task.query_type,
            task_complexity=result["query_analysis"].task.complexity,
            precision=final_score["precision"],
            recall=final_score["recall"],
            f1=final_score["f1"],
            num_retrieved=final_score["total_retrieved"],
            cumulative_reward=final_score["cumulative_reward"],
            dqn_epsilon=controller.retrieval_agent.dqn.epsilon,
            steps_used=final_score["steps_used"],
            budget_used=final_score["budget_used"],
            avg_quality=final_score["avg_quality"],
            avg_novelty=final_score["avg_novelty"],
            final_synthesis_score=synthesis.final_quality_score,
            routing_action=result["routing_action"],
            ppo_reward=result["ppo_reward"],
        )
        metrics_list.append(m)
    return metrics_list
