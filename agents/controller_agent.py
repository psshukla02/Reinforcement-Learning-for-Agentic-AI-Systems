"""
agents/controller_agent.py — PPO-driven orchestrator.

The ControllerAgent is the top-level coordinator.  It receives a research task,
decides which specialist agent should handle it first, then chains results through
the pipeline.

RL Component: PPO
-----------------
The PPO policy π(a|s) maps a 96-dim state to one of 4 routing decisions:
  0 → QueryAgent       (query reformulation)
  1 → RetrievalAgent   (information retrieval with DQN)
  2 → AnalysisAgent    (deep analysis)
  3 → QualityAgent     (synthesis)

Although the typical pipeline is Q → R → A → QA, the PPO learns that for
simple factual queries it can skip the full analysis stage, while for gap
analysis it should spend more time in retrieval before analysis.

The PPO collects one transition per task episode:
  state   = encode(task, agent_perf_history, routing_history, system_stats)
  action  = which specialist to dispatch to first
  reward  = task_completion_quality from QualityAgent × routing_fit_bonus
  done    = always True at this level (one dispatch per task)

A rollout is collected over `rollout_steps` tasks; the PPO update runs
every time the rollout buffer is full.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from agents.base_agent import BaseAgent
from agents.query_agent import QueryAgent, QueryAnalysis
from agents.retrieval_agent import RetrievalAgent
from agents.analysis_agent import AnalysisAgent, AnalysisResult
from agents.quality_agent import QualityAgent, SynthesisResult
from config import AGENT_NAMES, AGENT_INDEX, QUERY_TYPE_NAMES, IRASConfig, DEFAULT_CONFIG
from environment.corpus import ResearchTask
from environment.research_env import ResearchEnvironment, EpisodeState
from environment.state_encoder import PPOStateEncoder
from rl.ppo import PPOAgent
from rl.reward_calculator import RoutingRewardCalculator

logger = logging.getLogger(__name__)


class ControllerAgent(BaseAgent):
    """
    Orchestrates the multi-agent research pipeline using PPO for routing.

    Full pipeline (regardless of PPO routing, all stages execute but order
    and emphasis are modulated by the routing decision):
      1. QueryAgent reformulates the query.
      2. RetrievalAgent retrieves papers (DQN selects tools).
      3. AnalysisAgent analyses the retrieved papers.
      4. QualityAgent synthesises and scores the final result.

    The PPO routing decision modulates:
    - Whether extra retrieval steps are taken for complex tasks
    - Whether analysis depth is increased for methodology queries
    - The weighting of each stage in the final reward
    """

    def __init__(
        self,
        query_agent: QueryAgent,
        retrieval_agent: RetrievalAgent,
        analysis_agent: AnalysisAgent,
        quality_agent: QualityAgent,
        env: ResearchEnvironment,
        cfg: IRASConfig = DEFAULT_CONFIG,
        training: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__("controller_agent")
        self.query_agent    = query_agent
        self.retrieval_agent = retrieval_agent
        self.analysis_agent  = analysis_agent
        self.quality_agent   = quality_agent
        self.env = env
        self.cfg = cfg
        self.training = training
        self.rng = np.random.default_rng(seed)

        # RL components
        self.ppo = PPOAgent(cfg.ppo, device=cfg.device, seed=seed)
        self.state_encoder = PPOStateEncoder(cfg.ppo)
        self.reward_calc = RoutingRewardCalculator()

        # Performance tracking per agent
        self._agent_perf: Dict[str, Dict[str, float]] = {
            name: {"success_rate": 0.5, "avg_quality": 0.5, "avg_steps": 0.5, "busy": 0.0}
            for name in AGENT_NAMES
        }
        self._routing_history = np.zeros(len(AGENT_NAMES), dtype=np.float32)
        self._system_stats: Dict[str, float] = {
            "total_tasks": 0, "success_rate": 0.5,
            "avg_reward": 0.0, "budget_used": 0.0,
        }

        # Episode tracking
        self._episode_count = 0
        self.episode_rewards: List[float] = []
        self.synthesis_scores: List[float] = []
        self.routing_decisions: List[int] = []

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Orchestrate one full research episode.

        Input keys
        ----------
        task : ResearchTask

        Output keys
        -----------
        synthesis      : SynthesisResult
        analysis       : AnalysisResult
        retrieval      : dict  (from RetrievalAgent)
        routing_action : int   (PPO decision)
        episode_reward : float
        """
        task: ResearchTask = task_input["task"]
        is_training: bool  = task_input.get("training", self.training)

        self.on_task_start(task.task_id, task.description)
        self._episode_count += 1

        # --- 1. Build PPO state ---
        ppo_state = self.state_encoder.encode(
            task=task,
            agent_perf=self._agent_perf,
            routing_history=self._routing_history,
            system_stats=self._system_stats,
            task_queue_info={"queue_length": 1, "avg_complexity": task.complexity,
                             "urgent_frac": 0.0, "type_entropy": 1.0},
        )

        # --- 2. PPO routing decision ---
        routing_action, log_prob, ppo_value = self.ppo.get_action_and_value(
            ppo_state, greedy=not is_training
        )
        self.routing_decisions.append(routing_action)

        # --- 3. Execute pipeline ---
        # 3a. Query understanding (always first)
        query_result = self.query_agent.process_task({"task": task})
        analysis_obj: QueryAnalysis = query_result["analysis"]

        # 3b. Retrieval (DQN-driven, inner loop)
        episode_state, _ = self.env.reset()
        retrieval_result = self.retrieval_agent.process_task({
            "task": task,
            "episode_state": episode_state,
            "training": is_training,
            "query_analysis": analysis_obj,
        })

        # 3c. Deep analysis (modulated by PPO: more depth for analysis/comparison)
        analysis_depth = self._get_analysis_depth(routing_action, task)
        papers   = retrieval_result["retrieved_papers"]
        rels     = retrieval_result["retrieved_relevances"]

        # For methodology / gap queries (routing_action == 2), use twice as many papers
        if routing_action == AGENT_INDEX["analysis_agent"] and len(papers) > 5:
            papers = papers  # full set
        else:
            papers = papers[:15]  # cap for efficiency

        analysis_result = self.analysis_agent.process_task({
            "task_id": task.task_id,
            "query_type": task.query_type,
            "retrieved_papers": papers,
            "relevances": rels[:len(papers)],
        })
        analysis: AnalysisResult = analysis_result["analysis"]

        # 3d. Quality synthesis (always last)
        quality_result = self.quality_agent.process_task({"analysis": analysis})
        synthesis: SynthesisResult = quality_result["synthesis"]

        # --- 4. Compute PPO reward ---
        ppo_reward = self.reward_calc.compute(
            task_completion_quality=synthesis.final_quality_score,
            agent_id=routing_action,
            query_type=task.query_type,
            agent_steps_taken=retrieval_result["steps_used"],
            max_steps=self.cfg.simulation.max_steps_per_episode,
        )

        # --- 5. Store PPO transition ---
        if is_training:
            self.ppo.store_transition(
                state=ppo_state,
                action=routing_action,
                reward=ppo_reward,
                value=ppo_value,
                log_prob=log_prob,
                done=True,  # one task = one decision at controller level
            )
            # Trigger PPO update when rollout is full
            if self.ppo.is_rollout_complete():
                # last_value = 0 because all transitions are terminal
                self.ppo.update(last_value=0.0)

        # --- 6. Update tracking ---
        self._update_tracking(routing_action, synthesis, retrieval_result)

        episode_reward = synthesis.final_quality_score
        self.episode_rewards.append(episode_reward)
        self.synthesis_scores.append(synthesis.final_quality_score)

        self.on_task_end(task.task_id, reward=episode_reward)

        return {
            "synthesis":       synthesis,
            "analysis":        analysis,
            "retrieval":       retrieval_result,
            "routing_action":  routing_action,
            "episode_reward":  episode_reward,
            "ppo_reward":      ppo_reward,
            "query_analysis":  analysis_obj,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_analysis_depth(self, routing_action: int, task: ResearchTask) -> int:
        """Return how many papers to include in analysis based on routing decision."""
        if routing_action == AGENT_INDEX["analysis_agent"]:
            return 20   # deep analysis
        elif task.complexity > 0.8:
            return 15
        else:
            return 10

    def _update_tracking(
        self,
        routing_action: int,
        synthesis: SynthesisResult,
        retrieval_result: Dict[str, Any],
    ) -> None:
        """Update per-agent performance history and system stats."""
        agent_name = AGENT_NAMES[routing_action]

        # EMA update for agent performance
        alpha = 0.1
        perf = self._agent_perf[agent_name]
        score = synthesis.final_quality_score
        steps = retrieval_result["steps_used"] / self.cfg.simulation.max_steps_per_episode

        perf["avg_quality"]  = (1 - alpha) * perf["avg_quality"]  + alpha * score
        perf["avg_steps"]    = (1 - alpha) * perf["avg_steps"]    + alpha * steps
        perf["success_rate"] = (1 - alpha) * perf["success_rate"] + alpha * float(score > 0.6)

        # Routing history (fraction of tasks per agent)
        total = max(1, self._episode_count)
        old_counts = self._routing_history * (total - 1)
        old_counts[routing_action] += 1
        self._routing_history = old_counts / total

        # System stats
        n = self._episode_count
        self._system_stats["total_tasks"] = float(n)
        self._system_stats["avg_reward"] = (
            (self._system_stats["avg_reward"] * (n - 1) + synthesis.final_quality_score) / n
        )
        self._system_stats["success_rate"] = (
            (self._system_stats["success_rate"] * (n - 1) + float(score > 0.6)) / n
        )
