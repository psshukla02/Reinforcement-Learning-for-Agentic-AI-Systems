"""
agents/retrieval_agent.py — RL-powered retrieval agent.

This agent is the primary site of DQN learning.  It:
  1. Receives a research task (with query analysis context).
  2. Iteratively selects tools using the DQN policy (or epsilon-greedy during training).
  3. Executes tools, collects ToolResults, stores DQN transitions.
  4. Returns the accumulated retrieved papers + quality metrics.

The DQN learns which tool to use at each step based on:
  - The query type and complexity
  - What has already been retrieved (quality, novelty, coverage)
  - Remaining budget
  - Which tools have been used
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agents.base_agent import BaseAgent
from config import (
    TOOL_NAMES, TOOL_INDEX, IRASConfig, DEFAULT_CONFIG,
)
from environment.corpus import CorpusGenerator, ResearchTask, SimulatedPaper
from environment.research_env import ResearchEnvironment, EpisodeState
from environment.state_encoder import DQNStateEncoder
from rl.dqn import DQNAgent
from rl.reward_calculator import ToolRewardCalculator
from tools.base_tool import ToolInput, ToolResult
from tools.search_tool import BroadSemanticSearch, TargetedSearch, CrossReferenceSearch
from tools.citation_tool import CitationAnalysisTool
from tools.analysis_tools import MethodologyExtractionTool, FactVerificationTool
from tools.novelty_detector import NoveltyDetectorTool

logger = logging.getLogger(__name__)


class RetrievalAgent(BaseAgent):
    """
    Uses a Double-DQN to learn which research tool to invoke at each step.

    The agent runs its own inner episode loop: it repeatedly selects and
    executes tools until the episode terminates (budget or step limit),
    then returns all retrieved papers to the ControllerAgent.

    Training is online: each tool invocation generates one DQN transition.
    """

    def __init__(
        self,
        corpus: CorpusGenerator,
        env: ResearchEnvironment,
        cfg: IRASConfig = DEFAULT_CONFIG,
        training: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__("retrieval_agent")
        self.corpus = corpus
        self.env = env
        self.cfg = cfg
        self.training = training
        self.rng = np.random.default_rng(seed)

        # RL components
        self.dqn = DQNAgent(cfg.dqn, device=cfg.device, seed=seed)
        self.state_encoder = DQNStateEncoder(cfg.dqn, max_steps=cfg.simulation.max_steps_per_episode)
        self.reward_calc = ToolRewardCalculator()

        # Tool registry — maps tool_id (int) to tool instance
        self.tools = self._build_tool_registry()

        # Statistics
        self._episode_count = 0
        self._step_count = 0
        self.dqn_loss_history: List[float] = []
        self.episode_reward_history: List[float] = []

    # ------------------------------------------------------------------
    # Tool registry
    # ------------------------------------------------------------------

    def _build_tool_registry(self) -> Dict[int, Any]:
        sim_cfg = self.cfg.simulation
        return {
            TOOL_INDEX["broad_search"]:           BroadSemanticSearch(self.corpus, sim_cfg),
            TOOL_INDEX["targeted_search"]:         TargetedSearch(self.corpus, sim_cfg),
            TOOL_INDEX["citation_analysis"]:       CitationAnalysisTool(self.corpus, sim_cfg),
            TOOL_INDEX["methodology_extraction"]:  MethodologyExtractionTool(sim_cfg),
            TOOL_INDEX["fact_verification"]:       FactVerificationTool(sim_cfg),
            TOOL_INDEX["cross_reference"]:         CrossReferenceSearch(self.corpus, sim_cfg),
            TOOL_INDEX["novelty_assessment"]:      NoveltyDetectorTool(self.corpus, sim_cfg),
        }

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run a full retrieval episode for the given task.

        Input keys
        ----------
        task      : ResearchTask
        episode_state : EpisodeState  (from env.reset())
        training  : bool  (override instance-level flag)

        Output keys
        -----------
        retrieved_papers     : List[SimulatedPaper]
        retrieved_relevances : List[float]
        final_score          : Dict[str, float]
        episode_reward       : float
        steps_used           : int
        dqn_loss             : Optional[float]
        """
        task: ResearchTask = task_input["task"]
        episode_state: EpisodeState = task_input["episode_state"]
        is_training: bool = task_input.get("training", self.training)

        self.on_task_start(task.task_id, task.description)
        self._episode_count += 1

        episode_reward = 0.0
        last_loss: Optional[float] = None

        while not episode_state.done:
            # Build state vector
            state = self.state_encoder.encode(
                task=task,
                retrieved_papers=episode_state.retrieved_papers,
                retrieved_relevances=episode_state.retrieved_relevances,
                tool_history_mask=episode_state.tool_history_mask,
                tool_outcome_history=episode_state.tool_outcome_history,
                current_step=episode_state.step,
                budget_remaining=episode_state.budget,
            )

            # Select action
            tool_id = self.dqn.select_action(state, greedy=not is_training)

            # Execute tool via environment
            next_episode_state, base_reward, done, info = self.env.step(tool_id)

            # Build next state
            next_state = self.state_encoder.encode(
                task=task,
                retrieved_papers=next_episode_state.retrieved_papers,
                retrieved_relevances=next_episode_state.retrieved_relevances,
                tool_history_mask=next_episode_state.tool_history_mask,
                tool_outcome_history=next_episode_state.tool_outcome_history,
                current_step=next_episode_state.step,
                budget_remaining=next_episode_state.budget,
            )

            # Shaped reward (adds sequence bonus on top of environment reward)
            shaped_reward = self.reward_calc.compute(
                base_reward=base_reward,
                tool_id=tool_id,
                query_type=task.query_type,
                step_index=episode_state.step,
                tool_history_mask=episode_state.tool_history_mask,
                budget_remaining=episode_state.budget,
            )

            # Store DQN transition
            if is_training:
                self.dqn.store_transition(state, tool_id, shaped_reward, next_state, done)
                loss = self.dqn.update()
                if loss is not None:
                    last_loss = loss
                    self.dqn_loss_history.append(loss)

            episode_state = next_episode_state
            episode_reward += base_reward
            self._step_count += 1

            logger.debug(
                "Step %d  tool=%s  reward=%.3f  papers=%d  budget=%.2f",
                episode_state.step,
                TOOL_NAMES[tool_id],
                base_reward,
                len(episode_state.retrieved_papers),
                episode_state.budget,
            )

        if is_training:
            self.dqn.decay_epsilon()

        final_score = self.env.compute_final_score()
        episode_reward = final_score["cumulative_reward"]
        self.episode_reward_history.append(episode_reward)

        self.on_task_end(task.task_id, reward=episode_reward)
        self.memory.remember("last_final_score", final_score, persist=True)

        return {
            "retrieved_papers":     episode_state.retrieved_papers,
            "retrieved_relevances": episode_state.retrieved_relevances,
            "final_score":          final_score,
            "episode_reward":       episode_reward,
            "steps_used":           episode_state.step,
            "dqn_loss":             last_loss,
        }

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_policy_for_query_types(
        self, state_encoder: DQNStateEncoder
    ) -> Dict[str, str]:
        """
        Returns the greedy action for a representative state of each query type.
        Useful for visualising what the DQN has learned.
        """
        from environment.corpus import ResearchTask
        results = {}
        for qt in range(5):
            dummy_task = ResearchTask(
                task_id=-1, query_type=qt, topic_id=0, complexity=0.5,
                ground_truth_paper_ids=[],
                query_embedding=np.zeros(self.cfg.simulation.embedding_dim, dtype=np.float32),
                description=f"dummy_{qt}",
            )
            state = state_encoder.encode(
                task=dummy_task,
                retrieved_papers=[],
                retrieved_relevances=[],
                tool_history_mask=np.zeros(len(TOOL_NAMES)),
                tool_outcome_history=np.zeros(len(TOOL_NAMES)),
                current_step=0,
                budget_remaining=1.0,
            )
            action = self.dqn.select_action(state, greedy=True)
            from config import QUERY_TYPE_NAMES
            results[QUERY_TYPE_NAMES[qt]] = TOOL_NAMES[action]
        return results
