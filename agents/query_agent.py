"""
agents/query_agent.py — Query understanding and reformulation agent.

Responsibilities
----------------
1. Classify the raw query into one of 5 query types.
2. Estimate task complexity.
3. Decompose multi-part queries into sub-queries.
4. Generate an enriched query context passed to downstream agents.

No RL is used here (query understanding is deterministic given task features).
The QueryAgent acts as a stateless preprocessor that improves signal quality
for the downstream DQN (RetrievalAgent) and PPO (ControllerAgent).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from agents.base_agent import BaseAgent
from config import QUERY_TYPE_NAMES, QUERY_TYPE_INDEX
from environment.corpus import ResearchTask

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Query analysis result
# ---------------------------------------------------------------------------

class QueryAnalysis:
    """Structured output of the QueryAgent."""

    def __init__(
        self,
        task: ResearchTask,
        inferred_type: int,
        confidence: float,
        complexity_estimate: float,
        sub_queries: List[str],
        search_hints: Dict[str, float],
    ) -> None:
        self.task = task
        self.inferred_type = inferred_type
        self.confidence = confidence
        self.complexity_estimate = complexity_estimate
        self.sub_queries = sub_queries
        self.search_hints = search_hints  # tool_name → priority weight

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "query_type": self.inferred_type,
            "query_type_name": QUERY_TYPE_NAMES[self.inferred_type],
            "confidence": self.confidence,
            "complexity": self.complexity_estimate,
            "sub_queries": self.sub_queries,
            "search_hints": self.search_hints,
            "description": self.task.description,
        }


# ---------------------------------------------------------------------------
# Query Agent
# ---------------------------------------------------------------------------

class QueryAgent(BaseAgent):
    """
    Classifies, expands, and contextualises research queries.

    Since query types are given by the simulation, this agent performs
    a soft re-estimation with simulated uncertainty (modelling the fact
    that real query intent is ambiguous).
    """

    # Search tool priorities per query type (used as hints for RetrievalAgent)
    SEARCH_HINTS: Dict[int, Dict[str, float]] = {
        0: {"broad_search": 1.0, "citation_analysis": 0.8, "cross_reference": 0.6},   # broad_survey
        1: {"targeted_search": 1.0, "fact_verification": 0.9, "novelty_assessment": 0.4},  # specific_fact
        2: {"targeted_search": 1.0, "methodology_extraction": 0.9, "cross_reference": 0.5},  # methodology
        3: {"broad_search": 0.8, "cross_reference": 1.0, "novelty_assessment": 0.7},   # comparison
        4: {"broad_search": 0.8, "novelty_assessment": 1.0, "citation_analysis": 0.8},  # gap_analysis
    }

    def __init__(self, rng: np.random.Generator = None) -> None:
        super().__init__("query_agent")
        self.rng = rng or np.random.default_rng(0)

    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Input : {"task": ResearchTask}
        Output: {"analysis": QueryAnalysis}
        """
        task: ResearchTask = task_input["task"]
        self.on_task_start(task.task_id, task.description)

        analysis = self._analyse(task)

        self.memory.remember("last_analysis", analysis.to_dict(), persist=True)
        self.on_task_end(task.task_id, reward=analysis.confidence)

        return {"analysis": analysis}

    def _analyse(self, task: ResearchTask) -> QueryAnalysis:
        """
        Produce a QueryAnalysis from a ResearchTask.

        Uncertainty injection: with prob = 0.15 × (1 − task.complexity),
        the agent misclassifies the query type (simulating real ambiguity).
        """
        # Soft query-type classification with simulated uncertainty
        true_type = task.query_type
        noise_prob = 0.15 * (1.0 - task.complexity)
        if self.rng.random() < noise_prob:
            # Misclassification: pick a random different type
            candidates = [i for i in range(len(QUERY_TYPE_NAMES)) if i != true_type]
            inferred_type = int(self.rng.choice(candidates))
            confidence = 0.5 + 0.1 * task.complexity
        else:
            inferred_type = true_type
            confidence = 0.8 + 0.2 * (1.0 - noise_prob)

        # Complexity re-estimation (add small noise around true value)
        complexity_est = float(
            np.clip(task.complexity + self.rng.normal(0, 0.05), 0.0, 1.0)
        )

        # Sub-queries for complex tasks
        sub_queries = self._decompose(task, complexity_est)

        # Search hints
        hints = self.SEARCH_HINTS.get(inferred_type, {})

        return QueryAnalysis(
            task=task,
            inferred_type=inferred_type,
            confidence=confidence,
            complexity_estimate=complexity_est,
            sub_queries=sub_queries,
            search_hints=hints,
        )

    def _decompose(self, task: ResearchTask, complexity: float) -> List[str]:
        """
        For high-complexity queries, generate sub-query descriptions.
        In a real system these would be separate queries sent to downstream agents.
        """
        type_name = QUERY_TYPE_NAMES[task.query_type]
        base = [f"Primary: {task.description}"]
        if complexity > 0.7:
            base.append(f"Subtask: retrieve foundational papers on topic {task.topic_id}")
            base.append(f"Subtask: identify recent advances ({type_name})")
        if complexity > 0.9:
            base.append("Subtask: assess contradictory findings")
        return base
