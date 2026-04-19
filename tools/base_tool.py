"""
tools/base_tool.py — Abstract base for all research tools.

Every tool:
 1. Accepts a ToolInput (task + current context)
 2. Returns a ToolResult
 3. Reports its cost
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from environment.corpus import SimulatedPaper, ResearchTask


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ToolInput:
    """Unified input passed to every tool."""
    task: ResearchTask
    already_retrieved: List[SimulatedPaper] = field(default_factory=list)
    already_retrieved_ids: set = field(default_factory=set)
    budget_remaining: float = 1.0
    context: Dict = field(default_factory=dict)   # agent-specific extras


@dataclass
class ToolResult:
    """Unified output returned by every tool."""
    tool_name: str
    papers_found: List[SimulatedPaper]
    relevance_scores: List[float]
    metadata: Dict = field(default_factory=dict)
    cost: float = 0.0
    success: bool = True
    error_message: Optional[str] = None

    @property
    def num_new_papers(self) -> int:
        return len(self.papers_found)

    @property
    def avg_quality(self) -> float:
        if not self.papers_found:
            return 0.0
        return float(np.mean([p.quality for p in self.papers_found]))

    @property
    def avg_novelty(self) -> float:
        if not self.papers_found:
            return 0.0
        return float(np.mean([p.novelty for p in self.papers_found]))


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseTool(ABC):
    """Abstract research tool."""

    def __init__(self, name: str, cost: float) -> None:
        self.name = name
        self.cost = cost

    @abstractmethod
    def run(self, tool_input: ToolInput) -> ToolResult:
        """Execute the tool and return results."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, cost={self.cost})"
