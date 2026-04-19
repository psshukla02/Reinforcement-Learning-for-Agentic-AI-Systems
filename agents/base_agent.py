"""
agents/base_agent.py — Abstract base for all IRAS agents.

Provides:
  - Short-term memory  (deque of recent messages/observations)
  - Long-term memory   (dict keyed by topic / task-id)
  - Asynchronous-style message passing (via in-process message queue)
  - Lifecycle hooks: on_task_start / on_task_end
  - Logging integration
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Message protocol
# ---------------------------------------------------------------------------

@dataclass
class AgentMessage:
    """Typed message passed between agents."""
    sender: str
    receiver: str
    message_type: str               # e.g. "task_request", "task_result", "status"
    content: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    message_id: int = 0


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class AgentMemory:
    """
    Two-tier memory:
      short_term — recent observations (bounded deque, fast lookup)
      long_term  — accumulated knowledge indexed by key (unbounded dict)
    """

    def __init__(self, short_term_capacity: int = 200) -> None:
        self.short_term: Deque[Dict] = deque(maxlen=short_term_capacity)
        self.long_term: Dict[str, Any] = {}

    def remember(self, key: str, value: Any, persist: bool = False) -> None:
        """Store an observation.  persist=True also writes to long-term memory."""
        entry = {"key": key, "value": value, "ts": time.time()}
        self.short_term.append(entry)
        if persist:
            self.long_term[key] = value

    def recall_short(self, key: str) -> Optional[Any]:
        """Retrieve most recent short-term entry matching key."""
        for entry in reversed(self.short_term):
            if entry["key"] == key:
                return entry["value"]
        return None

    def recall_long(self, key: str) -> Optional[Any]:
        return self.long_term.get(key)

    def update_long(self, key: str, value: Any) -> None:
        self.long_term[key] = value

    def get_recent(self, n: int = 10) -> List[Dict]:
        items = list(self.short_term)
        return items[-n:]


# ---------------------------------------------------------------------------
# Abstract agent
# ---------------------------------------------------------------------------

class BaseAgent(ABC):
    """
    All IRAS agents inherit from this class.

    Subclasses implement:
      process_task(task, context) → result dict
    """

    def __init__(self, name: str, short_term_capacity: int = 200) -> None:
        self.name = name
        self.memory = AgentMemory(short_term_capacity)
        self._inbox: Deque[AgentMessage] = deque()
        self._message_counter: int = 0
        self._tasks_processed: int = 0
        self._total_reward: float = 0.0

        self.logger = logging.getLogger(f"iras.agent.{name}")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_task_start(self, task_id: int, description: str) -> None:
        self.memory.remember("current_task_id", task_id)
        self.logger.debug("Starting task %d: %s", task_id, description)

    def on_task_end(self, task_id: int, reward: float) -> None:
        self._tasks_processed += 1
        self._total_reward += reward
        self.memory.remember(f"task_{task_id}_reward", reward, persist=True)
        self.logger.debug("Task %d done.  reward=%.3f", task_id, reward)

    # ------------------------------------------------------------------
    # Message passing
    # ------------------------------------------------------------------

    def send_message(
        self,
        receiver: str,
        message_type: str,
        content: Dict[str, Any],
    ) -> AgentMessage:
        self._message_counter += 1
        msg = AgentMessage(
            sender=self.name,
            receiver=receiver,
            message_type=message_type,
            content=content,
            message_id=self._message_counter,
        )
        self.logger.debug("→ %s [%s]", receiver, message_type)
        return msg

    def receive_message(self, msg: AgentMessage) -> None:
        self._inbox.append(msg)
        self.logger.debug("← %s [%s]", msg.sender, msg.message_type)

    def drain_inbox(self) -> List[AgentMessage]:
        msgs = list(self._inbox)
        self._inbox.clear()
        return msgs

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def process_task(self, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a task and return a result dictionary.
        Must be implemented by all subclasses.
        """

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def avg_reward(self) -> float:
        if self._tasks_processed == 0:
            return 0.0
        return self._total_reward / self._tasks_processed

    def get_performance_stats(self) -> Dict[str, float]:
        return {
            "tasks_processed": float(self._tasks_processed),
            "total_reward": self._total_reward,
            "avg_reward": self.avg_reward,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
