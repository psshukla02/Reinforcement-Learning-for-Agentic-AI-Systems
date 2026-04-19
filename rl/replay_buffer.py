"""
rl/replay_buffer.py — Experience replay buffer for the DQN agent.

Implements both a standard uniform replay buffer and a prioritised variant
(PER) with proportional priorities.  The DQN agent uses uniform replay by
default; PER can be enabled via config.
"""

from __future__ import annotations

import random
from collections import deque, namedtuple
from typing import List, Optional, Tuple

import numpy as np

# Transition tuple stored in the buffer
Transition = namedtuple(
    "Transition",
    ["state", "action", "reward", "next_state", "done"],
)


# ---------------------------------------------------------------------------
# Uniform Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Fixed-capacity circular buffer supporting uniform random sampling.

    Parameters
    ----------
    capacity : int   Maximum number of transitions to store.
    seed     : int   Random seed for reproducible sampling.
    """

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition."""
        self.buffer.append(
            Transition(
                state=state.astype(np.float32),
                action=int(action),
                reward=float(reward),
                next_state=next_state.astype(np.float32),
                done=bool(done),
            )
        )

    def sample(self, batch_size: int) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """
        Sample a mini-batch uniformly at random.

        Returns
        -------
        states      : (B, state_dim)
        actions     : (B,)
        rewards     : (B,)
        next_states : (B, state_dim)
        dones       : (B,)
        """
        assert len(self) >= batch_size, "Not enough transitions to sample"
        batch = self._rng.sample(self.buffer, batch_size)
        states      = np.stack([t.state      for t in batch])
        actions     = np.array([t.action     for t in batch], dtype=np.int64)
        rewards     = np.array([t.reward     for t in batch], dtype=np.float32)
        next_states = np.stack([t.next_state for t in batch])
        dones       = np.array([t.done       for t in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)

    @property
    def is_ready(self) -> bool:
        """True once the buffer holds enough samples to start training."""
        return len(self) >= self.capacity // 10


# ---------------------------------------------------------------------------
# Prioritised Experience Replay (PER)
# ---------------------------------------------------------------------------

class PrioritisedReplayBuffer:
    """
    Proportional prioritised replay (Schaul et al., 2015).

    Priority of transition i is  p_i = |δ_i| + ε,
    sampling probability P(i) = p_i^α / Σ p_j^α,
    importance-sampling weight w_i = (N · P(i))^{-β} / max_j w_j.

    Parameters
    ----------
    capacity  : int   Buffer size.
    alpha     : float Priority exponent (0 = uniform, 1 = full priority).
    beta_start: float IS-weight exponent start (annealed toward 1).
    beta_end  : float IS-weight exponent end.
    eps       : float Small constant added to priorities.
    seed      : int
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        eps: float = 1e-5,
        seed: int = 0,
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.eps = eps
        self._rng = np.random.default_rng(seed)

        self._buffer: List[Optional[Transition]] = [None] * capacity
        self._priorities = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0
        self._step = 0            # for beta annealing

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        max_priority = float(self._priorities[:self._size].max()) if self._size > 0 else 1.0
        self._buffer[self._pos] = Transition(
            state=state.astype(np.float32),
            action=int(action),
            reward=float(reward),
            next_state=next_state.astype(np.float32),
            done=bool(done),
        )
        self._priorities[self._pos] = max_priority
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, List[int]
    ]:
        """
        Returns states, actions, rewards, next_states, dones,
        importance_weights, sampled_indices.
        """
        self._step += 1
        beta = min(
            self.beta_end,
            self.beta_start + self._step * (self.beta_end - self.beta_start) / 100_000,
        )

        probs = self._priorities[:self._size] ** self.alpha
        probs /= probs.sum()

        indices = self._rng.choice(self._size, size=batch_size, replace=False, p=probs)

        batch = [self._buffer[i] for i in indices]
        weights = (self._size * probs[indices]) ** (-beta)
        weights /= weights.max()

        states      = np.stack([t.state      for t in batch])
        actions     = np.array([t.action     for t in batch], dtype=np.int64)
        rewards     = np.array([t.reward     for t in batch], dtype=np.float32)
        next_states = np.stack([t.next_state for t in batch])
        dones       = np.array([t.done       for t in batch], dtype=np.float32)
        is_weights  = weights.astype(np.float32)

        return states, actions, rewards, next_states, dones, is_weights, list(indices)

    def update_priorities(self, indices: List[int], td_errors: np.ndarray) -> None:
        """Update priorities after a training step."""
        for idx, err in zip(indices, td_errors):
            self._priorities[idx] = abs(float(err)) + self.eps

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        return self._size >= self.capacity // 10
