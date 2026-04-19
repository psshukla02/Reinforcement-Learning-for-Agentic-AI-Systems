"""
rl/dqn.py — Double Deep Q-Network for tool selection.

Mathematical formulation
-------------------------
State space  S : 128-dim continuous vector encoding query context +
                 retrieved document statistics + tool history + budget.

Action space A : {0,…,6}  — one of 7 research tools.

Reward       R : shaped scalar ∈ [-1, 3] per tool invocation
                 (quality × relevance  +  novelty  +  coverage  −  cost  −  redundancy).

Q-function   : Q_θ(s,a) → scalar  (Bellman target with Double-DQN)

Double-DQN target
    y_t = r_t + γ · Q_{θ⁻}(s_{t+1}, argmax_a Q_θ(s_{t+1}, a))

Policy       : ε-greedy over Q_θ during training; greedy at evaluation.

Update rule  : θ ← θ − α · ∇_θ L(θ)
               L(θ) = E[(y_t − Q_θ(s_t, a_t))²]

References
----------
Mnih et al., "Human-level control through deep reinforcement learning", Nature 2015.
van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning", AAAI 2016.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import DQNConfig
from rl.replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Network architecture
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Multi-layer perceptron that approximates Q(s, a) for all actions
    simultaneously (i.e., output dim = num_actions).

    Architecture: FC(state_dim) → hidden_1 → LayerNorm → hidden_2 → Q(s,·)

    Layer normalisation stabilises training when state statistics shift as
    the agent improves.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list) -> None:
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, action_dim)
        return self.net(x)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Double-DQN agent with soft target-network updates.

    Usage
    -----
    1. Call select_action(state) at each step.
    2. Call store_transition(s, a, r, s', done) after each step.
    3. Call update() after each step (no-op until buffer is warm).
    4. Call decay_epsilon() once per episode.
    """

    def __init__(self, cfg: DQNConfig, device: str = "cpu", seed: int = 42) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Online and target networks
        self.q_net    = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_dims).to(self.device)
        self.target_net = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimiser = optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_capacity, seed=seed)

        self.epsilon = cfg.eps_start
        self._total_steps = 0
        self._update_count = 0

        # Tracking for diagnostics
        self.loss_history: list = []
        self.q_value_history: list = []

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        ε-greedy action selection.

        Parameters
        ----------
        state  : 1-D float32 array of shape (state_dim,)
        greedy : if True, always pick argmax Q (for evaluation)
        """
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.cfg.action_dim))

        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = self.q_net(s)
        return int(q_vals.argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Buffer management
    # ------------------------------------------------------------------

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.push(state, action, reward, next_state, done)
        self._total_steps += 1

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def update(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient step.

        Returns the scalar loss (float) or None if the buffer is not warm yet.

        Double-DQN target
        -----------------
        a* = argmax_a Q_θ(s', a)          (online net picks the action)
        y  = r + γ(1-d) · Q_{θ⁻}(s', a*) (target net evaluates it)
        """
        if not self.buffer.is_ready or len(self.buffer) < self.cfg.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.cfg.batch_size
        )

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # Current Q-values for chosen actions
        q_values = self.q_net(states_t)                         # (B, A)
        q_sa = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)  # (B,)

        with torch.no_grad():
            if self.cfg.use_double_dqn:
                # Double-DQN: online net selects action, target net evaluates
                next_actions = self.q_net(next_states_t).argmax(dim=1)  # (B,)
                next_q = self.target_net(next_states_t).gather(
                    1, next_actions.unsqueeze(1)
                ).squeeze(1)  # (B,)
            else:
                next_q = self.target_net(next_states_t).max(dim=1).values  # (B,)

            target_q = rewards_t + self.cfg.gamma * next_q * (1.0 - dones_t)

        loss = F.smooth_l1_loss(q_sa, target_q)  # Huber loss for stability

        self.optimiser.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimiser.step()

        # Soft target update: θ⁻ ← τ·θ + (1−τ)·θ⁻
        self._soft_update()

        loss_val = float(loss.item())
        self.loss_history.append(loss_val)
        self.q_value_history.append(float(q_sa.mean().item()))
        self._update_count += 1
        return loss_val

    def _soft_update(self) -> None:
        """Polyak averaging for target network."""
        tau = self.cfg.tau
        for param, target_param in zip(
            self.q_net.parameters(), self.target_net.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    # ------------------------------------------------------------------
    # Exploration schedule
    # ------------------------------------------------------------------

    def decay_epsilon(self) -> None:
        """Multiplicative ε decay — call once per episode."""
        self.epsilon = max(self.cfg.eps_end, self.epsilon * self.cfg.eps_decay)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q(s, ·) as a numpy array for analysis."""
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.q_net(s).squeeze(0).cpu().numpy()

    def get_policy_summary(self, states: np.ndarray) -> np.ndarray:
        """
        Returns a (N, action_dim) array of Q-values for a batch of states.
        Useful for visualising the learned policy.
        """
        s = torch.FloatTensor(states).to(self.device)
        with torch.no_grad():
            return self.q_net(s).cpu().numpy()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self._total_steps,
        }, path)
        logger.info("DQN checkpoint saved to %s", path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimiser.load_state_dict(ckpt["optimiser"])
        self.epsilon = ckpt["epsilon"]
        self._total_steps = ckpt["total_steps"]
        logger.info("DQN checkpoint loaded from %s", path)
