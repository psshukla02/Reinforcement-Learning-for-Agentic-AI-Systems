"""
rl/ppo.py — Proximal Policy Optimisation for task routing.

Mathematical formulation
-------------------------
State space  S : 96-dim vector encoding task features, agent performance
                 history, routing history, and system load.

Action space A : {0,1,2,3}  — route task to one of 4 specialist agents.

Reward       R : task_completion_quality × agent_fit − routing_error_penalty.

Policy       π_θ(a|s) : categorical distribution over 4 agents.

Value        V_φ(s)   : scalar state value estimate.

Advantage    A^GAE_t = Σ_{l≥0} (γλ)^l δ_{t+l}
             δ_t = r_t + γV_φ(s_{t+1}) − V_φ(s_t)

PPO objective (clipped surrogate)
    L^CLIP(θ) = E_t[ min( r_t(θ) Â_t ,  clip(r_t(θ), 1−ε, 1+ε) Â_t ) ]

    r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)

Total loss
    L(θ,φ) = −L^CLIP + c₁·L^VF − c₂·H[π_θ]

    L^VF = E_t[(V_φ(s_t) − V_t^targ)²]
    H[π_θ] = −Σ_a π_θ(a|s) log π_θ(a|s)

References
----------
Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
Schulman et al., "High-Dimensional Continuous Control Using GAE", ICLR 2016.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from config import PPOConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Actor-Critic network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Shared feature extractor with separate actor (policy) and critic (value) heads.

    Shared trunk stabilises training by ensuring both heads learn from the same
    representation; orthogonal initialisation speeds early learning.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list) -> None:
        super().__init__()

        # Shared backbone
        backbone_layers = []
        in_dim = state_dim
        for h in hidden_dims:
            backbone_layers.extend([
                nn.Linear(in_dim, h),
                nn.Tanh(),         # Tanh works well in PPO (bounded activations)
            ])
            in_dim = h
        self.backbone = nn.Sequential(*backbone_layers)

        # Actor head: outputs logits over actions
        self.actor_head = nn.Linear(in_dim, action_dim)

        # Critic head: outputs scalar value estimate
        self.critic_head = nn.Linear(in_dim, 1)

        # Orthogonal init with appropriate scales
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller scale for output layers
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        features = self.backbone(x)
        return self.actor_head(features), self.critic_head(features).squeeze(-1)

    def get_action(
        self, x: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action and return (action, log_prob, entropy).
        Used during rollout collection.
        """
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy

    def evaluate_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions taken under old policy.  Used during the PPO update.
        Returns (log_prob_new, entropy, value).
        """
        logits, value = self.forward(states)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class PPORolloutBuffer:
    """
    Stores transitions collected during one rollout.

    After collect() is complete, call compute_gae() to compute advantage
    estimates and returns, then iterate over mini-batches for the PPO update.
    """

    def __init__(self, rollout_steps: int, state_dim: int) -> None:
        self.rollout_steps = rollout_steps
        self.state_dim = state_dim
        self.reset()

    def reset(self) -> None:
        self.states      = np.zeros((self.rollout_steps, self.state_dim), dtype=np.float32)
        self.actions     = np.zeros(self.rollout_steps, dtype=np.int64)
        self.rewards     = np.zeros(self.rollout_steps, dtype=np.float32)
        self.values      = np.zeros(self.rollout_steps, dtype=np.float32)
        self.log_probs   = np.zeros(self.rollout_steps, dtype=np.float32)
        self.dones       = np.zeros(self.rollout_steps, dtype=np.float32)
        self.advantages  = np.zeros(self.rollout_steps, dtype=np.float32)
        self.returns     = np.zeros(self.rollout_steps, dtype=np.float32)
        self._ptr = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        i = self._ptr
        self.states[i]    = state
        self.actions[i]   = action
        self.rewards[i]   = reward
        self.values[i]    = value
        self.log_probs[i] = log_prob
        self.dones[i]     = float(done)
        self._ptr += 1

    def is_full(self) -> bool:
        return self._ptr >= self.rollout_steps

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        """
        Compute GAE(λ) advantages and discounted returns in-place.

        δ_t   = r_t + γ V(s_{t+1}) − V(s_t)
        Â_t   = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …
        G_t   = Â_t + V(s_t)  (used as critic target)
        """
        gae = 0.0
        for t in reversed(range(self._ptr)):
            next_val  = last_value if t == self._ptr - 1 else self.values[t + 1]
            mask      = 1.0 - self.dones[t]
            delta     = self.rewards[t] + gamma * next_val * mask - self.values[t]
            gae       = delta + gamma * gae_lambda * mask * gae
            self.advantages[t] = gae
            self.returns[t]    = gae + self.values[t]

        # Normalise advantages (reduces variance during update)
        adv = self.advantages[:self._ptr]
        self.advantages[:self._ptr] = (adv - adv.mean()) / (adv.std() + 1e-8)

    def get_minibatches(
        self, minibatch_size: int
    ) -> List[Dict[str, np.ndarray]]:
        """Shuffle and split the rollout into mini-batches."""
        n = self._ptr
        indices = np.random.permutation(n)
        batches = []
        for start in range(0, n, minibatch_size):
            idx = indices[start : start + minibatch_size]
            batches.append({
                "states":     self.states[idx],
                "actions":    self.actions[idx],
                "old_log_probs": self.log_probs[idx],
                "advantages": self.advantages[idx],
                "returns":    self.returns[idx],
            })
        return batches


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """
    On-policy PPO agent that learns which specialist agent to route each task to.

    Usage
    -----
    1. Collect rollout_steps transitions by calling get_action_and_value().
    2. Call update(last_value) at the end of each rollout.
    3. Repeat.
    """

    def __init__(self, cfg: PPOConfig, device: str = "cpu", seed: int = 42) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(seed)

        self.ac = ActorCritic(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dims
        ).to(self.device)

        self.optimiser = optim.Adam(
            self.ac.parameters(), lr=cfg.actor_lr, eps=1e-5
        )

        self.rollout = PPORolloutBuffer(cfg.rollout_steps, cfg.state_dim)

        # Diagnostics
        self.policy_loss_history: list = []
        self.value_loss_history: list  = []
        self.entropy_history: list     = []
        self.kl_history: list          = []

    # ------------------------------------------------------------------
    # Action selection during rollout
    # ------------------------------------------------------------------

    def get_action_and_value(
        self, state: np.ndarray, greedy: bool = False
    ) -> Tuple[int, float, float]:
        """
        Returns (action, log_prob, value) for one state.
        Also buffers the transition — call add_reward_and_done() next.
        """
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob, _ = self.ac.get_action(s, deterministic=greedy)
            _, value = self.ac.forward(s)
        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        self.rollout.add(state, action, reward, value, log_prob, done)

    def is_rollout_complete(self) -> bool:
        return self.rollout.is_full()

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def update(self, last_value: float) -> Dict[str, float]:
        """
        Run `ppo_epochs` passes of the clipped surrogate objective over
        the current rollout.  Returns diagnostic dict.
        """
        self.rollout.compute_gae(last_value, self.cfg.gamma, self.cfg.gae_lambda)

        total_policy_loss = 0.0
        total_value_loss  = 0.0
        total_entropy     = 0.0
        total_kl          = 0.0
        n_updates         = 0

        for _ in range(self.cfg.ppo_epochs):
            for batch in self.rollout.get_minibatches(self.cfg.minibatch_size):

                states_t    = torch.FloatTensor(batch["states"]).to(self.device)
                actions_t   = torch.LongTensor(batch["actions"]).to(self.device)
                old_lp_t    = torch.FloatTensor(batch["old_log_probs"]).to(self.device)
                adv_t       = torch.FloatTensor(batch["advantages"]).to(self.device)
                returns_t   = torch.FloatTensor(batch["returns"]).to(self.device)

                new_lp, entropy, value = self.ac.evaluate_actions(states_t, actions_t)

                # Probability ratio r_t(θ) = π_new / π_old
                ratio = torch.exp(new_lp - old_lp_t)

                # Clipped surrogate loss (negated because we maximise)
                surrogate1 = ratio * adv_t
                surrogate2 = torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv_t
                policy_loss = -torch.min(surrogate1, surrogate2).mean()

                # Value function loss
                value_loss = F.mse_loss(value, returns_t)

                # Entropy bonus (encourages exploration)
                entropy_loss = -entropy.mean()

                # Combined loss
                loss = (
                    policy_loss
                    + self.cfg.value_coef  * value_loss
                    + self.cfg.entropy_coef * entropy_loss
                )

                self.optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.cfg.max_grad_norm)
                self.optimiser.step()

                # Approximate KL divergence (for early stopping diagnostic)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (new_lp - old_lp_t)).mean().item()

                total_policy_loss += float(policy_loss.item())
                total_value_loss  += float(value_loss.item())
                total_entropy     += float(-entropy_loss.item())
                total_kl          += float(approx_kl)
                n_updates += 1

        self.rollout.reset()

        stats = {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss":  total_value_loss  / n_updates,
            "entropy":     total_entropy     / n_updates,
            "approx_kl":   total_kl          / n_updates,
        }
        self.policy_loss_history.append(stats["policy_loss"])
        self.value_loss_history.append(stats["value_loss"])
        self.entropy_history.append(stats["entropy"])
        self.kl_history.append(stats["approx_kl"])
        return stats

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "ac": self.ac.state_dict(),
            "optimiser": self.optimiser.state_dict(),
        }, path)
        logger.info("PPO checkpoint saved to %s", path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.ac.load_state_dict(ckpt["ac"])
        self.optimiser.load_state_dict(ckpt["optimiser"])
        logger.info("PPO checkpoint loaded from %s", path)
