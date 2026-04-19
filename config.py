"""
config.py — Master configuration for the Intelligent Research Assistant System (IRAS).

All hyper-parameters, environment settings, and experiment knobs live here so that
no magic numbers appear in the implementation files.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List
import os


# ---------------------------------------------------------------------------
# RL: Deep Q-Network (tool selection inside RetrievalAgent)
# ---------------------------------------------------------------------------

@dataclass
class DQNConfig:
    """Hyper-parameters for the Double-DQN that learns tool selection."""

    # Network architecture
    state_dim: int = 128          # dimensionality of the state vector fed to the network
    action_dim: int = 7           # number of tools available
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])

    # Optimisation
    lr: float = 1e-4
    gamma: float = 0.99           # discount factor
    tau: float = 0.005            # soft target-network update coefficient

    # Exploration (ε-greedy)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.997      # multiplicative decay per episode

    # Replay buffer
    buffer_capacity: int = 50_000
    batch_size: int = 64
    warmup_steps: int = 1_000     # fill buffer before first update

    # Target network sync
    target_update_freq: int = 200  # hard-sync every N steps (fallback)
    use_double_dqn: bool = True    # mitigates overestimation bias


# ---------------------------------------------------------------------------
# RL: Proximal Policy Optimisation (task routing inside ControllerAgent)
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Hyper-parameters for the Actor-Critic PPO that learns task routing."""

    # Network architecture
    state_dim: int = 96           # controller state vector dimensionality
    action_dim: int = 4           # number of specialist agents
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])

    # Optimisation
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95      # λ for Generalised Advantage Estimation

    # PPO clipping
    clip_eps: float = 0.2         # ε in the surrogate objective
    entropy_coef: float = 0.02    # encourages exploration
    value_coef: float = 0.5       # critic loss weight
    max_grad_norm: float = 0.5

    # Training cadence
    ppo_epochs: int = 10          # optimisation passes per rollout
    minibatch_size: int = 64
    rollout_steps: int = 512      # collect this many transitions before update


# ---------------------------------------------------------------------------
# Simulation environment
# ---------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    """Parameters governing the synthetic research corpus and task generator."""

    corpus_size: int = 500        # number of simulated papers
    embedding_dim: int = 64       # dimensionality of paper/query embeddings
    num_topics: int = 10
    num_subtopics: int = 5
    max_steps_per_episode: int = 15  # budget in tool-use steps

    # Fractional cost of each tool (sum must be ≤ 1 per episode budget)
    tool_costs: Dict[str, float] = field(default_factory=lambda: {
        "broad_search":            0.10,
        "targeted_search":         0.15,
        "citation_analysis":       0.20,
        "methodology_extraction":  0.25,
        "fact_verification":       0.20,
        "cross_reference":         0.30,
        "novelty_assessment":      0.25,
    })

    # Stochasticity in tool outcomes (std of Gaussian noise on reward)
    tool_noise_std: float = 0.05

    # Fraction of corpus that qualifies as "ground truth" per task
    ground_truth_fraction: float = 0.06


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Controls the training / evaluation loop."""

    num_train_episodes: int = 2_000
    num_eval_episodes: int = 100
    eval_freq: int = 100          # evaluate every N training episodes
    seed: int = 42

    results_dir: str = "results"
    checkpoint_dir: str = "checkpoints"
    log_file: str = "iras_training.log"


# ---------------------------------------------------------------------------
# Top-level master config
# ---------------------------------------------------------------------------

@dataclass
class IRASConfig:
    """Aggregates all sub-configs.  Pass a single IRASConfig everywhere."""

    dqn: DQNConfig = field(default_factory=DQNConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    device: str = "cpu"           # "cuda" if available
    log_level: str = "INFO"


# Singleton default — import this in other modules
DEFAULT_CONFIG = IRASConfig()


# ---------------------------------------------------------------------------
# Tool index constants (shared across DQN and tools/)
# ---------------------------------------------------------------------------

TOOL_NAMES: List[str] = [
    "broad_search",            # 0
    "targeted_search",         # 1
    "citation_analysis",       # 2
    "methodology_extraction",  # 3
    "fact_verification",       # 4
    "cross_reference",         # 5
    "novelty_assessment",      # 6
]

TOOL_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(TOOL_NAMES)}

# Agent index constants (shared across PPO and agents/)
AGENT_NAMES: List[str] = [
    "query_agent",      # 0
    "retrieval_agent",  # 1
    "analysis_agent",   # 2
    "quality_agent",    # 3
]

AGENT_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(AGENT_NAMES)}

# Query type constants
QUERY_TYPE_NAMES: List[str] = [
    "broad_survey",     # 0 — wide coverage, many papers
    "specific_fact",    # 1 — narrow, single answer
    "methodology",      # 2 — how was X done?
    "comparison",       # 3 — A vs B
    "gap_analysis",     # 4 — what hasn't been done?
]

QUERY_TYPE_INDEX: Dict[str, int] = {
    name: idx for idx, name in enumerate(QUERY_TYPE_NAMES)
}

# Optimal first-tool mappings (ground truth used to shape reward calculator)
OPTIMAL_FIRST_TOOL: Dict[int, int] = {
    0: TOOL_INDEX["broad_search"],           # broad_survey
    1: TOOL_INDEX["targeted_search"],        # specific_fact
    2: TOOL_INDEX["targeted_search"],        # methodology
    3: TOOL_INDEX["broad_search"],           # comparison
    4: TOOL_INDEX["broad_search"],           # gap_analysis
}

# Optimal subsequent tools per query type (list of preferred sequences)
OPTIMAL_TOOL_SEQUENCES: Dict[int, List[int]] = {
    0: [TOOL_INDEX["broad_search"],           TOOL_INDEX["citation_analysis"],      TOOL_INDEX["cross_reference"]],
    1: [TOOL_INDEX["targeted_search"],        TOOL_INDEX["fact_verification"],      TOOL_INDEX["novelty_assessment"]],
    2: [TOOL_INDEX["targeted_search"],        TOOL_INDEX["methodology_extraction"], TOOL_INDEX["cross_reference"]],
    3: [TOOL_INDEX["broad_search"],           TOOL_INDEX["cross_reference"],        TOOL_INDEX["novelty_assessment"]],
    4: [TOOL_INDEX["broad_search"],           TOOL_INDEX["novelty_assessment"],     TOOL_INDEX["citation_analysis"]],
}
