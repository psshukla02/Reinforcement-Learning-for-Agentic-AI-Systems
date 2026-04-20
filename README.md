# IRAS — Intelligent Research Assistant System

**Reinforcement Learning for Agentic AI Systems** | Final Project

A production-quality multi-agent research assistant where a **Double-DQN** learns
optimal tool selection and a **PPO actor-critic** learns task routing — both
improving measurably through experience.

Demo: https://youtu.be/d4cDBvj4uDM

---

## Project Overview

IRAS automates scientific literature synthesis.  A researcher issues a natural-
language query; IRAS returns a ranked, synthesised, quality-assessed answer drawn
from a simulated corpus of 500 papers.

The key insight: *which tools to use, and which agents should handle each task*,
cannot be hard-coded.  A broad survey query benefits from citation traversal;
a specific-fact query needs targeted precision search.  RL discovers these
alignments without human-engineered rules.

### What IRAS learns

| Component | RL Method | What it learns |
|-----------|-----------|----------------|
| RetrievalAgent | Double-DQN | Which of 7 tools to invoke at each step for each query type |
| ControllerAgent | PPO (Actor-Critic) | Which specialist agent to route each task to |

### Key results (full 2000-episode run)

| Metric | Baseline (rules) | DQN-only | PPO-only | Full RL (DQN+PPO) |
|--------|-----------------|----------|----------|-------------------|
| Synthesis Quality | 0.19 | 0.52 | 0.52 | **0.56** |
| F1 Score | 0.095 | 0.13 | 0.13 | **0.15** |
| Avg Steps Used | 5.0 | 4.5 | 4.4 | **4.2** |
| Success Rate | 0% | 5% | 4% | **8%** |

RL achieves **~3× synthesis quality** improvement over the rule-based baseline.

---

## Architecture

```
User Query
    │
    ▼
ControllerAgent  ← PPO learns routing
    │   routes to →
    ├── QueryAgent         (query classification & expansion)
    ├── RetrievalAgent  ← DQN learns tool selection
    │       │   calls →
    │       ├── BroadSemanticSearch
    │       ├── TargetedSearch
    │       ├── CitationAnalysis
    │       ├── MethodologyExtraction
    │       ├── FactVerification
    │       ├── CrossReference
    │       └── ★ NoveltyDetector  (custom tool)
    ├── AnalysisAgent      (methodology, gaps, findings)
    └── QualityAgent       (de-duplication, synthesis, confidence)
```

### Custom Tool: NoveltyDetector

The **NoveltyDetectorTool** (`tools/novelty_detector.py`) is the system's key
innovation.  It estimates whether a candidate paper lies *outside the knowledge
frontier* of the current retrieved set, using:

1. **Geometric novelty** — distance of paper embedding from cluster centroid
   vs. cluster radius: `tanh((dist − radius) / radius)`
2. **Temporal novelty boost** — recent papers that cite known work and extend it
3. **Intrinsic novelty** — peer-review novelty score from the corpus

This prevents echo-chamber retrieval and directly improves gap-analysis tasks.

---

## Repository Structure

```
iras_project/
├── agents/
│   ├── base_agent.py        # Abstract base with memory + message passing
│   ├── controller_agent.py  # PPO-driven orchestrator
│   ├── query_agent.py       # Query classification & expansion
│   ├── retrieval_agent.py   # DQN-driven tool selection
│   ├── analysis_agent.py    # Methodology, findings, gap detection
│   └── quality_agent.py     # De-duplication, synthesis, confidence
├── rl/
│   ├── dqn.py               # Double-DQN with soft target updates
│   ├── ppo.py               # PPO Actor-Critic with GAE
│   ├── replay_buffer.py     # Uniform + Prioritised replay
│   └── reward_calculator.py # Multi-component shaped rewards
├── tools/
│   ├── search_tool.py       # Broad + Targeted + CrossReference search
│   ├── citation_tool.py     # BFS citation-graph traversal
│   ├── analysis_tools.py    # Methodology extraction + Fact verification
│   └── novelty_detector.py  # ★ Custom novelty detection tool
├── environment/
│   ├── corpus.py            # 500-paper synthetic corpus generator
│   ├── research_env.py      # Gym-compatible episode simulator
│   └── state_encoder.py     # DQN (128-dim) + PPO (96-dim) encoders
├── experiments/
│   ├── baseline_experiment.py  # Rule-based baseline
│   ├── rl_experiment.py        # Full RL training loop
│   ├── ablation_experiment.py  # DQN-only / PPO-only ablations
│   └── metrics.py              # EpisodeMetrics + comparison table
├── config.py                # All hyperparameters
├── main.py                  # CLI entry point
└── requirements.txt
```

---

## Setup

```bash
# 1. Clone / unzip the project
cd iras_project

# 2. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 3. Quick smoke test (~12s)
python main.py --quick --mode all

# 4. Full training run (~8–15 min depending on hardware)
python main.py

# 5. Individual experiments
python main.py --mode baseline
python main.py --mode rl
python main.py --mode ablation
```

---

## How to Run Experiments

### Quick validation
```bash
python main.py --quick --mode all
```
Runs 200 baseline + 300 RL + 300 ablation episodes.  Completes in ~12 seconds.

### Full training
```bash
python main.py --mode all
```
Runs 500 baseline + 2000 RL + 1000 ablation episodes.  Shows clear learning curves.

### Debug logging
```bash
python main.py --quick --log-level DEBUG
```

### Custom seed
```bash
python main.py --seed 123
```

---

## Output Files

All results are saved in `results/`:

| File | Contents |
|------|----------|
| `baseline_metrics.json` | Baseline per-episode stats |
| `rl_train_metrics.json` | RL training learning curves |
| `rl_eval_metrics.json`  | RL evaluation snapshots |
| `dqn_only_metrics.json` | DQN-only ablation |
| `ppo_only_metrics.json` | PPO-only ablation |
| `comparison_table.txt`  | Formatted comparison across all methods |

Checkpoints are saved in `checkpoints/ep_N/`:
- `dqn.pt` — DQN state dict + optimiser
- `ppo.pt` — PPO Actor-Critic state dict + optimiser

---

## RL Design Summary

### DQN (Tool Selection)

**State** (128-dim): query type, complexity, topic, budget, retrieved-doc statistics,
tool usage history (which tools used + their average rewards), step fraction,
and the raw query embedding.

**Action**: one of 7 tools — broad_search, targeted_search, citation_analysis,
methodology_extraction, fact_verification, cross_reference, novelty_assessment.

**Reward**: `α·quality_gain + β·novelty_bonus + γ·coverage - δ·cost - ε·redundancy`

The DQN discovers that:
- broad_survey queries → broad_search → citation_analysis → cross_reference
- specific_fact queries → targeted_search → fact_verification
- gap_analysis queries → broad_search → novelty_assessment → citation_analysis

### PPO (Task Routing)

**State** (96-dim): task type + complexity, per-agent performance history,
routing history, system-level statistics, projected query embedding.

**Action**: route task to one of 4 specialist agents.

**Reward**: `quality × routing_fit − load_imbalance − latency_penalty`

The PPO discovers that methodology/comparison tasks benefit from AnalysisAgent,
while factual tasks are faster via RetrievalAgent → QualityAgent.

---

## Innovation

1. **Contextual Tool Orchestration**: DQN learns *sequences* of tools adapted
   to query context, not just a single selection.

2. **NoveltyDetector**: embedding-space frontier estimation as a retrieval tool —
   novel in the context of agentic RL systems.

3. **Hierarchical RL**: DQN operates at the tool level (micro); PPO operates at
   the agent routing level (macro).  Both learn simultaneously with non-interfering
   reward signals.

4. **Shaped Reward Engineering**: tool-query fit matrix with sequence alignment
   bonus guides DQN exploration without fully supervising it.

---

## Requirements

- Python 3.9+
- PyTorch >= 2.0
- NumPy >= 1.24
- No GPU required (CPU inference is fast enough for this simulation scale)
