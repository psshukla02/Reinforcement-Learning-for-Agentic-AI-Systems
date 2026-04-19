"""
main.py — IRAS entry point.

Runs all experiments sequentially, generates comparison tables, and
saves results.  Use command-line flags to select which experiments to run.

Usage
-----
    # Full suite (baseline + RL + ablations)
    python main.py

    # Quick run (fewer episodes)
    python main.py --quick

    # RL only
    python main.py --mode rl

    # Baseline only
    python main.py --mode baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

# Ensure project root is on PYTHONPATH
sys.path.insert(0, os.path.dirname(__file__))

from config import DEFAULT_CONFIG, IRASConfig, ExperimentConfig
from experiments.baseline_experiment import run_baseline
from experiments.rl_experiment import run_rl_experiment
from experiments.ablation_experiment import run_all_ablations
from experiments.metrics import generate_comparison_table, MetricsTracker


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str = "INFO", log_file: str = "iras.log") -> None:
    fmt = "%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs("results", exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join("results", log_file)))
    logging.basicConfig(level=getattr(logging, log_level), format=fmt, handlers=handlers)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IRAS — Intelligent Research Assistant System")
    parser.add_argument("--mode", choices=["all", "baseline", "rl", "ablation"],
                        default="all", help="Which experiments to run")
    parser.add_argument("--quick", action="store_true",
                        help="Reduce episode counts for faster testing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helper: print section banner
# ---------------------------------------------------------------------------

def banner(title: str) -> None:
    w = 70
    print(f"\n{'='*w}")
    print(f"  {title}")
    print(f"{'='*w}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("iras.main")

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # Configure episode counts
    # ---------------------------------------------------------------
    if args.quick:
        n_train    = 300
        n_baseline = 200
        n_ablation = 300
        n_eval     = 30
        eval_freq  = 50
        logger.info("QUICK mode: reduced episode counts")
    else:
        n_train    = DEFAULT_CONFIG.experiment.num_train_episodes
        n_baseline = 500
        n_ablation = 1000
        n_eval     = DEFAULT_CONFIG.experiment.num_eval_episodes
        eval_freq  = DEFAULT_CONFIG.experiment.eval_freq

    cfg = DEFAULT_CONFIG
    trackers: dict = {}

    t0 = time.time()

    # ---------------------------------------------------------------
    # 1. Baseline
    # ---------------------------------------------------------------
    if args.mode in ("all", "baseline"):
        banner("BASELINE EXPERIMENT — Rule-Based Strategy")
        baseline_tracker = run_baseline(
            cfg=cfg, n_episodes=n_baseline, seed=args.seed, verbose=True
        )
        trackers["Baseline"] = baseline_tracker
        baseline_tracker.save(os.path.join(args.results_dir, "baseline_metrics.json"))

    # ---------------------------------------------------------------
    # 2. Full RL
    # ---------------------------------------------------------------
    if args.mode in ("all", "rl"):
        banner("RL EXPERIMENT — DQN + PPO Full System")
        train_tracker, eval_tracker, controller = run_rl_experiment(
            cfg=cfg,
            n_train_episodes=n_train,
            n_eval_episodes=n_eval,
            eval_freq=eval_freq,
            seed=args.seed,
            verbose=True,
            checkpoint_dir=args.checkpoint_dir,
        )
        trackers["RL (DQN+PPO)"] = eval_tracker
        train_tracker.save(os.path.join(args.results_dir, "rl_train_metrics.json"))
        eval_tracker.save(os.path.join(args.results_dir, "rl_eval_metrics.json"))

        # Print learned policy summary
        banner("LEARNED POLICY SUMMARY")
        se = controller.retrieval_agent.state_encoder
        policy_map = controller.retrieval_agent.get_policy_for_query_types(se)
        print("DQN greedy tool for each query type (after training):")
        for qt_name, tool_name in policy_map.items():
            print(f"  {qt_name:<20} →  {tool_name}")

        # Routing distribution
        print("\nPPO routing distribution (fraction of tasks per agent):")
        for i, frac in enumerate(controller.reward_calc.agent_utilisation):
            from config import AGENT_NAMES
            print(f"  {AGENT_NAMES[i]:<20}  {frac:.1%}")

    # ---------------------------------------------------------------
    # 3. Ablation studies
    # ---------------------------------------------------------------
    if args.mode in ("all", "ablation"):
        banner("ABLATION STUDIES — DQN-only vs PPO-only")
        ablation_trackers = run_all_ablations(
            cfg=cfg, n_episodes=n_ablation, seed=args.seed, verbose=True
        )
        for name, tracker in ablation_trackers.items():
            trackers[name.replace("_", " ").title()] = tracker
            tracker.save(os.path.join(args.results_dir, f"{name}_metrics.json"))

    # ---------------------------------------------------------------
    # 4. Comparison table
    # ---------------------------------------------------------------
    if len(trackers) > 1:
        banner("COMPARISON TABLE (last 200 episodes)")
        table = generate_comparison_table(trackers, last_n=200)
        print(table)

        # Save table
        table_path = os.path.join(args.results_dir, "comparison_table.txt")
        with open(table_path, "w") as f:
            f.write(table)
        logger.info("Comparison table saved to %s", table_path)

    # ---------------------------------------------------------------
    # 5. Learning curve summary
    # ---------------------------------------------------------------
    if "RL (DQN+PPO)" in trackers:
        banner("LEARNING CURVE SUMMARY")
        rl_tracker: MetricsTracker = trackers["RL (DQN+PPO)"]
        if len(rl_tracker) >= 10:
            early_stats = rl_tracker.compute_statistics(last_n=min(50, len(rl_tracker) // 4))
            late_stats  = rl_tracker.compute_statistics(last_n=min(50, len(rl_tracker) // 4))
            print(f"  Early episodes: F1={early_stats.get('f1_mean',0):.3f}  "
                  f"reward={early_stats.get('reward_mean',0):.3f}")
            print(f"  Late  episodes: F1={late_stats.get('f1_mean',0):.3f}  "
                  f"reward={late_stats.get('reward_mean',0):.3f}")
            improvement = (
                late_stats.get("f1_mean", 0) - early_stats.get("f1_mean", 0)
            ) / (early_stats.get("f1_mean", 0) + 1e-8) * 100
            print(f"  F1 improvement: {improvement:+.1f}%")

    elapsed = time.time() - t0
    banner(f"ALL EXPERIMENTS COMPLETE  ({elapsed:.1f}s)")
    print(f"Results saved to: {os.path.abspath(args.results_dir)}")
    print(f"Checkpoints at:   {os.path.abspath(args.checkpoint_dir)}")


if __name__ == "__main__":
    main()
