import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ── 1. Learning Curve Plots ──────────────────────────────────────────────────

with open(os.path.join(RESULTS_DIR, "rl_train_metrics.json")) as f:
    data = json.load(f)

episodes = data["learning_curve_reward"]["episodes"]
rewards  = data["learning_curve_reward"]["values"]

# rolling window smoothing
def smooth(y, w=20):
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    return np.convolve(y, kernel, mode="valid")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("RL Training Learning Curves", fontsize=16, fontweight="bold")

# --- Reward over episodes ---
ax = axes[0, 0]
eps_arr = np.array(episodes)
rew_arr = np.array(rewards)
ax.plot(eps_arr, rew_arr, alpha=0.3, color="#4C72B0", linewidth=0.8, label="Raw")
sm = smooth(rew_arr, 20)
ax.plot(eps_arr[len(eps_arr) - len(sm):], sm, color="#4C72B0", linewidth=2, label="Smoothed (w=20)")
ax.set_title("Reward over Episodes")
ax.set_xlabel("Episode")
ax.set_ylabel("Reward")
ax.legend()
ax.grid(True, alpha=0.3)

# --- Per query-type metrics bar chart ---
ax = axes[0, 1]
qt = data["per_query_type"]
qt_names = [v["query_type_name"] for v in qt.values()]
qt_f1    = [v["f1_mean"] for v in qt.values()]
qt_q     = [v["quality_mean"] for v in qt.values()]
x = np.arange(len(qt_names))
w = 0.35
ax.bar(x - w/2, qt_f1, w, label="F1 Score",        color="#4C72B0")
ax.bar(x + w/2, qt_q,  w, label="Synthesis Quality", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(qt_names, rotation=15, ha="right", fontsize=9)
ax.set_title("F1 & Quality by Query Type")
ax.set_ylabel("Score")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

# --- Reward trend phases (annotated) ---
ax = axes[1, 0]
ax.plot(eps_arr, rew_arr, alpha=0.25, color="gray", linewidth=0.7)
sm30 = smooth(rew_arr, 30)
ep_sm = eps_arr[len(eps_arr) - len(sm30):]
ax.plot(ep_sm, sm30, color="#2ca02c", linewidth=2.2)
ax.axvline(100, color="red",    linestyle="--", alpha=0.6, label="ep 100")
ax.axvline(200, color="orange", linestyle="--", alpha=0.6, label="ep 200")
ax.set_title("Reward Trend with Phase Markers")
ax.set_xlabel("Episode")
ax.set_ylabel("Reward")
ax.legend()
ax.grid(True, alpha=0.3)

# --- Quality, Novelty, Budget over query types (radar-style line) ---
ax = axes[1, 1]
metrics  = ["quality_mean", "novelty_mean", "budget_mean", "precision_mean"]
labels   = ["Quality", "Novelty", "Budget", "Precision"]
colors   = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
for metric, label, color in zip(metrics, labels, colors):
    vals = [v[metric] for v in qt.values()]
    ax.plot(qt_names, vals, marker="o", label=label, color=color)
ax.set_title("Metrics per Query Type")
ax.set_xticklabels(qt_names, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out1 = os.path.join(RESULTS_DIR, "learning_curves.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# ── 2. Comparison Bar Charts ─────────────────────────────────────────────────

methods = ["Baseline", "DQN-only", "PPO-only", "Full RL\n(DQN+PPO)"]

comparison = {
    "F1 Score":          {"Baseline": 0.104, "DQN-only": 0.133, "PPO-only": 0.127, "Full RL\n(DQN+PPO)": 0.133},
    "Recall":            {"Baseline": 0.726, "DQN-only": 0.517, "PPO-only": 0.523, "Full RL\n(DQN+PPO)": 0.538},
    "Precision":         {"Baseline": 0.056, "DQN-only": 0.078, "PPO-only": 0.074, "Full RL\n(DQN+PPO)": 0.076},
    "Synthesis Quality": {"Baseline": 0.216, "DQN-only": 0.537, "PPO-only": 0.543, "Full RL\n(DQN+PPO)": 0.524},
    "Avg Reward":        {"Baseline": 1.36,  "DQN-only": 0.75,  "PPO-only": 0.92,  "Full RL\n(DQN+PPO)": 0.55},
    "Avg Steps":         {"Baseline": 5.00,  "DQN-only": 3.73,  "PPO-only": 4.41,  "Full RL\n(DQN+PPO)": 3.19},
    "Novelty":           {"Baseline": 0.456, "DQN-only": 0.457, "PPO-only": 0.455, "Full RL\n(DQN+PPO)": 0.458},
    "Success Rate":      {"Baseline": 0.000, "DQN-only": 0.015, "PPO-only": 0.000, "Full RL\n(DQN+PPO)": 0.000},
}

std_data = {
    "F1 Score":          {"Baseline": 0.031, "DQN-only": 0.059, "PPO-only": 0.059, "Full RL\n(DQN+PPO)": 0.057},
    "Recall":            {"Baseline": 0.194, "DQN-only": 0.209, "PPO-only": 0.247, "Full RL\n(DQN+PPO)": 0.223},
    "Precision":         {"Baseline": 0.017, "DQN-only": 0.037, "PPO-only": 0.038, "Full RL\n(DQN+PPO)": 0.034},
    "Synthesis Quality": {"Baseline": 0.061, "DQN-only": 0.041, "PPO-only": 0.045, "Full RL\n(DQN+PPO)": 0.029},
    "Avg Reward":        {"Baseline": 0.34,  "DQN-only": 0.34,  "PPO-only": 0.37,  "Full RL\n(DQN+PPO)": 0.26},
    "Avg Steps":         {"Baseline": 0.00,  "DQN-only": 0.67,  "PPO-only": 0.72,  "Full RL\n(DQN+PPO)": 0.49},
    "Novelty":           {"Baseline": 0.018, "DQN-only": 0.029, "PPO-only": 0.029, "Full RL\n(DQN+PPO)": 0.026},
    "Success Rate":      {"Baseline": 0.000, "DQN-only": 0.015, "PPO-only": 0.000, "Full RL\n(DQN+PPO)": 0.000},
}

palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
x = np.arange(len(methods))
w = 0.5

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Baseline vs. DQN-only vs. PPO-only vs. Full RL (DQN+PPO)", fontsize=15, fontweight="bold")

for idx, (metric, vals) in enumerate(comparison.items()):
    ax = axes[idx // 4][idx % 4]
    heights = [vals[m] for m in methods]
    errs    = [std_data[metric][m] for m in methods]
    bars = ax.bar(x, heights, w, yerr=errs, capsize=4,
                  color=palette, edgecolor="white", linewidth=0.5)
    ax.set_title(metric, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Base", "DQN", "PPO", "Full RL"], fontsize=8)
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, h in zip(bars, heights):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(errs) * 0.05,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7)

legend_handles = [mpatches.Patch(color=palette[i], label=m.replace("\n", " ")) for i, m in enumerate(methods)]
fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.04, 1, 1])
out2 = os.path.join(RESULTS_DIR, "comparison_bar_charts.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
