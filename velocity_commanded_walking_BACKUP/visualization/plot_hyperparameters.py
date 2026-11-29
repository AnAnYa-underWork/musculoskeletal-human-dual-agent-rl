"""Hyperparameter experiment comparison and convergence overlay charts."""

import os
from typing import Dict, List
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def _save(path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    return path


def generate_hyperparameter_plots(
    comparison_csv: str,
    experiment_log_dirs: Dict[str, str],
    out_dir: str,
) -> Dict[str, str]:
    """Generate hyperparameter comparison bar charts and learning curve overlays."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(comparison_csv)
    saved: Dict[str, str] = {}

    if len(df) == 0:
        return saved

    # 15. Hyperparameter comparison charts (Reward, Vel MAE, Success Rate, Ep Duration)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    names = df["experiment_name"].astype(str).tolist()
    x = range(len(names))

    axes[0, 0].bar(x, df["final_mean_reward"], color="#1f77b4", alpha=0.85)
    axes[0, 0].set_title("Final Mean Training Reward", fontweight="bold")
    axes[0, 0].set_ylabel("Episode Reward")

    axes[0, 1].bar(x, df["eval_vel_mae_mean"], yerr=df.get("eval_vel_mae_std", 0.0), capsize=3, color="#d62728", alpha=0.85)
    axes[0, 1].set_title("Evaluation Velocity Tracking MAE (Lower is Better)", fontweight="bold")
    axes[0, 1].set_ylabel("MAE (m/s)")

    axes[1, 0].bar(x, df["eval_walking_success_pct"], color="#2ca02c", alpha=0.85)
    axes[1, 0].set_title("Walking Success Rate (%)", fontweight="bold")
    axes[1, 0].set_ylabel("Success (%)")
    axes[1, 0].set_ylim(0, 105)

    axes[1, 1].bar(x, df["eval_ep_duration_mean"], color="#9467bd", alpha=0.85)
    axes[1, 1].set_title("Mean Evaluation Episode Duration (s)", fontweight="bold")
    axes[1, 1].set_ylabel("Duration (s)")

    for ax in axes.flat:
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.4)

    fig.suptitle("Hyperparameter Experiment Comparison Summary", fontweight="bold", fontsize=13)
    saved["hyperparam_comparison"] = _save(os.path.join(out_dir, "exp_15_hyperparameter_comparison.png"))

    # 16. Training convergence comparison across experiments
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for exp_name, log_dir in experiment_log_dirs.items():
        upd_csv = os.path.join(log_dir, "training_metrics.csv")
        if os.path.exists(upd_csv):
            df_u = pd.read_csv(upd_csv)
            if len(df_u) > 0:
                ax.plot(df_u["global_steps"] / 1000.0, df_u["mean_episode_reward"], lw=2.0, label=exp_name)
    ax.set_title("Training Convergence Comparison Across Hyperparameter Runs", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Mean Episode Reward")
    ax.grid(True, alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5)
    saved["convergence_comparison"] = _save(os.path.join(out_dir, "exp_16_training_convergence_comparison.png"))

    return saved
