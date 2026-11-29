"""Generates all 12 required training graphs from actual logged CSV/JSON data."""

import json
import os
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def _save_fig(path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    return path


def generate_training_plots(log_dir: str, out_dir: str, prefix: str = "train") -> Dict[str, str]:
    """Generate all 12 training diagnostic graphs from actual training logs."""
    os.makedirs(out_dir, exist_ok=True)
    upd_path = os.path.join(log_dir, "training_metrics.csv")
    ep_path = os.path.join(log_dir, "episode_metrics.csv")
    if not os.path.exists(upd_path) or not os.path.exists(ep_path):
        raise FileNotFoundError(f"Training logs missing in {log_dir}")

    df_upd = pd.read_csv(upd_path)
    df_ep = pd.read_csv(ep_path)
    saved: Dict[str, str] = {}

    if len(df_ep) == 0 or len(df_upd) == 0:
        raise ValueError("Training log CSVs are empty; cannot generate plots.")

    # 1. Episode reward vs training timesteps
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_ep["global_steps"] / 1000.0, df_ep["episode_reward"], color="#1f77b4", alpha=0.65, lw=1.2, label="Episode Reward")
    ax.set_title("Episode Reward vs. Training Timesteps", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Episode Return")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["episode_reward"] = _save_fig(os.path.join(out_dir, f"{prefix}_01_episode_reward.png"))

    # 2. Moving average episode reward (+/- 1 SD)
    win = max(5, min(25, len(df_ep) // 5 or 1))
    ma = df_ep["episode_reward"].rolling(window=win, min_periods=1).mean()
    msd = df_ep["episode_reward"].rolling(window=win, min_periods=1).std().fillna(0.0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x_k = df_ep["global_steps"] / 1000.0
    ax.plot(x_k, df_ep["episode_reward"], color="#aec7e8", alpha=0.5, lw=0.9, label="Raw Episode Return")
    ax.plot(x_k, ma, color="#1f77b4", lw=2.2, label=f"Moving Avg (window={win})")
    ax.fill_between(x_k, ma - msd, ma + msd, color="#1f77b4", alpha=0.18, label="±1 Std Dev")
    ax.set_title("Moving Average Episode Reward", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Episode Return")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["moving_avg_reward"] = _save_fig(os.path.join(out_dir, f"{prefix}_02_moving_avg_reward.png"))

    # 3. Actor loss
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["actor_loss"], color="#d62728", lw=2.0, label="PPO Clipped Actor Loss")
    ax.set_title("Actor (Policy) Loss vs. Training Timesteps", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Actor Loss")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["actor_loss"] = _save_fig(os.path.join(out_dir, f"{prefix}_03_actor_loss.png"))

    # 4. Critic/value loss
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["critic_loss"], color="#9467bd", lw=2.0, label="Critic MSE Loss")
    ax.set_title("Critic (Value) Loss vs. Training Timesteps", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Value Loss")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["critic_loss"] = _save_fig(os.path.join(out_dir, f"{prefix}_04_critic_loss.png"))

    # 5. Policy entropy
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["entropy"], color="#2ca02c", lw=2.0, label="Policy Differential Entropy")
    ax.set_title("Policy Entropy vs. Training Timesteps", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Entropy (nats)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["policy_entropy"] = _save_fig(os.path.join(out_dir, f"{prefix}_05_policy_entropy.png"))

    # 6. Approximate KL divergence
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["approx_kl"], color="#ff7f0e", lw=2.0, label="Approx KL Divergence")
    ax.set_title("Approximate KL Divergence per PPO Update", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("KL Divergence")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["approx_kl"] = _save_fig(os.path.join(out_dir, f"{prefix}_06_approx_kl.png"))

    # 7. Explained variance
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["explained_variance"], color="#17becf", lw=2.0, label="Explained Variance")
    ax.axhline(1.0, color="black", linestyle="--", lw=1.0, alpha=0.5, label="Ideal (1.0)")
    ax.set_title("Value Function Explained Variance", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Explained Variance")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["explained_variance"] = _save_fig(os.path.join(out_dir, f"{prefix}_07_explained_variance.png"))

    # 8. Episode length
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ep_len_ma = df_ep["episode_length"].rolling(window=win, min_periods=1).mean()
    ax.plot(x_k, df_ep["episode_length"], color="#c5b0d5", alpha=0.55, lw=0.9, label="Episode Length")
    ax.plot(x_k, ep_len_ma, color="#8c564b", lw=2.2, label=f"Moving Avg (window={win})")
    ax.set_title("Episode Length vs. Training Timesteps", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Steps Survived")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["episode_length"] = _save_fig(os.path.join(out_dir, f"{prefix}_08_episode_length.png"))

    # 9. Episode termination reasons
    counts = df_ep["termination_reason"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#4c72b0", edgecolor="black", alpha=0.85)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Episode Termination Reasons Distribution", fontweight="bold")
    ax.set_xlabel("Termination Reason")
    ax.set_ylabel("Episode Count")
    plt.xticks(rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.4)
    saved["termination_reasons"] = _save_fig(os.path.join(out_dir, f"{prefix}_09_termination_reasons.png"))

    # 10. Individual reward components
    comp_cols = [c for c in df_ep.columns if c.startswith("comp_weighted_") or c in ("comp_R_velocity", "comp_R_posture", "comp_R_gait", "comp_R_stability", "comp_C_effort", "comp_C_fall")]
    plot_cols = [c for c in ["comp_weighted_velocity", "comp_weighted_posture", "comp_weighted_gait", "comp_weighted_stability", "comp_weighted_effort", "comp_weighted_fall"] if c in df_ep.columns]
    if not plot_cols:
        plot_cols = comp_cols
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col in plot_cols:
        sm = df_ep[col].rolling(window=win, min_periods=1).mean()
        ax.plot(x_k, sm, lw=1.9, label=col.replace("comp_weighted_", "w·"))
    ax.set_title("Individual Weighted Reward Components Over Training", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Per-Step Weighted Contribution")
    ax.grid(True, alpha=0.4)
    ax.legend(ncol=2, fontsize=9)
    saved["reward_components"] = _save_fig(os.path.join(out_dir, f"{prefix}_10_reward_components.png"))

    # 11. Training speed (FPS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["global_steps"] / 1000.0, df_upd["fps"], color="#2ca02c", lw=2.0, label="Environment Steps / Sec")
    ax.set_title("Training Throughput (Simulation Steps per Second)", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)")
    ax.set_ylabel("Throughput (steps/sec)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["training_fps"] = _save_fig(os.path.join(out_dir, f"{prefix}_11_training_fps.png"))

    # 12. Wall-clock training time
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_upd["wall_time_sec"] / 60.0, df_upd["global_steps"] / 1000.0, color="#1f77b4", lw=2.2, label="Cumulative Steps")
    ax.set_title("Wall-Clock Training Time vs. Steps Completed", fontweight="bold")
    ax.set_xlabel("Wall-Clock Time (minutes)")
    ax.set_ylabel("Training Timesteps (k)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["wall_clock_time"] = _save_fig(os.path.join(out_dir, f"{prefix}_12_wall_clock_time.png"))

    return saved
