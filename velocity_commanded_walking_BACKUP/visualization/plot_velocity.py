"""Velocity tracking, success rate, and control effort evaluation charts."""

import os
from typing import Dict
import numpy as np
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


def generate_velocity_plots(eval_dir: str, out_dir: str, prefix: str = "eval") -> Dict[str, str]:
    """Generate velocity tracking, success rate, and effort plots from evaluation outputs."""
    os.makedirs(out_dir, exist_ok=True)
    df_sum = pd.read_csv(os.path.join(eval_dir, "eval_summary.csv"))
    df_tr = pd.read_csv(os.path.join(eval_dir, "eval_trials.csv"))
    npz = np.load(os.path.join(eval_dir, "sample_trajectories.npz"))
    saved: Dict[str, str] = {}

    v_cmd = df_sum["target_velocity"].values

    # 1. Commanded vs actual velocity
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.errorbar(
        v_cmd,
        df_sum["mean_actual_vx_mean"],
        yerr=df_sum["mean_actual_vx_std"],
        fmt="o-",
        capsize=5,
        lw=2.2,
        color="#1f77b4",
        label="Policy Mean ± Std",
    )
    vmin, vmax = min(0.0, float(v_cmd.min())), float(v_cmd.max()) + 0.1
    ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=1.4, label="Ideal Tracking (y = x)")
    ax.set_title("Commanded Velocity vs. Actual Forward Velocity", fontweight="bold")
    ax.set_xlabel("Commanded Velocity (m/s)")
    ax.set_ylabel("Mean Actual Forward Velocity (m/s)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["cmd_vs_actual"] = _save(os.path.join(out_dir, f"{prefix}_01_cmd_vs_actual_velocity.png"))

    # 2. Velocity tracking error vs commanded velocity
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(v_cmd, df_sum["vel_mae_mean"], yerr=df_sum["vel_mae_std"], fmt="s-", capsize=4, lw=2.0, label="MAE (m/s)")
    ax.errorbar(v_cmd, df_sum["vel_rmse_mean"], yerr=df_sum["vel_rmse_std"], fmt="^--", capsize=4, lw=2.0, label="RMSE (m/s)")
    ax.set_title("Velocity Tracking Error vs. Commanded Velocity", fontweight="bold")
    ax.set_xlabel("Commanded Velocity (m/s)")
    ax.set_ylabel("Tracking Error (m/s)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["error_vs_cmd"] = _save(os.path.join(out_dir, f"{prefix}_02_velocity_error_vs_cmd.png"))

    # 3. Velocity tracking over time for each velocity + command change
    seg_names = sorted({k.split("__")[0] for k in npz.files})
    fig, ax = plt.subplots(figsize=(9, 5.0))
    for seg in seg_names:
        t = npz[f"{seg}__sim_time"]
        vx = npz[f"{seg}__actual_vx"]
        vc = npz[f"{seg}__command_velocity"]
        lbl = "Cmd Change" if seg == "command_change" else f"Cmd {seg.replace('v_', '')} m/s"
        line = ax.plot(t, vx, lw=1.8, label=f"{lbl} (actual)")[0]
        ax.plot(t, vc, linestyle="--", lw=1.2, color=line.get_color(), alpha=0.75)
    ax.set_title("Forward Velocity Tracking Over Time Across Trials", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Forward Velocity (m/s)")
    ax.grid(True, alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5)
    saved["tracking_over_time"] = _save(os.path.join(out_dir, f"{prefix}_03_velocity_tracking_time.png"))

    # 14. Walking success rate vs command velocity
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    succ_pct = df_sum["walking_success_mean"] * 100.0
    surv_pct = df_sum["survived_mean"] * 100.0
    w = 0.035
    ax.bar(v_cmd - w / 2, surv_pct, width=w, color="#ff7f0e", alpha=0.85, label="Survival Rate (%)")
    ax.bar(v_cmd + w / 2, succ_pct, width=w, color="#2ca02c", alpha=0.85, label="Walking Success Rate (%)")
    ax.set_title("Walking Success & Survival Rate vs. Command Velocity", fontweight="bold")
    ax.set_xlabel("Commanded Velocity (m/s)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend()
    saved["success_rate"] = _save(os.path.join(out_dir, f"{prefix}_14_walking_success_rate.png"))

    # 17. Control effort vs walking speed
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(
        v_cmd,
        df_sum["cumulative_control_effort_mean"],
        yerr=df_sum["cumulative_control_effort_std"],
        fmt="D-",
        capsize=4,
        lw=2.0,
        color="#9467bd",
        label="Cumulative Control Effort",
    )
    ax.set_title("Cumulative Muscle Control Effort vs. Commanded Speed", fontweight="bold")
    ax.set_xlabel("Commanded Velocity (m/s)")
    ax.set_ylabel("Cumulative Mean Squared Activation")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["effort_vs_speed"] = _save(os.path.join(out_dir, f"{prefix}_17_control_effort_vs_speed.png"))

    return saved
