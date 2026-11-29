"""Stability and reward component comparison plots."""

import os
from typing import Dict
import numpy as np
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


def generate_stability_plots(eval_dir: str, out_dir: str, prefix: str = "eval") -> Dict[str, str]:
    """Generate trunk roll/pitch, pelvis height, lateral drift, and reward breakdown plots."""
    os.makedirs(out_dir, exist_ok=True)
    npz = np.load(os.path.join(eval_dir, "sample_trajectories.npz"))
    segs = sorted({k.split("__")[0] for k in npz.files})
    rep = "v_0.50" if "v_0.50" in segs else segs[0]
    t = npz[f"{rep}__sim_time"]
    saved: Dict[str, str] = {}

    # 9. Trunk roll and pitch over time
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.plot(t, np.degrees(npz[f"{rep}__pelvis_tilt"]), lw=2.0, label="Pitch (pelvis_tilt)")
    ax.plot(t, np.degrees(npz[f"{rep}__pelvis_roll"]), lw=2.0, label="Roll (pelvis_list)")
    ax.plot(t, np.degrees(npz[f"{rep}__pelvis_yaw"]), lw=1.4, linestyle="--", label="Yaw (pelvis_rotation)")
    ax.set_title(f"Trunk / Pelvis Orientation Over Time ({rep})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["trunk_orientation"] = _save(os.path.join(out_dir, f"{prefix}_09_trunk_roll_pitch.png"))

    # 10. Pelvis height over time across speeds
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for seg in segs:
        ax.plot(npz[f"{seg}__sim_time"], npz[f"{seg}__pelvis_z"], lw=1.7, label=seg)
    ax.axhline(0.92, color="black", linestyle=":", lw=1.2, label="Target Height (0.92 m)")
    ax.set_title("Pelvis Height Over Time Across Commanded Velocities", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pelvis Z (m)")
    ax.grid(True, alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5)
    saved["pelvis_height"] = _save(os.path.join(out_dir, f"{prefix}_10_pelvis_height.png"))

    # 11. Pelvis lateral displacement
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for seg in segs:
        ax.plot(npz[f"{seg}__sim_time"], npz[f"{seg}__pelvis_y"] * 100.0, lw=1.7, label=seg)
    ax.set_title("Pelvis Lateral Displacement Over Time", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lateral Displacement (cm)")
    ax.grid(True, alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5)
    saved["pelvis_lateral"] = _save(os.path.join(out_dir, f"{prefix}_11_pelvis_lateral_drift.png"))

    # 13. Reward component comparison across commanded velocities
    comp_names = ["R_velocity", "R_posture", "R_gait", "R_stability", "C_effort", "C_fall"]
    vel_segs = [s for s in segs if s.startswith("v_")]
    if vel_segs:
        x = np.arange(len(vel_segs))
        width = 0.13
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for idx, cname in enumerate(comp_names):
            means = [float(np.mean(npz[f"{s}__{cname}"])) for s in vel_segs]
            ax.bar(x + (idx - 2.5) * width, means, width=width, label=cname)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("v_", "") + " m/s" for s in vel_segs])
        ax.set_title("Mean Reward Component Breakdown Across Velocity Commands", fontweight="bold")
        ax.set_xlabel("Commanded Velocity")
        ax.set_ylabel("Mean Unweighted Term Value")
        ax.grid(True, axis="y", alpha=0.4)
        ax.legend(ncol=3, fontsize=9)
        saved["reward_comparison"] = _save(os.path.join(out_dir, f"{prefix}_13_reward_component_comparison.png"))

    return saved
