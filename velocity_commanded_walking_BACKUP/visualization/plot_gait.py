"""Joint kinematics, foot contact patterns, muscle activations, and gait-cycle plots."""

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


def _pick_representative_seg(npz) -> str:
    segs = sorted({k.split("__")[0] for k in npz.files})
    for preferred in ["v_0.50", "v_0.30", "v_0.20"]:
        if preferred in segs:
            return preferred
    return segs[0]


def generate_gait_plots(eval_dir: str, out_dir: str, prefix: str = "eval") -> Dict[str, str]:
    """Generate hip/knee/ankle angle, foot contact, muscle activation, and gait-cycle plots."""
    os.makedirs(out_dir, exist_ok=True)
    npz = np.load(os.path.join(eval_dir, "sample_trajectories.npz"))
    seg = _pick_representative_seg(npz)
    t = npz[f"{seg}__sim_time"]
    saved: Dict[str, str] = {}

    # 5. Hip joint angles over time
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(t, np.degrees(npz[f"{seg}__hip_r"]), lw=1.9, label="Right Hip Flexion")
    ax.plot(t, np.degrees(npz[f"{seg}__hip_l"]), lw=1.9, linestyle="--", label="Left Hip Flexion")
    ax.set_title(f"Hip Flexion Angles Over Time ({seg})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["hip_angles"] = _save(os.path.join(out_dir, f"{prefix}_05_hip_angles.png"))

    # 6. Knee joint angles over time
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(t, np.degrees(npz[f"{seg}__knee_r"]), lw=1.9, label="Right Knee Flexion")
    ax.plot(t, np.degrees(npz[f"{seg}__knee_l"]), lw=1.9, linestyle="--", label="Left Knee Flexion")
    ax.set_title(f"Knee Flexion Angles Over Time ({seg})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["knee_angles"] = _save(os.path.join(out_dir, f"{prefix}_06_knee_angles.png"))

    # 7. Ankle joint angles over time
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(t, np.degrees(npz[f"{seg}__ankle_r"]), lw=1.9, label="Right Ankle Dorsiflexion")
    ax.plot(t, np.degrees(npz[f"{seg}__ankle_l"]), lw=1.9, linestyle="--", label="Left Ankle Dorsiflexion")
    ax.set_title(f"Ankle Angles Over Time ({seg})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["ankle_angles"] = _save(os.path.join(out_dir, f"{prefix}_07_ankle_angles.png"))

    # 8. Left and right foot contact patterns
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
    ax1.fill_between(t, 0, npz[f"{seg}__r_contact"], color="#1f77b4", alpha=0.45, step="mid", label="Right Foot Contact")
    ax1.fill_between(t, 0, -npz[f"{seg}__l_contact"], color="#ff7f0e", alpha=0.45, step="mid", label="Left Foot Contact (neg)")
    ax1.set_yticks([-1, 0, 1])
    ax1.set_yticklabels(["Left On", "Swing", "Right On"])
    ax1.set_title(f"Left & Right Foot Contact Patterns ({seg})", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.4)

    ax2.plot(t, npz[f"{seg}__r_force"], lw=1.6, label="Right Ground Reaction Force (N)")
    ax2.plot(t, npz[f"{seg}__l_force"], lw=1.6, linestyle="--", label="Left Ground Reaction Force (N)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normal Force (N)")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.4)
    saved["foot_contacts"] = _save(os.path.join(out_dir, f"{prefix}_08_foot_contact_patterns.png"))

    # 12. Muscle activation profiles
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(t, npz[f"{seg}__mean_muscle_act"], lw=2.0, label="Mean Excitation (578 muscles)")
    ax.plot(t, npz[f"{seg}__leg_muscle_act"], lw=2.0, label="Leg Muscles Mean (100 muscles)")
    ax.plot(t, npz[f"{seg}__max_muscle_act"], lw=1.4, alpha=0.75, label="Peak Single Muscle Excitation")
    ax.set_title(f"Muscle Activation Profiles Over Time ({seg})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Activation [0, 1]")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.4)
    ax.legend()
    saved["muscle_activations"] = _save(os.path.join(out_dir, f"{prefix}_12_muscle_activations.png"))

    # 18. Gait-cycle normalized joint angle plots
    r_con = npz[f"{seg}__r_contact"] > 0.5
    strikes = np.where((~r_con[:-1]) & r_con[1:])[0] + 1 if len(r_con) > 1 else np.array([], dtype=int)
    grid = np.linspace(0.0, 100.0, 101)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharex=True)
    joints = [("hip_r", "Hip Flexion"), ("knee_r", "Knee Flexion"), ("ankle_r", "Ankle Angle")]

    valid_cycles = [
        (strikes[i], strikes[i + 1])
        for i in range(len(strikes) - 1)
        if strikes[i + 1] - strikes[i] >= 15
    ]
    for ax, (jkey, title) in zip(axes, joints):
        vals = np.degrees(npz[f"{seg}__{jkey}"])
        if valid_cycles:
            interp_cycles = []
            for s0, s1 in valid_cycles:
                seg_v = vals[s0 : s1 + 1]
                x_old = np.linspace(0.0, 100.0, len(seg_v))
                interp_cycles.append(np.interp(grid, x_old, seg_v))
            arr = np.vstack(interp_cycles)
            mean_c = np.mean(arr, axis=0)
            std_c = np.std(arr, axis=0)
            ax.plot(grid, mean_c, lw=2.2, color="#1f77b4", label=f"Mean ({len(valid_cycles)} cycles)")
            ax.fill_between(grid, mean_c - std_c, mean_c + std_c, color="#1f77b4", alpha=0.2)
        else:
            # Fallback: normalize full trial window 0-100% if fewer than 2 right heel strikes occurred
            x_old = np.linspace(0.0, 100.0, len(vals)) if len(vals) > 1 else np.array([0.0])
            curve = np.interp(grid, x_old, vals) if len(vals) > 1 else np.zeros_like(grid)
            ax.plot(grid, curve, lw=2.0, color="#ff7f0e", label="Normalized Trial (no full cycle)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Gait Cycle (%)")
        ax.set_ylabel("Angle (deg)")
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle(f"Gait-Cycle Normalized Joint Angles ({seg})", fontweight="bold")
    saved["gait_cycle_joints"] = _save(os.path.join(out_dir, f"{prefix}_18_gait_cycle_joints.png"))

    return saved
