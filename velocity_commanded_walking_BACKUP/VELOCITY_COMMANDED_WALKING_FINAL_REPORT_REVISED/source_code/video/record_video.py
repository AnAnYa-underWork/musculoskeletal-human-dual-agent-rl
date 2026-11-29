"""Batch MuJoCo video suite recorder covering all 13 required scenarios."""

import glob
import os
from typing import Any, Dict, List, Optional
import pandas as pd

from video.render_trial import render_walking_trial
from video.compare_videos import make_side_by_side_video


def record_all_required_videos(
    config: Dict[str, Any],
    ckpt_dir: str,
    out_dir: str = "results/videos",
    alt_checkpoint: Optional[str] = None,
    max_steps: int = 300,
) -> pd.DataFrame:
    """Record all required MuJoCo videos and save separate metadata CSV."""
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    best_ckpt = os.path.join(ckpt_dir, "best_model.pt")
    if not os.path.exists(best_ckpt):
        best_ckpt = os.path.join(ckpt_dir, "final_model.pt")

    step_ckpts = sorted(
        glob.glob(os.path.join(ckpt_dir, "step_*.pt")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[1]),
    )
    early_ckpt = step_ckpts[0] if step_ckpts else best_ckpt
    inter_ckpt = step_ckpts[len(step_ckpts) // 2] if len(step_ckpts) >= 2 else best_ckpt

    # 1. Initial model / environment rendering (resting tonic bias)
    rows.append(
        render_walking_trial(
            config, os.path.join(out_dir, "01_initial_model_environment.mp4"),
            checkpoint_path=None, command_velocity=0.0, max_steps=90, policy_mode="zero_idle",
        )
    )
    # 2. Untrained / randomly initialized policy
    rows.append(
        render_walking_trial(
            config, os.path.join(out_dir, "02_untrained_random_policy.mp4"),
            checkpoint_path=None, command_velocity=0.50, max_steps=max_steps, policy_mode="random",
        )
    )
    # 3. Early checkpoint
    rows.append(
        render_walking_trial(
            config, os.path.join(out_dir, "03_early_training_checkpoint.mp4"),
            checkpoint_path=early_ckpt, command_velocity=0.50, max_steps=max_steps,
        )
    )
    # 4. Intermediate checkpoint
    rows.append(
        render_walking_trial(
            config, os.path.join(out_dir, "04_intermediate_training_checkpoint.mp4"),
            checkpoint_path=inter_ckpt, command_velocity=0.50, max_steps=max_steps,
        )
    )
    # 5. Best trained checkpoint
    best_mp4 = os.path.join(out_dir, "05_best_trained_checkpoint.mp4")
    rows.append(
        render_walking_trial(
            config, best_mp4,
            checkpoint_path=best_ckpt, command_velocity=0.50, max_steps=max_steps,
        )
    )

    # 6-10. Walking across target velocities
    for idx, vel in enumerate([0.20, 0.30, 0.50, 0.70, 0.80], start=6):
        fname = f"{idx:02d}_walking_{vel:.2f}ms.mp4"
        rows.append(
            render_walking_trial(
                config, os.path.join(out_dir, fname),
                checkpoint_path=best_ckpt, command_velocity=vel, max_steps=max_steps,
            )
        )

    # 11. Velocity command changing during a walking trial
    rows.append(
        render_walking_trial(
            config, os.path.join(out_dir, "11_velocity_command_change.mp4"),
            checkpoint_path=best_ckpt,
            max_steps=max(max_steps, 400),
            schedule=[(0, 0.20), (100, 0.50), (200, 0.80), (300, 0.30)],
        )
    )

    # 12. Baseline vs changed hyperparameter policy (side-by-side)
    if alt_checkpoint and os.path.exists(alt_checkpoint):
        alt_mp4 = os.path.join(out_dir, "_tmp_alt_policy.mp4")
        alt_meta = render_walking_trial(
            config, alt_mp4, checkpoint_path=alt_checkpoint, command_velocity=0.50, max_steps=max_steps,
        )
        comp_mp4 = os.path.join(out_dir, "12_baseline_vs_hyperparam_side_by_side.mp4")
        make_side_by_side_video(best_mp4, alt_mp4, comp_mp4)
        rows.append({**alt_meta, "video_file": os.path.basename(comp_mp4), "video_path": os.path.abspath(comp_mp4), "policy_mode": "comparison_baseline_vs_alt"})
        if os.path.exists(alt_mp4):
            os.remove(alt_mp4)

    # 13. Comparison of early vs best trained checkpoints (side-by-side)
    comp_ckpt_mp4 = os.path.join(out_dir, "13_early_vs_best_checkpoint_comparison.mp4")
    make_side_by_side_video(
        os.path.join(out_dir, "03_early_training_checkpoint.mp4"),
        best_mp4,
        comp_ckpt_mp4,
    )
    rows.append({
        "video_file": os.path.basename(comp_ckpt_mp4),
        "video_path": os.path.abspath(comp_ckpt_mp4),
        "policy_mode": "comparison_early_vs_best",
        "checkpoint": f"{early_ckpt} vs {best_ckpt}",
        "command_velocity": "0.50",
        "frames_recorded": rows[4]["frames_recorded"],
        "steps_completed": rows[4]["steps_completed"],
        "duration_s": rows[4]["duration_s"],
        "mean_actual_vx": rows[4]["mean_actual_vx"],
        "vel_mae": rows[4]["vel_mae"],
        "distance_x_m": rows[4]["distance_x_m"],
        "total_reward": rows[4]["total_reward"],
        "terminated_early": rows[4]["terminated_early"],
        "termination_reason": rows[4]["termination_reason"],
    })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "video_metadata.csv"), index=False)
    return df
