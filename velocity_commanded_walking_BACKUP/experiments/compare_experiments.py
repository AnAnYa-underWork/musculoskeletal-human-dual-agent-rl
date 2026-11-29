"""Compare two experiment configurations across metrics, learning curves, and video."""

import json
import os
from typing import Any, Dict
import pandas as pd
import yaml

from video.render_trial import render_walking_trial
from video.compare_videos import make_side_by_side_video


def compare_two_experiments(
    exp_a_name: str,
    exp_b_name: str,
    out_dir: str = "results/comparisons",
    record_video: bool = True,
) -> Dict[str, Any]:
    """Compare two completed experiments objectively across metrics and video."""
    os.makedirs(out_dir, exist_ok=True)
    sum_a_path = os.path.join("logs", exp_a_name, "training_summary.json")
    sum_b_path = os.path.join("logs", exp_b_name, "training_summary.json")
    eval_a_path = os.path.join("results/metrics", exp_a_name, "eval_results.json")
    eval_b_path = os.path.join("results/metrics", exp_b_name, "eval_results.json")

    with open(sum_a_path, "r", encoding="utf-8") as f:
        sa = json.load(f)
    with open(sum_b_path, "r", encoding="utf-8") as f:
        sb = json.load(f)
    with open(eval_a_path, "r", encoding="utf-8") as f:
        ea = json.load(f)
    with open(eval_b_path, "r", encoding="utf-8") as f:
        eb = json.load(f)

    ova = ea["overall_summary"]
    ovb = eb["overall_summary"]

    rows = [
        {"metric": "Training Final Mean Reward", exp_a_name: sa["final_mean_reward"], exp_b_name: sb["final_mean_reward"]},
        {"metric": "Training Best Mean Reward", exp_a_name: sa["best_mean_reward"], exp_b_name: sb["best_mean_reward"]},
        {"metric": "Training Wall Time (s)", exp_a_name: sa["wall_time_sec"], exp_b_name: sb["wall_time_sec"]},
        {"metric": "Eval Velocity MAE (m/s)", exp_a_name: ova["vel_mae"]["mean"], exp_b_name: ovb["vel_mae"]["mean"]},
        {"metric": "Eval Velocity RMSE (m/s)", exp_a_name: ova["vel_rmse"]["mean"], exp_b_name: ovb["vel_rmse"]["mean"]},
        {"metric": "Walking Success Rate (%)", exp_a_name: ova["walking_success"]["mean"] * 100.0, exp_b_name: ovb["walking_success"]["mean"] * 100.0},
        {"metric": "Fall Rate (%)", exp_a_name: ova["fell"]["mean"] * 100.0, exp_b_name: ovb["fell"]["mean"] * 100.0},
        {"metric": "Mean Episode Duration (s)", exp_a_name: ova["episode_duration_s"]["mean"], exp_b_name: ovb["episode_duration_s"]["mean"]},
        {"metric": "Pelvis Height Std (m)", exp_a_name: ova["pelvis_height_std"]["mean"], exp_b_name: ovb["pelvis_height_std"]["mean"]},
        {"metric": "Mean Muscle Activation", exp_a_name: ova["mean_muscle_act"]["mean"], exp_b_name: ovb["mean_muscle_act"]["mean"]},
        {"metric": "Cumulative Control Effort", exp_a_name: ova["cumulative_control_effort"]["mean"], exp_b_name: ovb["cumulative_control_effort"]["mean"]},
    ]
    df = pd.DataFrame(rows)
    df["delta_B_minus_A"] = df[exp_b_name] - df[exp_a_name]
    csv_path = os.path.join(out_dir, f"compare_{exp_a_name}_vs_{exp_b_name}.csv")
    df.to_csv(csv_path, index=False)

    comp_video = None
    if record_video:
        with open(os.path.join("logs", exp_a_name, "resolved_config.yaml"), "r", encoding="utf-8") as f:
            cfg_a = yaml.safe_load(f)
        with open(os.path.join("logs", exp_b_name, "resolved_config.yaml"), "r", encoding="utf-8") as f:
            cfg_b = yaml.safe_load(f)
        va = os.path.join(out_dir, f"_tmp_{exp_a_name}.mp4")
        vb = os.path.join(out_dir, f"_tmp_{exp_b_name}.mp4")
        render_walking_trial(cfg_a, va, checkpoint_path=sa["checkpoints"]["best"], command_velocity=0.50, max_steps=300)
        render_walking_trial(cfg_b, vb, checkpoint_path=sb["checkpoints"]["best"], command_velocity=0.50, max_steps=300)
        comp_video = os.path.join(out_dir, f"compare_{exp_a_name}_vs_{exp_b_name}.mp4")
        make_side_by_side_video(va, vb, comp_video)
        for tmp in (va, vb):
            if os.path.exists(tmp):
                os.remove(tmp)

    summary_dict = {
        "exp_a": exp_a_name,
        "exp_b": exp_b_name,
        "comparison_csv": os.path.abspath(csv_path),
        "comparison_video": os.path.abspath(comp_video) if comp_video else None,
        "rows": rows,
    }
    with open(os.path.join(out_dir, f"compare_{exp_a_name}_vs_{exp_b_name}.json"), "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)
    return summary_dict
