"""Automated sequential experiment runner for controlled hyperparameter studies."""

import argparse
import json
import os
import traceback
from typing import Any, Dict, List
import pandas as pd
import yaml

from training.train import train_walking
from evaluation import evaluate_checkpoint
from visualization import generate_training_plots, generate_hyperparameter_plots
from experiments.experiment_registry import build_experiment_specs, write_experiment_yaml_files


def run_experiments(
    base_config_path: str = "configs/baseline.yaml",
    mode: str = "quick",
    priority_only: bool = True,
    eval_trials: int = 3,
    eval_steps: int = 400,
) -> pd.DataFrame:
    with open(base_config_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    write_experiment_yaml_files(base_cfg)
    specs = build_experiment_specs(base_cfg, mode=mode, priority_only=priority_only)

    results_rows: List[Dict[str, Any]] = []
    exp_log_dirs: Dict[str, str] = {}

    for idx, cfg in enumerate(specs, start=1):
        exp_name = cfg["experiment_name"]
        print("=" * 72, flush=True)
        print(f"[EXP {idx}/{len(specs)}] Running {exp_name} ({cfg.get('experiment_description', '')})", flush=True)
        print("=" * 72, flush=True)

        row: Dict[str, Any] = {
            "experiment_name": exp_name,
            "experiment_group": cfg.get("experiment_group", ""),
            "description": cfg.get("experiment_description", ""),
            "mode": mode,
            "seed": cfg["seed"],
            "learning_rate": cfg["ppo"]["learning_rate"],
            "ent_coef": cfg["ppo"]["ent_coef"],
            "gamma": cfg["ppo"]["gamma"],
            "gae_lambda": cfg["ppo"]["gae_lambda"],
            "clip_range": cfg["ppo"]["clip_range"],
            "hidden_sizes": str(cfg["ppo"]["hidden_sizes"]),
            "w_velocity": cfg["reward"]["w_velocity"],
            "w_stability": cfg["reward"]["w_stability"],
            "w_effort": cfg["reward"]["w_effort"],
            "status": "FAILED",
        }

        try:
            summary = train_walking(cfg)
            exp_log_dirs[exp_name] = summary["log_dir"]

            best_ckpt = summary["checkpoints"]["best"]
            if not os.path.exists(best_ckpt):
                best_ckpt = summary["checkpoints"]["final"]

            eval_out = os.path.join("results/metrics", exp_name)
            eval_vels = (
                [cfg["command"]["fixed_velocity"]]
                if cfg["command"]["mode"] == "fixed"
                else list(cfg.get("evaluation", {}).get("test_velocities", [0.20, 0.30, 0.50, 0.70, 0.80]))
            )
            eval_res = evaluate_checkpoint(
                checkpoint_path=best_ckpt,
                config=cfg,
                out_dir=eval_out,
                velocities=eval_vels,
                trials_per_velocity=eval_trials,
                max_steps=eval_steps,
                run_command_change_trial=False,
            )
            ov = eval_res["overall_summary"]

            generate_training_plots(summary["log_dir"], os.path.join("results/graphs", exp_name), prefix=exp_name)

            row.update({
                "status": "COMPLETED",
                "steps_completed": summary["global_steps_completed"],
                "wall_time_sec": summary["wall_time_sec"],
                "mean_fps": summary["mean_fps"],
                "best_mean_reward": summary["best_mean_reward"],
                "final_mean_reward": summary["final_mean_reward"],
                "eval_vel_mae_mean": ov["vel_mae"]["mean"],
                "eval_vel_mae_std": ov["vel_mae"]["std"],
                "eval_vel_rmse_mean": ov["vel_rmse"]["mean"],
                "eval_walking_success_pct": ov["walking_success"]["mean"] * 100.0,
                "eval_fall_rate_pct": ov["fell"]["mean"] * 100.0,
                "eval_ep_duration_mean": ov["episode_duration_s"]["mean"],
                "eval_mean_muscle_act": ov["mean_muscle_act"]["mean"],
                "eval_control_effort": ov["cumulative_control_effort"]["mean"],
            })
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

        results_rows.append(row)
        # Save incrementally after every run
        os.makedirs("results/tables", exist_ok=True)
        df = pd.DataFrame(results_rows)
        df.to_csv("results/tables/experiment_comparison.csv", index=False)

    completed_df = df[df["status"] == "COMPLETED"]
    if len(completed_df) > 0:
        generate_hyperparameter_plots("results/tables/experiment_comparison.csv", exp_log_dirs, "results/graphs")

    with open("results/tables/experiment_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results_rows, f, indent=2)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Hyperparameter Experiments")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--all-experiments", action="store_true", help="Include C/D/E/F in addition to priority A/B/G/H")
    parser.add_argument("--eval-trials", type=int, default=3)
    parser.add_argument("--eval-steps", type=int, default=400)
    args = parser.parse_args()

    run_experiments(
        base_config_path=args.config,
        mode=args.mode,
        priority_only=not args.all_experiments,
        eval_trials=args.eval_trials,
        eval_steps=args.eval_steps,
    )
