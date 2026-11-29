"""End-to-end orchestrator: baseline training, priority experiments, evaluation, plots, videos, and PDF report."""

import argparse
import os
import yaml

from training.train import train_walking
from evaluation import evaluate_checkpoint
from experiments.run_experiments import run_experiments
from experiments.compare_experiments import compare_two_experiments
from visualization import (
    generate_training_plots,
    generate_velocity_plots,
    generate_gait_plots,
    generate_stability_plots,
)
from video.record_video import record_all_required_videos
from report import generate_pdf_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Velocity-Commanded Walking RL pipeline")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--baseline-steps", type=int, default=120000)
    parser.add_argument("--all-experiments", action="store_true")
    parser.add_argument("--eval-trials", type=int, default=5)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # 1. Baseline training
    base_cfg["experiment_name"] = "baseline"
    base_cfg["training"]["total_timesteps"] = args.baseline_steps
    if args.baseline_steps < 180000 and base_cfg.get("curriculum", {}).get("enabled", False):
        scale = args.baseline_steps / 200000.0
        for st in base_cfg["curriculum"]["stages"]:
            st["min_steps"] = max(4000, int(st["min_steps"] * scale))
            st["max_steps"] = max(8000, int(st["max_steps"] * scale))
        base_cfg["training"]["save_freq_steps"] = max(15000, args.baseline_steps // 4)

    print("=== STEP 1: BASELINE TRAINING ===", flush=True)
    base_sum = train_walking(base_cfg)
    best_ckpt = base_sum["checkpoints"]["best"]
    if not os.path.exists(best_ckpt):
        best_ckpt = base_sum["checkpoints"]["final"]

    # 2. Baseline evaluation across all commanded speeds
    print("=== STEP 2: BASELINE EVALUATION ===", flush=True)
    eval_dir = "results/metrics/baseline"
    evaluate_checkpoint(
        checkpoint_path=best_ckpt,
        config=base_cfg,
        out_dir=eval_dir,
        trials_per_velocity=args.eval_trials,
        max_steps=500,
        run_command_change_trial=True,
    )

    # 3. Training + evaluation visualizations
    print("=== STEP 3: GENERATING BASELINE GRAPHS ===", flush=True)
    graph_dir = "results/graphs/baseline"
    generate_training_plots(base_sum["log_dir"], graph_dir, prefix="baseline")
    generate_velocity_plots(eval_dir, graph_dir, prefix="baseline")
    generate_gait_plots(eval_dir, graph_dir, prefix="baseline")
    generate_stability_plots(eval_dir, graph_dir, prefix="baseline")

    # 4. Controlled Hyperparameter Experiments
    print("=== STEP 4: RUNNING HYPERPARAMETER EXPERIMENTS ===", flush=True)
    df_exp = run_experiments(
        base_config_path=args.config,
        mode=args.mode,
        priority_only=not args.all_experiments,
        eval_trials=3,
        eval_steps=400,
    )

    # 5. Parameter Comparison & Videos
    alt_exp = "expG_high_vel_weight" if os.path.exists("checkpoints/expG_high_vel_weight/best_model.pt") else None
    if alt_exp is None and len(df_exp) > 1:
        completed = df_exp[(df_exp["status"] == "COMPLETED") & (df_exp["experiment_name"] != "baseline")]
        if len(completed) > 0:
            alt_exp = str(completed.iloc[0]["experiment_name"])

    alt_ckpt = os.path.join("checkpoints", alt_exp, "best_model.pt") if alt_exp else None
    print("=== STEP 5: RECORDING MUJOCO VIDEOS ===", flush=True)
    record_all_required_videos(
        config=base_cfg,
        ckpt_dir="checkpoints/baseline",
        out_dir="results/videos",
        alt_checkpoint=alt_ckpt,
        max_steps=300,
    )

    if alt_exp:
        print(f"=== STEP 6: PARAMETER COMPARISON (baseline vs {alt_exp}) ===", flush=True)
        compare_two_experiments("baseline", alt_exp, out_dir="results/comparisons", record_video=True)

    # 7. Generate Final PDF Report
    print("=== STEP 7: GENERATING FINAL PDF REPORT ===", flush=True)
    pdf_path = generate_pdf_report()
    print(f"[SUCCESS] Full pipeline finished. Report: {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
