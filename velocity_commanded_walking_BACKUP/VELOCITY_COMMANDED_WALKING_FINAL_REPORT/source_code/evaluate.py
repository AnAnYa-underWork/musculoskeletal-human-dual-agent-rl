"""Top-level CLI entry point for evaluating a trained walking checkpoint."""

import argparse
import os
import yaml

from evaluation import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Velocity-Commanded Walking Policy")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml", help="YAML config path")
    parser.add_argument("--out-dir", type=str, default="results/metrics/baseline", help="Output directory")
    parser.add_argument("--trials", type=int, default=5, help="Independent trials per velocity")
    parser.add_argument("--steps", type=int, default=500, help="Max steps per trial")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        config=cfg,
        out_dir=args.out_dir,
        trials_per_velocity=args.trials,
        max_steps=args.steps,
    )
    ov = res["overall_summary"]
    print("=" * 70)
    print(f"Evaluation Complete: {args.checkpoint}")
    print(f"  Mean Vel MAE:       {ov['vel_mae']['mean']:.4f} +/- {ov['vel_mae']['std']:.4f} m/s")
    print(f"  Mean Vel RMSE:      {ov['vel_rmse']['mean']:.4f} +/- {ov['vel_rmse']['std']:.4f} m/s")
    print(f"  Walking Success:    {ov['walking_success']['mean']*100:.1f}%")
    print(f"  Fall Rate:          {ov['fell']['mean']*100:.1f}%")
    print(f"  Mean Ep Duration:   {ov['episode_duration_s']['mean']:.2f} s")
    print(f"  Results saved to:   {os.path.abspath(args.out_dir)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
