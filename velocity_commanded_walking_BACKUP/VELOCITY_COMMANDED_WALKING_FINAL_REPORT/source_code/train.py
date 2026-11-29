"""Top-level CLI entry point for training Velocity-Commanded Walking PPO."""

import argparse
import copy
import yaml

from training.train import train_walking


MODE_TIMESTEPS = {
    "smoke": 8192,
    "quick": 80000,
    "full": 250000,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Velocity-Commanded Walking RL Policy")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml", help="YAML config path")
    parser.add_argument("--mode", type=str, default="quick", choices=["smoke", "quick", "full"], help="Training mode")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--num-envs", type=int, default=None, help="Override parallel worker count")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--name", type=str, default=None, help="Override experiment name")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cfg["training"]["total_timesteps"] = args.timesteps if args.timesteps is not None else MODE_TIMESTEPS[args.mode]
    if args.num_envs is not None:
        cfg["training"]["num_envs"] = args.num_envs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name is not None:
        cfg["experiment_name"] = args.name

    # Scale curriculum stage step budgets proportionally in smoke/quick modes
    total_ts = int(cfg["training"]["total_timesteps"])
    if args.mode == "smoke":
        cfg["curriculum"]["enabled"] = False
        cfg["ppo"]["n_steps"] = 256
        cfg["training"]["save_freq_steps"] = 4096
    elif total_ts < 180000 and cfg.get("curriculum", {}).get("enabled", False):
        scale = total_ts / 200000.0
        for st in cfg["curriculum"]["stages"]:
            st["min_steps"] = max(4096, int(st["min_steps"] * scale))
            st["max_steps"] = max(8192, int(st["max_steps"] * scale))
        cfg["training"]["save_freq_steps"] = max(10000, total_ts // 4)

    summary = train_walking(cfg, resume_path=args.resume)
    print(f"[DONE] Summary saved to {summary['log_dir']}/training_summary.json")


if __name__ == "__main__":
    main()
