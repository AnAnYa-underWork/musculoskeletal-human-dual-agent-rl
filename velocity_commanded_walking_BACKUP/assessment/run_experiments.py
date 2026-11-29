"""Run controlled assessment experiments one at a time, preserving each first."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

import yaml

from assessment.evidence import finalize_experiment, prepare_experiment
from training.train import train_walking


EXPERIMENTS = {
    "baseline": (3e-4, 0.01),
    "experiment_a": (1e-4, 0.01),
    "experiment_b": (3e-4, 0.001),
}


def build_config(base: Dict[str, Any], name: str, steps: int, seed: int) -> Dict[str, Any]:
    lr, ent = EXPERIMENTS[name]
    cfg = copy.deepcopy(base)
    cfg["experiment_name"] = name
    cfg["seed"] = seed
    cfg["device"] = "auto"  # Resolves to CPU in the verified local environment.
    cfg["ppo"]["learning_rate"] = lr
    cfg["ppo"]["ent_coef"] = ent
    cfg["training"]["total_timesteps"] = steps
    cfg["training"]["save_freq_steps"] = max(1024, steps // 4)
    # Match the prior 16,384-step diagnostic's rollout cadence and avoid a
    # curriculum transition confound in this short controlled comparison.
    cfg["ppo"]["n_steps"] = 256
    cfg["training"]["num_envs"] = 4
    cfg["training"]["vec_env_type"] = "dummy"
    cfg["curriculum"]["enabled"] = False
    cfg["environment"]["capture_training_failure"] = True
    return cfg


def _same_except_name(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    a, b = copy.deepcopy(left), copy.deepcopy(right)
    a.pop("experiment_name", None); b.pop("experiment_name", None)
    a.pop("assessment", None); b.pop("assessment", None)
    a.get("environment", {}).pop("capture_training_failure", None)
    b.get("environment", {}).pop("capture_training_failure", None)
    return a == b


def reuse_diagnostic_if_compatible(config: Dict[str, Any], experiment_dir: Path) -> bool:
    """Import the diagnostic for B only when its resolved config exactly matches."""
    source = Path("logs/_diag_learn/resolved_config.yaml")
    source_ckpts = Path("checkpoints/_diag_learn")
    if not source.exists() or not source_ckpts.exists():
        return False
    with source.open("r", encoding="utf-8") as f:
        prior = yaml.safe_load(f)
    if not _same_except_name(config, prior):
        return False
    summary = Path("logs/_diag_learn/training_summary.json")
    if not summary.exists():
        return False
    with summary.open("r", encoding="utf-8") as f:
        prior_summary = json.load(f)
    if int(prior_summary.get("global_steps_completed", -1)) != int(config["training"]["total_timesteps"]):
        return False
    (experiment_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "logs").mkdir(parents=True, exist_ok=True)
    for p in source_ckpts.glob("*.pt"):
        shutil.copy2(p, experiment_dir / "checkpoints" / p.name)
    for p in Path("logs/_diag_learn").iterdir():
        if p.is_file():
            shutil.copy2(p, experiment_dir / "logs" / p.name)
    prior_summary["experiment_name"] = config["experiment_name"]
    prior_summary["provenance"] = "copied from logs/_diag_learn; originals preserved"
    with (experiment_dir / "logs" / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(prior_summary, f, indent=2)
    return True


def run_one(base: Dict[str, Any], name: str, out_root: Path,
            steps: int, seed: int) -> Dict[str, Any]:
    config = build_config(base, name, steps, seed)
    experiment_dir = out_root / name
    if experiment_dir.exists() and any(experiment_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing evidence: {experiment_dir}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    initial_path, _ = prepare_experiment(config, str(experiment_dir))

    reused = name == "experiment_b" and reuse_diagnostic_if_compatible(config, experiment_dir)
    if reused:
        # The existing diagnostic predates evidence capture. Render its preserved
        # checkpoints and keep its source CSV/checkpoints untouched.
        initial_video_meta = experiment_dir / "videos" / "initial_policy.json"
        meta = json.loads(initial_video_meta.read_text(encoding="utf-8"))
        meta["checkpoint_provenance"] = (
            "Reinitialized from the diagnostic's recorded config and seed; the original run did not save its startup checkpoint."
        )
        initial_video_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with (experiment_dir / "logs" / "training_summary.json").open("r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        try:
            summary = train_walking(config, output_dir=str(experiment_dir))
            summary["status"] = "complete"
        except Exception as exc:
            summary_path = experiment_dir / "logs" / "training_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            summary["status"] = "incomplete"
            summary["error"] = f"{type(exc).__name__}: {exc}"
            finalize_experiment(config, str(experiment_dir), summary, reused_diagnostic=False)
            raise

    result = finalize_experiment(config, str(experiment_dir), summary, reused_diagnostic=reused)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), required=True,
                        help="Runs in this order; each folder is finalized before the next starts")
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", default="assessment_results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    for name in args.experiments:
        print(f"[ASSESSMENT] starting {name}; evidence will be finalized before the next run", flush=True)
        result = run_one(base, name, out_root, args.steps, args.seed)
        results.append(result)
        print(f"[ASSESSMENT] completed evidence for {name}", flush=True)
    with (out_root / "comparison_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
