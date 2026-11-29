"""Experiment registry defining Experiments A-H in quick and full modes."""

import copy
import os
from typing import Any, Dict, List
import yaml


def build_experiment_specs(base_config: Dict[str, Any], mode: str = "quick", priority_only: bool = False) -> List[Dict[str, Any]]:
    """Build reproducible YAML experiment configurations with identical env & seed per comparison."""
    specs: List[Dict[str, Any]] = []
    timesteps = 40000 if mode == "quick" else 150000
    seed = int(base_config.get("seed", 42))

    def _clone(name: str, group: str, desc: str) -> Dict[str, Any]:
        c = copy.deepcopy(base_config)
        c["experiment_name"] = name
        c["seed"] = seed
        c["training"]["total_timesteps"] = timesteps
        c["training"]["save_freq_steps"] = max(10000, timesteps // 4)
        c["experiment_group"] = group
        c["experiment_description"] = desc
        if mode == "quick" and c.get("curriculum", {}).get("enabled", False):
            scale = timesteps / 200000.0
            for st in c["curriculum"]["stages"]:
                st["min_steps"] = max(3000, int(st["min_steps"] * scale))
                st["max_steps"] = max(6000, int(st["max_steps"] * scale))
        return c

    # Baseline (Priority)
    specs.append(_clone("baseline", "Baseline", "Baseline PPO configuration (lr=3e-4, ent=0.01, 256x256)"))

    # Experiment A — Learning Rate (Priority)
    for lr in [0.0001, 0.0003, 0.0005]:
        if abs(lr - float(base_config["ppo"]["learning_rate"])) < 1e-8:
            continue
        c = _clone(f"expA_lr_{lr:.4f}", "A_LearningRate", f"Learning rate = {lr}")
        c["ppo"]["learning_rate"] = lr
        specs.append(c)

    # Experiment B — Entropy Coefficient (Priority)
    for ent in [0.001, 0.01, 0.03]:
        if abs(ent - float(base_config["ppo"]["ent_coef"])) < 1e-8:
            continue
        c = _clone(f"expB_ent_{ent:.3f}", "B_EntropyCoef", f"Entropy coef = {ent}")
        c["ppo"]["ent_coef"] = ent
        specs.append(c)

    # Experiment G — Reward Weights (Priority)
    c_vel = _clone("expG_high_vel_weight", "G_RewardWeights", "Increased velocity tracking weight (w_velocity=4.0)")
    c_vel["reward"]["w_velocity"] = 4.0
    specs.append(c_vel)

    c_stab = _clone("expG_high_stability_weight", "G_RewardWeights", "Increased stability weight (w_stability=2.0)")
    c_stab["reward"]["w_stability"] = 2.0
    specs.append(c_stab)

    c_eff = _clone("expG_high_effort_penalty", "G_RewardWeights", "Increased effort penalty (w_effort=0.40)")
    c_eff["reward"]["w_effort"] = 0.40
    specs.append(c_eff)

    # Experiment H — Command Velocity (Fixed speed specialization checks, Priority)
    for v_cmd in [0.20, 0.50, 0.80] if priority_only else [0.20, 0.30, 0.50, 0.70, 0.80]:
        c_v = _clone(f"expH_cmd_{v_cmd:.2f}", "H_CommandVelocity", f"Fixed target velocity = {v_cmd:.2f} m/s")
        c_v["command"]["mode"] = "fixed"
        c_v["command"]["fixed_velocity"] = v_cmd
        c_v["command"]["min_velocity"] = v_cmd
        c_v["command"]["max_velocity"] = v_cmd
        c_v["curriculum"]["enabled"] = False
        specs.append(c_v)

    if not priority_only:
        # Experiment C — Discount Factor
        for gamma in [0.95, 0.995]:
            c = _clone(f"expC_gamma_{gamma:.3f}", "C_DiscountFactor", f"Discount factor gamma = {gamma}")
            c["ppo"]["gamma"] = gamma
            specs.append(c)

        # Experiment D — GAE Lambda
        for lam in [0.90, 0.97]:
            c = _clone(f"expD_gae_{lam:.2f}", "D_GAELambda", f"GAE lambda = {lam}")
            c["ppo"]["gae_lambda"] = lam
            specs.append(c)

        # Experiment E — PPO Clipping
        for clip in [0.10, 0.30]:
            c = _clone(f"expE_clip_{clip:.2f}", "E_PPOClip", f"PPO clip range = {clip}")
            c["ppo"]["clip_range"] = clip
            specs.append(c)

        # Experiment F — Network Architecture
        for arch_name, hs in [("128x128", [128, 128]), ("512x512", [512, 512])]:
            c = _clone(f"expF_arch_{arch_name}", "F_NetworkArch", f"Actor-Critic hidden sizes = {hs}")
            c["ppo"]["hidden_sizes"] = hs
            specs.append(c)

    return specs


def write_experiment_yaml_files(base_config: Dict[str, Any], out_dir: str = "configs/experiment_configs") -> None:
    os.makedirs(out_dir, exist_ok=True)
    specs = build_experiment_specs(base_config, mode="quick", priority_only=False)
    for spec in specs:
        p = os.path.join(out_dir, f"{spec['experiment_name']}.yaml")
        with open(p, "w", encoding="utf-8") as f:
            yaml.safe_dump(spec, f, sort_keys=False)

    # Also write top-level sweep reference files requested in project layout
    for fname, grp in [
        ("configs/learning_rate.yaml", "A_LearningRate"),
        ("configs/entropy.yaml", "B_EntropyCoef"),
        ("configs/reward_variations.yaml", "G_RewardWeights"),
    ]:
        grp_specs = [s for s in specs if s.get("experiment_group") == grp]
        with open(fname, "w", encoding="utf-8") as f:
            yaml.safe_dump({"group": grp, "experiments": grp_specs}, f, sort_keys=False)
