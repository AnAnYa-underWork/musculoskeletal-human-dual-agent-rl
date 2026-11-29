"""Evaluation pipeline across velocity commands and dynamic command transitions."""

import copy
import json
import os
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from agent import PPOAgent
from environment import MSHumanWalkingEnv
from evaluation.metrics import compute_trial_metrics, aggregate_trial_metrics


def run_single_trial(
    env: MSHumanWalkingEnv,
    agent: Optional[PPOAgent],
    seed: int,
    command_velocity: Optional[float] = None,
    max_steps: int = 500,
    policy_mode: str = "trained",
) -> Dict[str, Any]:
    """Run one deterministic evaluation rollout and return time-series + trial metrics."""
    obs, _ = env.reset(
        seed=seed,
        options={"command_velocity": command_velocity} if command_velocity is not None else None,
    )

    records: Dict[str, List[float]] = {
        "step": [],
        "sim_time": [],
        "command_velocity": [],
        "actual_vx": [],
        "actual_vy": [],
        "actual_vz": [],
        "pelvis_x": [],
        "pelvis_y": [],
        "pelvis_z": [],
        "pelvis_tilt": [],
        "pelvis_roll": [],
        "pelvis_yaw": [],
        "hip_r": [],
        "knee_r": [],
        "ankle_r": [],
        "hip_l": [],
        "knee_l": [],
        "ankle_l": [],
        "r_contact": [],
        "l_contact": [],
        "r_force": [],
        "l_force": [],
        "r_foot_x": [],
        "l_foot_x": [],
        "mean_muscle_act": [],
        "max_muscle_act": [],
        "leg_muscle_act": [],
        "control_effort": [],
        "reward": [],
        "R_velocity": [],
        "R_posture": [],
        "R_gait": [],
        "R_stability": [],
        "C_effort": [],
        "C_fall": [],
    }

    terminated = False
    term_reason = "time_limit"
    rng = np.random.default_rng(seed + 999)

    for _ in range(max_steps):
        if policy_mode == "random" or agent is None:
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        else:
            action, _, _ = agent.select_action(obs, deterministic=True, update_rms=False)

        obs, reward, terminated, truncated, info = env.step(action)
        rc = info.get("reward_components", {})

        for k in [
            "step", "sim_time", "command_velocity", "actual_vx", "actual_vy", "actual_vz",
            "pelvis_x", "pelvis_y", "pelvis_z", "pelvis_tilt", "pelvis_roll", "pelvis_yaw",
            "hip_r", "knee_r", "ankle_r", "hip_l", "knee_l", "ankle_l",
            "r_contact", "l_contact", "r_force", "l_force", "r_foot_x", "l_foot_x",
            "mean_muscle_act", "max_muscle_act", "leg_muscle_act", "control_effort",
        ]:
            records[k].append(float(info[k]))
        records["reward"].append(float(reward))
        for rk in ["R_velocity", "R_posture", "R_gait", "R_stability", "C_effort", "C_fall"]:
            records[rk].append(float(rc.get(rk, 0.0)))

        if terminated or truncated:
            term_reason = str(info.get("termination_reason", "unknown"))
            break

    traj = {k: np.asarray(v, dtype=np.float64) for k, v in records.items()}
    metrics = compute_trial_metrics(traj, terminated=terminated, max_steps=max_steps)
    metrics["termination_reason"] = term_reason
    return {"trajectory": traj, "metrics": metrics}


def evaluate_checkpoint(
    checkpoint_path: str,
    config: Dict[str, Any],
    out_dir: str,
    velocities: Optional[List[float]] = None,
    trials_per_velocity: int = 5,
    max_steps: int = 500,
    run_command_change_trial: bool = True,
) -> Dict[str, Any]:
    """Evaluate a checkpoint across all configured velocities and save CSV/JSON/trajectories."""
    os.makedirs(out_dir, exist_ok=True)
    eval_cfg = config.get("evaluation", {})
    velocities = velocities or list(eval_cfg.get("test_velocities", [0.20, 0.30, 0.50, 0.70, 0.80]))

    agent, meta = PPOAgent.load(checkpoint_path, device=str(config.get("device", "auto")))
    eval_config = copy.deepcopy(config)
    eval_config["environment"]["max_episode_steps"] = max_steps
    eval_config["command"]["mode"] = "fixed"
    eval_config["command"]["allow_mid_episode_change"] = False

    env = MSHumanWalkingEnv(config=eval_config)

    all_trial_rows: List[Dict[str, Any]] = []
    per_velocity_summary: Dict[str, Any] = {}
    sample_trajectories: Dict[str, Dict[str, np.ndarray]] = {}

    for v in velocities:
        v_trials = []
        for t_idx in range(trials_per_velocity):
            res = run_single_trial(
                env=env,
                agent=agent,
                seed=1000 + int(v * 100) + t_idx,
                command_velocity=float(v),
                max_steps=max_steps,
            )
            m = dict(res["metrics"])
            m["target_velocity_cmd"] = float(v)
            m["trial_idx"] = int(t_idx)
            v_trials.append(m)
            all_trial_rows.append(m)
            if t_idx == 0:
                sample_trajectories[f"v_{v:.2f}"] = res["trajectory"]

        per_velocity_summary[f"{v:.2f}"] = aggregate_trial_metrics(v_trials)

    overall_summary = aggregate_trial_metrics(all_trial_rows)

    # Dynamic mid-episode command change evaluation
    cmd_change_metrics = None
    if run_command_change_trial:
        chg_cfg = copy.deepcopy(eval_config)
        chg_steps = max(max_steps, 600)
        chg_cfg["environment"]["max_episode_steps"] = chg_steps
        chg_cfg["command"]["mode"] = "schedule"
        chg_cfg["command"]["schedule"] = [(0, 0.20), (150, 0.50), (300, 0.80), (450, 0.30)]
        chg_env = MSHumanWalkingEnv(config=chg_cfg)
        chg_res = run_single_trial(env=chg_env, agent=agent, seed=7777, command_velocity=None, max_steps=chg_steps)
        cmd_change_metrics = chg_res["metrics"]
        sample_trajectories["command_change"] = chg_res["trajectory"]
        chg_env.close()

    env.close()

    # Save CSVs and JSON
    df_trials = pd.DataFrame(all_trial_rows)
    df_trials.to_csv(os.path.join(out_dir, "eval_trials.csv"), index=False)

    summary_rows = []
    for v_key, stats in per_velocity_summary.items():
        row = {"target_velocity": float(v_key)}
        for mk, mv in stats.items():
            row[f"{mk}_mean"] = mv["mean"]
            row[f"{mk}_std"] = mv["std"]
            row[f"{mk}_ci95"] = mv["ci_half"]
        summary_rows.append(row)
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(out_dir, "eval_summary.csv"), index=False)

    # Save sample trajectories to NPZ for plotting
    traj_npz_path = os.path.join(out_dir, "sample_trajectories.npz")
    flat_npz = {}
    for seg_name, traj in sample_trajectories.items():
        for k, arr in traj.items():
            flat_npz[f"{seg_name}__{k}"] = arr
    np.savez_compressed(traj_npz_path, **flat_npz)

    payload = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_metadata": meta,
        "velocities": velocities,
        "trials_per_velocity": trials_per_velocity,
        "overall_summary": overall_summary,
        "per_velocity_summary": per_velocity_summary,
        "command_change_metrics": cmd_change_metrics,
        "trajectories_npz": traj_npz_path,
    }
    json_path = os.path.join(out_dir, "eval_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload
