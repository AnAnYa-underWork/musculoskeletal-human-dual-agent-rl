"""Vectorized PPO training loop with curriculum, checkpointing, and resume."""

import argparse
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from collections import deque
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
import yaml
import imageio.v2 as imageio
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from environment import MSHumanWalkingEnv
from agent import PPOAgent
from training.curriculum import CurriculumManager
from training.logger import TrainingLogger
from training.callbacks import CheckpointManager


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_walking_env(config: Dict[str, Any], rank: int, seed: int) -> Callable[[], MSHumanWalkingEnv]:
    def _init() -> MSHumanWalkingEnv:
        env_config = copy.deepcopy(config)
        if rank != 0:
            env_config.setdefault("environment", {})["capture_training_failure"] = False
        env = MSHumanWalkingEnv(config=env_config)
        env.reset(seed=seed + rank)
        return env
    return _init


def build_vec_env(config: Dict[str, Any], num_envs: int, seed: int):
    fns = [make_walking_env(config, i, seed) for i in range(num_envs)]
    vec_type = str(config.get("training", {}).get("vec_env_type", "dummy")).lower()
    if vec_type == "subproc" and num_envs > 1:
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


def train_walking(
    config: Dict[str, Any],
    output_dir: Optional[str] = None,
    resume_path: Optional[str] = None,
) -> Dict[str, Any]:
    exp_name = str(config.get("experiment_name", "baseline"))
    seed = int(config.get("seed", 42))
    set_global_seeds(seed)

    train_cfg = config.get("training", {})
    num_envs = int(train_cfg.get("num_envs", 8))
    total_timesteps = int(train_cfg.get("total_timesteps", 200000))
    save_freq_steps = int(train_cfg.get("save_freq_steps", 25000))

    ckpt_dir = os.path.join(output_dir, "checkpoints") if output_dir else os.path.join("checkpoints", exp_name)
    log_dir = os.path.join(output_dir, "logs") if output_dir else os.path.join("logs", exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Save exact resolved config for reproducibility
    with open(os.path.join(log_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    vec_env = build_vec_env(config, num_envs=num_envs, seed=seed)
    obs_dim = vec_env.observation_space.shape[0]
    act_dim = vec_env.action_space.shape[0]

    curriculum = CurriculumManager(config)

    start_steps = 0
    best_reward = -float("inf")
    if resume_path and os.path.exists(resume_path):
        agent, meta = PPOAgent.load(resume_path, device=str(config.get("device", "auto")))
        agent.num_envs = num_envs
        agent.buffer = type(agent.buffer)(
            n_steps=agent.n_steps,
            num_envs=num_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=agent.device,
        )
        start_steps = int(meta.get("global_steps", 0))
        best_reward = float(meta.get("best_reward", -float("inf")))
        curriculum.stage_idx = int(meta.get("curriculum_stage_idx", 0))
        print(f"[RESUME] Resumed from {resume_path} at step {start_steps}, stage {curriculum.stage_idx}")
    else:
        agent = PPOAgent(obs_dim=obs_dim, act_dim=act_dim, config=config, num_envs=num_envs)

    # Set initial curriculum stage on all workers
    if curriculum.enabled and curriculum.current_stage is not None:
        st = curriculum.current_stage
        vec_env.env_method(
            "set_command_config",
            st.min_velocity,
            st.max_velocity,
            st.allow_mid_episode_change,
        )

    logger = TrainingLogger(log_dir)
    ckpt_mgr = CheckpointManager(ckpt_dir, save_freq_steps=save_freq_steps)
    ckpt_mgr.best_reward = best_reward
    ckpt_mgr.last_saved_step = start_steps

    print(
        f"[TRAIN] exp={exp_name} | device={agent.device} | envs={num_envs} | "
        f"obs_dim={obs_dim} | act_dim={act_dim} | total_steps={total_timesteps} | seed={seed}",
        flush=True,
    )

    obs = vec_env.reset()
    global_steps = start_steps
    stage_start_steps = start_steps
    update_idx = 0
    wall_start = time.perf_counter()

    # Episode trackers per worker
    ep_rew = np.zeros(num_envs, dtype=np.float64)
    ep_len = np.zeros(num_envs, dtype=np.int32)
    ep_vel_abs_err = np.zeros(num_envs, dtype=np.float64)
    ep_vx_sum = np.zeros(num_envs, dtype=np.float64)
    ep_act_sum = np.zeros(num_envs, dtype=np.float64)
    ep_comp_sums: List[Dict[str, float]] = [{} for _ in range(num_envs)]

    recent_rewards: deque = deque(maxlen=50)
    recent_lens: deque = deque(maxlen=50)
    recent_maes: deque = deque(maxlen=50)
    term_counts: Dict[str, int] = {}
    episode_counter = 0

    try:
        while global_steps < total_timesteps:
            update_idx += 1
            iter_t0 = time.perf_counter()
            agent.buffer.reset()

            for step_i in range(agent.n_steps):
                actions, log_probs, values = agent.select_action(obs, deterministic=False, update_rms=True)
                norm_obs = agent.normalize_observations(obs, update=False)

                next_obs, rewards, dones, infos = vec_env.step(actions)
                agent.buffer.add(
                    obs=norm_obs,
                    action=actions,
                    log_prob=log_probs,
                    reward=rewards,
                    done=dones.astype(np.float32),
                    value=values,
                )

                global_steps += num_envs
                ep_rew += rewards
                ep_len += 1

                for env_i in range(num_envs):
                    info_i = infos[env_i]
                    v_cmd = float(info_i.get("command_velocity", 0.0))
                    vx = float(info_i.get("actual_vx", 0.0))
                    ep_vel_abs_err[env_i] += abs(vx - v_cmd)
                    ep_vx_sum[env_i] += vx
                    ep_act_sum[env_i] += float(info_i.get("mean_muscle_act", 0.0))
                    rc = info_i.get("reward_components", {})
                    for rk, rv in rc.items():
                        ep_comp_sums[env_i][rk] = ep_comp_sums[env_i].get(rk, 0.0) + float(rv)

                    if dones[env_i]:
                        episode_counter += 1
                        elen = int(ep_len[env_i])
                        rew = float(ep_rew[env_i])
                        mae = float(ep_vel_abs_err[env_i] / max(elen, 1))
                        mean_vx = float(ep_vx_sum[env_i] / max(elen, 1))
                        mean_act = float(ep_act_sum[env_i] / max(elen, 1))
                        reason = str(info_i.get("termination_reason", "unknown"))
                        term_counts[reason] = term_counts.get(reason, 0) + 1

                        # Preserve the first real non-time-limit training failure
                        # before PPO updates or a later experiment can replace state.
                        if (reason not in ("time_limit", "healthy")
                                and isinstance(vec_env, DummyVecEnv)
                                and hasattr(vec_env.envs[env_i], "pop_completed_failure_frames")):
                            frames = vec_env.envs[env_i].pop_completed_failure_frames()
                            if frames:
                                evidence_video_dir = os.path.join(output_dir or "assessment_results", "videos")
                                os.makedirs(evidence_video_dir, exist_ok=True)
                                failure_path = os.path.join(evidence_video_dir, "training_failure.mp4")
                                if not os.path.exists(failure_path):
                                    imageio.mimsave(failure_path, frames, fps=30, macro_block_size=1)
                                    failure_ckpt = os.path.join(ckpt_dir, "failure_policy.pt")
                                    agent.save(failure_ckpt, metadata={
                                        "experiment_name": exp_name,
                                        "global_steps": global_steps,
                                        "obs_dim": obs_dim,
                                        "act_dim": act_dim,
                                        "seed": seed,
                                        "checkpoint_stage": "policy_that_generated_training_failure",
                                        "termination_reason": reason,
                                    })
                                    with open(os.path.join(evidence_video_dir, "training_failure.json"), "w", encoding="utf-8") as f:
                                        json.dump({
                                            "video_file": "training_failure.mp4",
                                            "checkpoint": os.path.abspath(failure_ckpt),
                                            "policy_stage": "training rollout before the corresponding PPO update",
                                            "global_steps": global_steps,
                                            "seed": seed + env_i,
                                            "termination_reason": reason,
                                            "frames_recorded": len(frames),
                                            "source": "actual training environment states",
                                        }, f, indent=2)

                        recent_rewards.append(rew)
                        recent_lens.append(elen)
                        recent_maes.append(mae)

                        ep_row: Dict[str, Any] = {
                            "episode": episode_counter,
                            "global_steps": global_steps,
                            "wall_time_sec": round(time.perf_counter() - wall_start, 2),
                            "curriculum_stage": curriculum.current_stage.name if curriculum.current_stage else "none",
                            "command_velocity": v_cmd,
                            "mean_vx": mean_vx,
                            "vel_mae": mae,
                            "episode_reward": rew,
                            "episode_length": elen,
                            "mean_muscle_act": mean_act,
                            "termination_reason": reason,
                        }
                        for rk, rsum in ep_comp_sums[env_i].items():
                            ep_row[f"comp_{rk}"] = rsum / max(elen, 1)
                        logger.log_episode(ep_row, global_steps)

                        ep_rew[env_i] = 0.0
                        ep_len[env_i] = 0
                        ep_vel_abs_err[env_i] = 0.0
                        ep_vx_sum[env_i] = 0.0
                        ep_act_sum[env_i] = 0.0
                        ep_comp_sums[env_i] = {}

                obs = next_obs

            last_values = agent.predict_value(obs)
            last_dones = dones.astype(np.float32)
            agent.buffer.compute_returns_and_advantage(
                last_values=last_values,
                last_dones=last_dones,
                gamma=agent.gamma,
                gae_lambda=agent.gae_lambda,
            )

            progress_remaining = max(0.0, 1.0 - (global_steps / max(total_timesteps, 1)))
            ppo_metrics = agent.update(progress_remaining=progress_remaining)

            iter_dt = max(time.perf_counter() - iter_t0, 1e-6)
            wall_elapsed = time.perf_counter() - wall_start
            fps = (agent.n_steps * num_envs) / iter_dt

            mean_r = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            mean_l = float(np.mean(recent_lens)) if recent_lens else 0.0
            mean_m = float(np.mean(recent_maes)) if recent_maes else 0.0

            update_row: Dict[str, Any] = {
                "update": update_idx,
                "global_steps": global_steps,
                "wall_time_sec": round(wall_elapsed, 2),
                "fps": round(fps, 1),
                "mean_episode_reward": mean_r,
                "mean_episode_length": mean_l,
                "mean_vel_mae": mean_m,
                "curriculum_stage": curriculum.current_stage.name if curriculum.current_stage else "none",
                **ppo_metrics,
            }
            logger.log_update(update_row, global_steps)

            meta = {
                "experiment_name": exp_name,
                "global_steps": global_steps,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "best_reward": ckpt_mgr.best_reward,
                "curriculum_stage_idx": curriculum.stage_idx,
                "wall_time_sec": wall_elapsed,
            }
            if recent_rewards:
                ckpt_mgr.maybe_save_best(agent, mean_r, meta)
            ckpt_mgr.maybe_save_periodic(agent, global_steps, meta)

            # Check curriculum transition
            if curriculum.enabled:
                prev_stage = curriculum.current_stage.name if curriculum.current_stage else "none"
                reason = curriculum.should_advance(
                    steps_in_stage=global_steps - stage_start_steps,
                    recent_ep_lens=list(recent_lens),
                    recent_vel_maes=list(recent_maes),
                    global_steps=global_steps,
                )
                if reason is not None:
                    ckpt_mgr.save_stage(agent, prev_stage, meta)
                    new_st = curriculum.current_stage
                    assert new_st is not None
                    stage_start_steps = global_steps
                    vec_env.env_method(
                        "set_command_config",
                        new_st.min_velocity,
                        new_st.max_velocity,
                        new_st.allow_mid_episode_change,
                    )
                    print(f"[CURRICULUM] {prev_stage} -> {new_st.name} at step {global_steps}: {reason}", flush=True)

            if update_idx == 1 or update_idx % 5 == 0 or global_steps >= total_timesteps:
                print(
                    f"[UPD {update_idx:3d}] steps={global_steps:7d}/{total_timesteps} | "
                    f"rew={mean_r:7.2f} | len={mean_l:5.1f} | mae={mean_m:.3f} | "
                    f"ev={ppo_metrics['explained_variance']:.3f} | kl={ppo_metrics['approx_kl']:.4f} | "
                    f"fps={fps:.0f} | t={wall_elapsed:.1f}s",
                    flush=True,
                )

        # Save final checkpoint & stage checkpoint
        final_meta = {
            "experiment_name": exp_name,
            "global_steps": global_steps,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "best_reward": ckpt_mgr.best_reward,
            "curriculum_stage_idx": curriculum.stage_idx,
            "wall_time_sec": time.perf_counter() - wall_start,
        }
        final_path = os.path.join(ckpt_dir, "final_model.pt")
        agent.save(final_path, metadata=final_meta)
        agent.save(os.path.join(ckpt_dir, "latest_model.pt"), metadata=final_meta)
        if curriculum.enabled and curriculum.current_stage is not None:
            ckpt_mgr.save_stage(agent, curriculum.current_stage.name, final_meta)

        summary = {
            "experiment_name": exp_name,
            "seed": seed,
            "device": str(agent.device),
            "total_timesteps_target": total_timesteps,
            "global_steps_completed": global_steps,
            "episodes_completed": episode_counter,
            "wall_time_sec": round(time.perf_counter() - wall_start, 2),
            "mean_fps": round((global_steps - start_steps) / max(time.perf_counter() - wall_start, 1e-6), 1),
            "best_mean_reward": ckpt_mgr.best_reward,
            "final_mean_reward": float(np.mean(recent_rewards)) if recent_rewards else 0.0,
            "final_mean_ep_len": float(np.mean(recent_lens)) if recent_lens else 0.0,
            "final_mean_vel_mae": float(np.mean(recent_maes)) if recent_maes else 0.0,
            "termination_counts": term_counts,
            "curriculum_transitions": curriculum.history,
            "checkpoints": {
                "best": os.path.join(ckpt_dir, "best_model.pt"),
                "final": final_path,
                "latest": os.path.join(ckpt_dir, "latest_model.pt"),
            },
            "log_dir": log_dir,
        }
        logger.save_summary(summary)
        return summary
    finally:
        logger.close()
        vec_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Velocity-Commanded Walking PPO")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.timesteps is not None:
        cfg["training"]["total_timesteps"] = args.timesteps
    if args.num_envs is not None:
        cfg["training"]["num_envs"] = args.num_envs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name is not None:
        cfg["experiment_name"] = args.name

    train_walking(cfg, resume_path=args.resume)
