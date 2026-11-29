"""Train cooperative human-muscle and powered-knee exoskeleton agents."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.sac.policies import SACPolicy

from DynSyn import SAC_DynSyn
from exo_hip_ankle import KNEE_MOTOR_LIMIT, make_knee_assist_gait_env
from exo_multiagent import (
    EXO_ACTION_COUNT,
    HUMAN_ACTION_COUNT,
    AgentRole,
    make_split_agent_env,
)
from train_exo_hip_ankle import build_synergy_groups

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_DIR = PROJECT_DIR / "logs" / "exo_multiagent"
DEFAULT_ENV_KWARGS: dict[str, Any] = {
    "skip_frames": 10,
    "reset_noise_scale": 0.001,
    "qpos_diff_th": 10.0,
    "gait_cycles": 5,
    "random_init": True,
    "render_mode": None,
}


@dataclass
class TrainedAgent:
    model: SAC | SAC_DynSyn
    normalizer: VecNormalize


class AgentMetricsCallback(BaseCallback):
    """Log the common reward and knee metrics for the current agent phase."""

    def __init__(self, role: AgentRole) -> None:
        super().__init__()
        self.role = role
        self._values = {
            "right_knee_angle": [],
            "right_knee_tracking_error": [],
            "right_knee_torque": [],
            "right_foot_contact_match": [],
            "left_foot_contact_match": [],
        }

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for key, values in self._values.items():
                if key in info:
                    values.append(float(info[key]))
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self._values.items():
            if values:
                self.logger.record(
                    f"{self.role}/{key}", float(np.mean(values))
                )
                values.clear()


def build_partner_policy(agent: TrainedAgent):
    agent.normalizer.training = False

    def predict(observation: np.ndarray) -> np.ndarray:
        normalized = agent.normalizer.normalize_obs(observation)
        action, _ = agent.model.predict(normalized, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    return predict


def make_training_env(
    role: AgentRole,
    partner: TrainedAgent | None,
    n_envs: int,
    seed: int,
    env_kwargs: dict[str, Any],
) -> VecNormalize:
    partner_policy = build_partner_policy(partner) if partner is not None else None

    def make_env(**kwargs: Any) -> gym.Env:
        return make_split_agent_env(
            role=role,
            partner_policy=partner_policy,
            **kwargs,
        )

    vector_env = make_vec_env(
        make_env,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
    )
    return VecNormalize(
        vector_env, norm_obs=True, norm_reward=False, clip_obs=10.0
    )


def build_agent(
    role: AgentRole,
    env: VecNormalize,
    args: argparse.Namespace,
    tensorboard_dir: Path,
) -> SAC | SAC_DynSyn:
    shared = {
        "policy": "MlpPolicy",
        "env": env,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "tau": 0.005,
        "gamma": 0.98,
        "train_freq": 1,
        "gradient_steps": 1,
        "tensorboard_log": str(tensorboard_dir),
        "seed": args.seed,
        "device": args.device,
        "verbose": 1,
    }
    if role == "exo":
        shared["policy"] = SACPolicy
        return SAC(**shared)
    actuator_names = [
        env.venv.envs[0].unwrapped.model.actuator(index).name
        for index in range(env.venv.envs[0].unwrapped.model.nu)
    ]
    if len(actuator_names) != HUMAN_ACTION_COUNT + EXO_ACTION_COUNT:
        raise ValueError(
            f"Unexpected powered-knee actuator layout: {len(actuator_names)}"
        )
    if actuator_names[-1] != "exo_knee_motor_r_sim":
        raise ValueError("The knee motor must be last in the joint actuator list")
    dynsyn_groups = build_synergy_groups(actuator_names[:HUMAN_ACTION_COUNT])
    return SAC_DynSyn(
        **shared,
        policy_kwargs={
            "net_arch": [256, 256],
            "dynsyn": dynsyn_groups,
            "dynsyn_log_std": 0.5,
        },
        dynsyn_k=5e-9,
        dynsyn_a=5e6,
    )


def load_or_create_agent(
    role: AgentRole,
    env: VecNormalize,
    args: argparse.Namespace,
    agent_dir: Path,
) -> TrainedAgent:
    model_path = agent_dir / "latest_model.zip"
    norm_path = agent_dir / "latest_obs_norm.pkl"
    if args.resume:
        checkpoints = list(
            (agent_dir / "checkpoints").glob("*_steps.zip")
        )
        if checkpoints:
            checkpoint_path = max(
                checkpoints,
                key=lambda path: int(
                    re.search(r"_(\d+)_steps\.zip$", path.name).group(1)
                ),
            )
            if (
                not model_path.is_file()
                or checkpoint_path.stat().st_mtime > model_path.stat().st_mtime
            ):
                step_match = re.search(
                    r"_(\d+)_steps\.zip$", checkpoint_path.name
                )
                if step_match is None:
                    raise ValueError(
                        f"Unrecognized checkpoint name: {checkpoint_path.name}"
                    )
                step = int(step_match.group(1))
                checkpoint_prefix = checkpoint_path.name[
                    : -len(f"_{step}_steps.zip")
                ]
                checkpoint_norm = (
                    agent_dir
                    / "checkpoints"
                    / f"{checkpoint_prefix}_vecnormalize_{step}_steps.pkl"
                )
                if not checkpoint_norm.is_file():
                    raise FileNotFoundError(
                        f"Checkpoint normalizer not found: {checkpoint_norm}"
                    )
                model_path = checkpoint_path
                norm_path = checkpoint_norm
                print(
                    f"[*] Resuming {role} agent from checkpoint "
                    f"{checkpoint_path.name} (replay buffer restarts empty)."
                )
    if model_path.exists() != norm_path.exists():
        raise FileNotFoundError(
            f"Incomplete saved {role} agent: expected both {model_path} and {norm_path}"
        )
    if model_path.is_file():
        env = VecNormalize.load(str(norm_path), env.venv)
        env.training = True
        env.norm_reward = False
        model_class = SAC_DynSyn if role == "human" else SAC
        model = model_class.load(
            str(model_path),
            env=env,
            device=args.device,
            custom_objects={
                "buffer_size": args.buffer_size,
                "replay_buffer": None,
            },
        )
        model.tensorboard_log = str(agent_dir.parent / "tensorboard" / role)
        return TrainedAgent(model=model, normalizer=env)
    model = build_agent(
        role,
        env,
        args,
        agent_dir.parent / "tensorboard" / role,
    )
    return TrainedAgent(model=model, normalizer=env)


def evaluate_joint(
    agents: dict[AgentRole, TrainedAgent],
    seed: int,
    episodes: int,
    video_path: Path | None,
) -> dict[str, float]:
    env_kwargs = {
        **DEFAULT_ENV_KWARGS,
        "reset_noise_scale": 0.005,
        "render_mode": "rgb_array" if video_path is not None else None,
    }
    env = make_knee_assist_gait_env(**env_kwargs)
    frames: list[np.ndarray] = []
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    knee_errors: list[float] = []
    torques: list[float] = []
    right_contacts: list[float] = []
    left_contacts: list[float] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            length = 0
            for _step in range(500):
                actions: dict[AgentRole, np.ndarray] = {}
                for role in ("human", "exo"):
                    agent = agents[role]
                    normalized = agent.normalizer.normalize_obs(observation)
                    action, _ = agent.model.predict(normalized, deterministic=True)
                    actions[role] = np.asarray(action, dtype=np.float32).reshape(-1)
                joint_action = np.concatenate((actions["human"], actions["exo"]))
                observation, reward, terminated, truncated, info = env.step(
                    joint_action
                )
                total_reward += float(reward)
                length += 1
                knee_errors.append(abs(float(info["right_knee_tracking_error"])))
                torques.append(abs(float(info["right_knee_torque"])))
                right_contacts.append(float(info["right_foot_contact_match"]))
                left_contacts.append(float(info["left_foot_contact_match"]))
                if video_path is not None and episode == 0:
                    frame = env.render()
                    if frame is not None:
                        frames.append(np.asarray(frame))
                if terminated or truncated:
                    break
            episode_returns.append(total_reward)
            episode_lengths.append(length)
    finally:
        env.close()
    if video_path is not None and frames:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video_path, frames, fps=25, macro_block_size=1)

    results = {
        "mean_episode_return": float(np.mean(episode_returns)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "right_knee_mae_rad": float(np.mean(knee_errors)),
        "mean_abs_knee_torque_nm": float(np.mean(torques)),
        "right_contact_match": float(np.mean(right_contacts)),
        "left_contact_match": float(np.mean(left_contacts)),
    }
    results["score"] = (
        results["mean_episode_return"]
        + 2.0 * results["right_contact_match"]
        + 2.0 * results["left_contact_match"]
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Alternate a human-muscle SAC_DynSyn agent and a powered-knee SAC "
            "agent in a cooperative shared-reward gait task."
        )
    )
    parser.add_argument("--total-steps", type=int, default=5_000_000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-freq", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--video-every-round", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each agent from its latest checkpoint when no latest model exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.total_steps <= 0 or args.rounds <= 0 or args.envs <= 0:
        raise ValueError("--total-steps, --rounds, and --envs must be positive")
    if args.eval_episodes <= 0 or args.save_freq <= 0:
        raise ValueError("--eval-episodes and --save-freq must be positive")
    if args.video_every_round < 0:
        raise ValueError("--video-every-round cannot be negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    phase_steps = args.total_steps // (2 * args.rounds)
    if phase_steps <= 0:
        raise ValueError("--total-steps must allow at least one step per agent phase")
    effective_steps = phase_steps * 2 * args.rounds
    print(
        "[*] Cooperative multi-agent training: human-muscle agent (87 controls) "
        "and exoskeleton knee agent (1 torque control), shared observation/reward."
    )
    print(
        f"[*] {args.rounds} alternating rounds x {phase_steps:,} steps/agent; "
        f"{effective_steps:,} total agent-environment steps on {args.device}."
    )
    print(f"[*] Model: {PROJECT_DIR / 'MS-Human-700-Exo-KneeAssist.xml'}")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    agent_dirs = {
        role: args.log_dir / role for role in ("human", "exo")
    }
    for path in agent_dirs.values():
        (path / "checkpoints").mkdir(parents=True, exist_ok=True)
    best_dir = args.log_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    evaluations_path = args.log_dir / "paired_evaluations.csv"
    best_score = float("-inf")
    agents: dict[AgentRole, TrainedAgent] = {}
    with evaluations_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "round",
                "total_agent_steps",
                "mean_episode_return",
                "mean_episode_length",
                "right_knee_mae_rad",
                "mean_abs_knee_torque_nm",
                "right_contact_match",
                "left_contact_match",
                "score",
            ),
        )
        if file.tell() == 0:
            writer.writeheader()
        for round_index in range(args.rounds):
            for phase_index, role in enumerate(("human", "exo")):
                partner_role: AgentRole = "exo" if role == "human" else "human"
                partner = agents.get(partner_role)
                env = make_training_env(
                    role=role,
                    partner=partner,
                    n_envs=args.envs,
                    seed=args.seed + round_index * 10 + phase_index,
                    env_kwargs=DEFAULT_ENV_KWARGS,
                )
                agent = load_or_create_agent(role, env, args, agent_dirs[role])
                callbacks: list[BaseCallback] = [
                    CheckpointCallback(
                        save_freq=max(args.save_freq // args.envs, 1),
                        save_path=str(agent_dirs[role] / "checkpoints"),
                        name_prefix=f"{role}_round_{round_index + 1}",
                        save_vecnormalize=True,
                    ),
                    AgentMetricsCallback(role),
                ]
                phase_start = round_index * phase_steps
                phase_progress = max(
                    agent.model.num_timesteps - phase_start, 0
                )
                remaining_steps = max(phase_steps - phase_progress, 0)
                if remaining_steps == 0:
                    agent.normalizer.venv.close()
                    agents[role] = agent
                    print(
                        f"[*] Skipping {role} round {round_index + 1}; "
                        f"it already reached {agent.model.num_timesteps:,} steps."
                    )
                    continue
                agent.model.learn(
                    total_timesteps=remaining_steps,
                    callback=callbacks,
                    tb_log_name=f"{role}_round_{round_index + 1}",
                    reset_num_timesteps=False,
                    progress_bar=True,
                )
                agent.model.save(str(agent_dirs[role] / "latest_model"))
                agent.normalizer.save(str(agent_dirs[role] / "latest_obs_norm.pkl"))
                agent.normalizer.training = False
                agents[role] = agent
                agent.normalizer.venv.close()
                print(
                    f"[+] Finished round {round_index + 1}/{args.rounds}: "
                    f"{role} agent reached {agent.model.num_timesteps:,} steps."
                )

            video_path = None
            if (
                args.video_every_round
                and (round_index + 1) % args.video_every_round == 0
            ):
                video_path = (
                    args.log_dir
                    / "videos"
                    / f"multiagent_round_{round_index + 1:02d}.mp4"
                )
            metrics = evaluate_joint(
                agents,
                seed=args.seed + 10_000 + round_index * args.eval_episodes,
                episodes=args.eval_episodes,
                video_path=video_path,
            )
            row = {
                "round": round_index + 1,
                "total_agent_steps": sum(
                    trained.model.num_timesteps for trained in agents.values()
                ),
                **metrics,
            }
            writer.writerow(
                {key: row[key] for key in writer.fieldnames}
            )
            file.flush()
            print(
                "[eval] round={round} steps={total_agent_steps:,} "
                "return={mean_episode_return:.1f} length={mean_episode_length:.1f} "
                "knee_MAE={right_knee_mae_rad:.3f} rad "
                "contacts_R/L={right_contact_match:.2f}/{left_contact_match:.2f} "
                "mean|torque|={mean_abs_knee_torque_nm:.1f} N.m".format(**row)
            )
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                for role, trained in agents.items():
                    trained.model.save(str(best_dir / f"{role}.zip"))
                    trained.normalizer.save(
                        str(best_dir / f"{role}_vecnormalize.pkl")
                    )
                print(f"[+] Saved best paired human/exoskeleton policies to {best_dir}")

    print(f"[+] Evaluation history: {evaluations_path}")
    print(f"[+] Best paired policies: {best_dir}")
    print(f"[+] Knee torque limit: +/-{KNEE_MOTOR_LIMIT:.0f} N.m (simulation only)")


if __name__ == "__main__":
    main()
