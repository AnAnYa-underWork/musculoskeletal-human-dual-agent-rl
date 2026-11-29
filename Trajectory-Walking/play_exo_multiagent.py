"""Play or record a saved cooperative human/exoskeleton policy pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from DynSyn import SAC_DynSyn
from exo_hip_ankle import make_knee_assist_gait_env
from train_exo_multiagent import TrainedAgent

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_POLICY_DIR = PROJECT_DIR / "logs" / "exo_multiagent" / "best"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a saved cooperative human/exoskeleton policy pair."
    )
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "logs" / "exo_multiagent" / "playback.mp4",
    )
    return parser.parse_args()


def load_agent(role: str, policy_dir: Path, norm_venv: DummyVecEnv) -> TrainedAgent:
    policy_path = policy_dir / f"{role}.zip"
    normalization_path = policy_dir / f"{role}_vecnormalize.pkl"
    if not policy_path.is_file():
        raise FileNotFoundError(f"{role} policy not found: {policy_path}")
    if not normalization_path.is_file():
        raise FileNotFoundError(f"{role} normalization not found: {normalization_path}")
    normalizer = VecNormalize.load(str(normalization_path), norm_venv)
    normalizer.training = False
    normalizer.norm_reward = False
    model_class = SAC_DynSyn if role == "human" else SAC
    model = model_class.load(
        str(policy_path),
        device="cpu",
        custom_objects={"buffer_size": 1, "replay_buffer": None},
    )
    return TrainedAgent(model=model, normalizer=normalizer)


def main() -> None:
    args = parse_args()
    policy_dir = args.policy_dir.resolve()
    env_kwargs = {
        "skip_frames": 10,
        "reset_noise_scale": 0.0,
        "qpos_diff_th": 10.0,
        "gait_cycles": 10,
        "random_init": False,
        "render_mode": "human" if args.gui else "rgb_array",
    }
    norm_venv = DummyVecEnv(
        [
            lambda: make_knee_assist_gait_env(
                **{**env_kwargs, "render_mode": None}
            )
        ]
    )
    env = make_knee_assist_gait_env(**env_kwargs)
    human = load_agent("human", policy_dir, norm_venv)
    exo = load_agent("exo", policy_dir, norm_venv)
    observation, _ = env.reset(seed=42)
    frames: list[np.ndarray] = []
    if not args.gui:
        initial = env.render()
        if initial is not None:
            frames.append(np.asarray(initial))
    result = "completed requested duration"
    steps = 0
    try:
        for _ in range(max(int(args.seconds * 50), 1)):
            human_obs = human.normalizer.normalize_obs(observation)
            exo_obs = exo.normalizer.normalize_obs(observation)
            human_action, _ = human.model.predict(human_obs, deterministic=True)
            exo_action, _ = exo.model.predict(exo_obs, deterministic=True)
            joint_action = np.concatenate(
                (
                    np.asarray(human_action, dtype=np.float32).reshape(-1),
                    np.asarray(exo_action, dtype=np.float32).reshape(-1),
                )
            )
            observation, _, terminated, truncated, _ = env.step(joint_action)
            steps += 1
            if args.gui:
                env.render()
            else:
                frame = env.render()
                if frame is not None:
                    frames.append(np.asarray(frame))
            if terminated or truncated:
                result = "episode ended"
                break
    finally:
        env.close()
        norm_venv.close()
    print(f"[*] Simulated {steps} steps ({steps * 0.02:.2f}s): {result}")
    if not args.gui and frames:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.output, frames, fps=args.fps, macro_block_size=1)
        print(f"[+] Video saved to {args.output}")


if __name__ == "__main__":
    main()
