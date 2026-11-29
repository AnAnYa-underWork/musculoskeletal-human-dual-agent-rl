"""Train MS-Human-700 Leg Locomotion with Dynamic Muscle Synergies (DynSyn-SAC).

This script trains the MS-Human-700 lower-body model to imitate human walking
gait using Reinforcement Learning with muscle synergies for rapid convergence,
with automatic progress video recording at regular step intervals.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

try:
    import msgym
except ModuleNotFoundError as err:
    if err.name == "msgym":
        sys.exit(
            "msgym is missing from this Python interpreter. "
            "Please run with Python 3.14 where msgym is installed."
        )
    raise

try:
    from DynSyn import SAC_DynSyn
except ModuleNotFoundError as err:
    if err.name == "DynSyn":
        sys.exit(
            "DynSyn is missing from this Python interpreter. "
            "Please run with Python 3.14 where DynSyn is installed."
        )
    raise

from muscle_norm_wrapper import MuscleNormWrapper

# 40 biological muscle synergy groups (20 per leg) mapping 100 actuators
# into coordinated functional action modules to speed up RL exploration.
SYNERGY_GROUPS = [
    # Left leg groups (muscles 0-49)
    [0, 1, 5], [2, 3, 16], [4], [6, 23, 30, 31], [7, 12], [8, 9, 34],
    [10, 11, 35], [13], [14], [15], [17, 20, 21], [18, 22], [19, 27],
    [24], [25, 26], [28], [29, 33], [32], [36, 37, 38],
    [39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
    # Right leg groups (muscles 50-99, symmetric offset +50)
    [50, 51, 55], [52, 53, 66], [54], [56, 73, 80, 81], [57, 62], [58, 59, 84],
    [60, 61, 85], [63], [64], [65], [67, 70, 71], [68, 72], [69, 77],
    [74], [75, 76], [78], [79, 83], [82], [86, 87, 88],
    [89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99],
]

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs" / "walking_locomotion"


class WalkingVideoCallback(BaseCallback):
    """Periodically records an evaluation video during training."""

    def __init__(
        self,
        eval_env: VecNormalize,
        output_dir: Path,
        every_steps: int,
        seconds: float = 3.0,
        fps: int = 25,
        filename_prefix: str = "walking",
    ) -> None:
        super().__init__(verbose=1)
        self.eval_env = eval_env
        self.output_dir = output_dir
        self.every_steps = every_steps
        self.seconds = seconds
        self.fps = fps
        self.filename_prefix = filename_prefix
        self.next_video_step = every_steps

    def _on_step(self) -> bool:
        if self.every_steps > 0 and self.num_timesteps >= self.next_video_step:
            self._record_video(self.num_timesteps)
            self.next_video_step += self.every_steps
        return True

    def _record_video(self, step: int) -> None:
        # Sync observation normalization statistics from training environment
        if isinstance(self.training_env, VecNormalize):
            self.eval_env.obs_rms = self.training_env.obs_rms.copy()

        obs = self.eval_env.reset()
        frames: list[np.ndarray] = []
        first_frame = self.eval_env.render()
        if first_frame is not None:
            frames.append(self._to_frame(first_frame))

        max_steps = max(int(self.seconds * 50), 1)
        for _ in range(max_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, dones, _ = self.eval_env.step(action)
            frame = self.eval_env.render()
            if frame is not None:
                frames.append(self._to_frame(frame))
            if bool(dones[0]):
                break

        if frames:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            step_output = self.output_dir / f"{self.filename_prefix}_{step}_steps.mp4"
            latest_output = self.output_dir / f"latest_{self.filename_prefix}.mp4"
            imageio.mimsave(step_output, frames, fps=self.fps, macro_block_size=1)
            imageio.mimsave(latest_output, frames, fps=self.fps, macro_block_size=1)
            print(f"\n[+] Progress video saved ({len(frames)} frames): {step_output}")
            print(f"[+] Latest video updated: {latest_output}\n")

    @staticmethod
    def _to_frame(frame: np.ndarray) -> np.ndarray:
        return np.asarray(frame[0] if frame.ndim == 4 else frame)

    def _on_training_end(self) -> None:
        self.eval_env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MS-Human-700 to walk using DynSyn-SAC RL."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=5_000_000,
        help="Total environment timesteps to train (default: 5,000,000)",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=4,
        help="Number of parallel environments (default: 4 for 4GB VRAM GPU)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for environment and policy initialization",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Root directory for checkpoints and TensorBoard logs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Execution device (auto defaults to cuda if available)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=100_000,
        help="Replay buffer capacity (default: 100,000 transitions)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Minibatch size for SAC updates (default: 256)",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=50_000,
        help="Save checkpoint every N environment timesteps (default: 50,000)",
    )
    parser.add_argument(
        "--video-every",
        type=int,
        default=50_000,
        help="Record progress MP4 video every N timesteps (default: 50,000; set 0 to disable)",
    )
    parser.add_argument(
        "--video-seconds",
        type=float,
        default=3.0,
        help="Duration in seconds for each progress video (default: 3.0)",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=25,
        help="Frame rate for progress videos (default: 25)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a checkpoint .zip file to resume training from",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.log_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = args.log_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Hardware check
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training on device: {device}")
    if device == "cuda":
        print(f"[*] GPU: {torch.cuda.get_device_name(0)}")

    env_kwargs = {
        "skip_frames": 10,
        "reset_noise_scale": 0.001,
        "qpos_diff_th": 0.06,
        "gait_cycles": 5,
        "random_init": True,
        "render_mode": None,
    }

    print(f"[*] Creating {args.envs} parallel vectorized environments...")
    env = make_vec_env(
        "msgym/LocomotionLegsEnv-v1",
        n_envs=args.envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        wrapper_class=MuscleNormWrapper,
    )

    if args.resume is not None:
        resume_zip = args.resume.resolve()
        norm_candidate = resume_zip.with_name(
            resume_zip.stem.replace("walking_", "walking_vecnormalize_") + ".pkl"
        )
        if not norm_candidate.is_file():
            norm_candidate = resume_zip.with_name("final_env.pkl")
        if not norm_candidate.is_file():
            raise FileNotFoundError(
                f"Could not find matching VecNormalize file for {resume_zip}"
            )
        print(f"[*] Loading normalization statistics from {norm_candidate}")
        env = VecNormalize.load(str(norm_candidate), env)
        env.training = True
    else:
        # Wrap with observation normalization, clip at 10 standard deviations
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    if args.resume is not None:
        print(f"[*] Resuming model weights from {args.resume}...")
        model = SAC_DynSyn.load(
            str(args.resume),
            env=env,
            device=device,
            custom_objects={"buffer_size": args.buffer_size, "replay_buffer": None},
        )
        model.tensorboard_log = str(tb_dir)
    else:
        print("[*] Initializing SAC_DynSyn policy with 40 muscle synergy groups...")
        model = SAC_DynSyn(
            policy="MlpPolicy",
            env=env,
            learning_rate=0.001,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            tau=0.005,
            gamma=0.98,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs={
                "net_arch": [512, 300],
                "dynsyn": SYNERGY_GROUPS,
                "dynsyn_log_std": 0.5,
            },
            dynsyn_k=5e-9,
            dynsyn_a=5e6,
            tensorboard_log=str(tb_dir),
            seed=args.seed,
            device=device,
            verbose=1,
        )

    # Save checkpoints periodically (per environment timestep)
    save_freq_per_env = max(args.save_freq // args.envs, 1)
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq_per_env,
        save_path=str(checkpoints_dir),
        name_prefix="walking",
        save_vecnormalize=True,
    )
    callbacks: list[BaseCallback] = [checkpoint_callback]

    if args.video_every > 0:
        video_dir = args.log_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        eval_env_kwargs = dict(env_kwargs)
        eval_env_kwargs["render_mode"] = "rgb_array"
        eval_env_kwargs["random_init"] = False
        eval_env = make_vec_env(
            "msgym/LocomotionLegsEnv-v1",
            n_envs=1,
            seed=args.seed + 100,
            env_kwargs=eval_env_kwargs,
            wrapper_class=MuscleNormWrapper,
        )
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env.training = False
        video_callback = WalkingVideoCallback(
            eval_env=eval_env,
            output_dir=video_dir,
            every_steps=args.video_every,
            seconds=args.video_seconds,
            fps=args.video_fps,
            filename_prefix="walking",
        )
        callbacks.append(video_callback)
        print(f"[*] Video recording enabled every {args.video_every:,} steps to: {video_dir}")

    print(f"[*] Starting RL training for {args.timesteps:,} timesteps...")
    print(f"[*] TensorBoard logs: {tb_dir}")
    print(f"[*] Checkpoints will be saved to: {checkpoints_dir}")

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            progress_bar=True,
        )
        final_model_path = args.log_dir / "final_model"
        final_env_path = args.log_dir / "final_env.pkl"
        model.save(str(final_model_path))
        env.save(str(final_env_path))
        print(f"[+] Training complete! Saved final model to: {final_model_path}.zip")
        print(f"[+] Saved final normalization stats to: {final_env_path}")
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user. Saving emergency checkpoint...")
        model.save(str(args.log_dir / "interrupted_model"))
        env.save(str(args.log_dir / "interrupted_env.pkl"))
        print("[+] Emergency checkpoint saved.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
