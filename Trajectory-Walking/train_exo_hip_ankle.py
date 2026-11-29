"""Train walking with right hip/ankle muscles and a rigidly locked knee."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from DynSyn import SAC_DynSyn
from exo_hip_ankle import MODEL_PATH, make_hip_ankle_gait_env
from train_walking import SYNERGY_GROUPS, WalkingVideoCallback

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_DIR = PROJECT_DIR / "logs" / "exo_hip_ankle"
DISABLED_RIGHT_KNEE_MUSCLES = {
    "bflh_r",
    "bfsh_r",
    "gaslat_r",
    "gasmed_r",
    "grac_r",
    "recfem_r",
    "sart_r",
    "semimem_r",
    "semiten_r",
    "tfl_r",
    "vasint_r",
    "vaslat_r",
    "vasmed_r",
}


class HipAnkleMetricsCallback(BaseCallback):
    KEYS = (
        "right_foot_contact_match",
        "left_foot_contact_match",
        "right_foot_contact",
        "left_foot_contact",
        "right_foot_contact_expected",
        "left_foot_contact_expected",
        "right_knee_angle",
    )

    def __init__(self) -> None:
        super().__init__()
        self.values = {key: [] for key in self.KEYS}

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for key in self.KEYS:
                if key in info:
                    self.values[key].append(float(info[key]))
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self.values.items():
            if values:
                self.logger.record(f"exo_hip_ankle/{key}", float(np.mean(values)))
                values.clear()


def actuator_names(file_path: Path) -> list[str]:
    root = ET.parse(file_path).getroot()
    return [node.attrib["name"] for node in root.findall(".//actuator/general")]


def build_synergy_groups(active_names: list[str]) -> list[list[int]]:
    source_right = actuator_names(PROJECT_DIR / "Muscle" / "Muscle_Leg_r.xml")
    source_left = actuator_names(PROJECT_DIR / "Muscle" / "Muscle_Leg_l.xml")
    expected_names = [
        name for name in source_right if name not in DISABLED_RIGHT_KNEE_MUSCLES
    ] + source_left
    if expected_names != active_names:
        raise ValueError(
            "Hip/ankle model actuator ordering differs from the synergy remapping."
        )
    index_by_name = {name: index for index, name in enumerate(active_names)}
    source_names = source_right + source_left
    groups: list[list[int]] = []
    for group in SYNERGY_GROUPS:
        remapped = [
            index_by_name[source_names[index]]
            for index in group
            if source_names[index] in index_by_name
        ]
        if remapped:
            groups.append(remapped)
    covered = [index for group in groups for index in group]
    if sorted(covered) != list(range(len(active_names))):
        raise ValueError("Remapped synergies must cover each active muscle exactly once")
    return groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train gait with active right hip/ankle and a locked right knee."
    )
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--buffer-size", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--save-freq", type=int, default=50_000)
    parser.add_argument("--video-every", type=int, default=50_000)
    parser.add_argument("--video-seconds", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.timesteps <= 0 or args.envs <= 0:
        raise ValueError("--timesteps and --envs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.log_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = args.log_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training on {device}")
    print(f"[*] Model: {MODEL_PATH}")

    env_kwargs = {
        "skip_frames": 10,
        "reset_noise_scale": 0.001,
        "qpos_diff_th": 10.0,
        "gait_cycles": 5,
        "random_init": True,
        "render_mode": None,
    }
    env = make_vec_env(
        make_hip_ankle_gait_env,
        n_envs=args.envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
    )
    active_names = [
        env.envs[0].unwrapped.model.actuator(i).name
        for i in range(env.envs[0].unwrapped.model.nu)
    ]
    groups = build_synergy_groups(active_names)
    print(
        f"[*] Controls: {len(active_names)} muscle activations "
        f"({len(active_names) - 50} right-side and 50 healthy left-side); "
        "right knee is locked at 0.55 rad with no motor or knee-crossing muscles."
    )

    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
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
            "dynsyn": groups,
            "dynsyn_log_std": 0.5,
        },
        dynsyn_k=5e-9,
        dynsyn_a=5e6,
        tensorboard_log=str(tensorboard_dir),
        seed=args.seed,
        device=device,
        verbose=1,
    )
    callbacks: list[BaseCallback] = [
        CheckpointCallback(
            save_freq=max(args.save_freq // args.envs, 1),
            save_path=str(checkpoints_dir),
            name_prefix="exo_hip_ankle",
            save_vecnormalize=True,
        ),
        HipAnkleMetricsCallback(),
    ]
    if args.video_every > 0:
        eval_kwargs = {**env_kwargs, "random_init": False, "render_mode": "rgb_array"}
        eval_env = make_vec_env(
            make_hip_ankle_gait_env,
            n_envs=1,
            seed=args.seed + 100,
            env_kwargs=eval_kwargs,
        )
        eval_env = VecNormalize(
            eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0
        )
        eval_env.training = False
        callbacks.append(
            WalkingVideoCallback(
                eval_env=eval_env,
                output_dir=args.log_dir / "videos",
                every_steps=args.video_every,
                seconds=args.video_seconds,
                filename_prefix="exo_hip_ankle",
            )
        )
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=True)
        model.save(str(args.log_dir / "final_model"))
        env.save(str(args.log_dir / "final_env.pkl"))
        print(f"[+] Saved policy: {args.log_dir / 'final_model.zip'}")
    except KeyboardInterrupt:
        model.save(str(args.log_dir / "interrupted_model"))
        env.save(str(args.log_dir / "interrupted_env.pkl"))
        print("[!] Interrupted; saved policy and observation statistics.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
