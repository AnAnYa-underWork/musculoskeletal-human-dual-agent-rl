"""Clean MuJoCo MP4 trial renderer preserving original Sit-to-Stand camera & style."""

import copy
import os
from typing import Any, Dict, List, Optional
import imageio
import numpy as np

from agent import PPOAgent
from environment import MSHumanWalkingEnv


def render_walking_trial(
    config: Dict[str, Any],
    output_mp4: str,
    checkpoint_path: Optional[str] = None,
    command_velocity: Optional[float] = 0.50,
    max_steps: int = 300,
    seed: int = 42,
    fps: int = 30,
    policy_mode: str = "trained",
    deterministic: bool = True,
    schedule: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """
    Render a clean MuJoCo simulation video (no text overlays) to MP4 and return trial metadata.
    policy_mode: 'trained', 'random', or 'zero_idle'
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
    render_cfg = copy.deepcopy(config)
    render_cfg["environment"]["max_episode_steps"] = max_steps
    if schedule is not None:
        render_cfg["command"]["mode"] = "schedule"
        render_cfg["command"]["schedule"] = schedule
        render_cfg["command"]["allow_mid_episode_change"] = True
        cmd_override = None
    else:
        render_cfg["command"]["mode"] = "fixed"
        render_cfg["command"]["allow_mid_episode_change"] = False
        cmd_override = command_velocity

    env = MSHumanWalkingEnv(config=render_cfg, render_mode="rgb_array")
    agent = None
    if policy_mode == "trained" and checkpoint_path is not None:
        agent, _ = PPOAgent.load(checkpoint_path, device=str(config.get("device", "auto")))

    obs, _ = env.reset(
        seed=seed,
        options={"command_velocity": cmd_override} if cmd_override is not None else None,
    )
    rng = np.random.default_rng(seed + 123)

    frames: List[np.ndarray] = []
    # Capture initial frame
    frames.append(env.render())

    vx_list, cmd_list, rew_list = [], [], []
    term_reason = "time_limit"
    terminated = False

    for _ in range(max_steps):
        if policy_mode == "random":
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        elif policy_mode == "zero_idle" or agent is None:
            action = np.full(env.action_space.shape, -0.84, dtype=np.float32)  # ~0.08 tonic bias
        else:
            action, _, _ = agent.select_action(obs, deterministic=deterministic, update_rms=False)

        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())

        vx_list.append(float(info["actual_vx"]))
        cmd_list.append(float(info["command_velocity"]))
        rew_list.append(float(reward))

        if terminated or truncated:
            term_reason = str(info.get("termination_reason", "unknown"))
            break

    final_pelvis_x = float(info["pelvis_x"]) if vx_list else 0.0
    env.close()

    imageio.mimsave(output_mp4, frames, fps=fps, macro_block_size=1)

    return {
        "video_file": os.path.basename(output_mp4),
        "video_path": os.path.abspath(output_mp4),
        "policy_mode": policy_mode,
        "checkpoint": checkpoint_path or "none",
        "command_velocity": str(command_velocity if schedule is None else "schedule"),
        "frames_recorded": len(frames),
        "steps_completed": len(vx_list),
        "duration_s": round(len(vx_list) * float(render_cfg["environment"].get("frame_skip", 5)) * 0.002, 2),
        "mean_actual_vx": round(float(np.mean(vx_list)) if vx_list else 0.0, 4),
        "vel_mae": round(float(np.mean(np.abs(np.array(vx_list) - np.array(cmd_list)))) if vx_list else 0.0, 4),
        "distance_x_m": round(final_pelvis_x, 4),
        "total_reward": round(float(np.sum(rew_list)) if rew_list else 0.0, 2),
        "terminated_early": bool(terminated),
        "termination_reason": term_reason,
    }
