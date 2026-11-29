"""Custom Gymnasium environment for Velocity-Commanded Walking on MS-Human-700."""

import os
from typing import Any, Dict, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from environment.model_builder import build_walking_xml, prepare_model_for_render
from environment.command_generator import VelocityCommandGenerator
from environment.observation import ObservationBuilder
from environment.reward import WalkingRewardCalculator
from environment.termination import TerminationChecker


_MODEL_CACHE: Dict[str, mujoco.MjModel] = {}


class MSHumanWalkingEnv(gym.Env):
    """
    Velocity-Commanded Musculoskeletal Walking Environment using MS-Human-700
    (578 continuous Hill-type muscle actuators, 36 kinematic DoFs).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, config: Optional[Dict[str, Any]] = None, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.config = config or {}
        self.render_mode = render_mode
        env_cfg = self.config.get("environment", {})

        model_dir = env_cfg.get("model_dir", "assets/musculoskeletal_model")
        xml_name = env_cfg.get("xml_file", "MS-Human-700-Walking.xml")
        xml_path = os.path.abspath(os.path.join(model_dir, xml_name))
        if not os.path.exists(xml_path):
            xml_path = build_walking_xml(model_dir=model_dir, target_xml=xml_name)

        self.xml_path = xml_path
        if self.xml_path not in _MODEL_CACHE:
            _MODEL_CACHE[self.xml_path] = mujoco.MjModel.from_xml_path(self.xml_path)
        self.model = _MODEL_CACHE[self.xml_path]
        self.data = mujoco.MjData(self.model)

        self.frame_skip = int(env_cfg.get("frame_skip", 5))
        self.max_episode_steps = int(env_cfg.get("max_episode_steps", 500))
        self.dt = float(self.model.opt.timestep) * self.frame_skip

        self.action_smoothing = float(env_cfg.get("action_smoothing", 0.25))
        self.init_ctrl_bias = float(env_cfg.get("init_ctrl_bias", 0.08))
        self.init_noise_std = float(env_cfg.get("init_noise_std", 0.02))
        self.render_width = int(env_cfg.get("render_width", 640))
        self.render_height = int(env_cfg.get("render_height", 480))
        self.camera_name = env_cfg.get("camera_name", "record_camera")
        # Optional assessment capture: retain one real training rollout through
        # its first non-time-limit termination for a policy-driven failure clip.
        self.capture_training_failure = bool(env_cfg.get("capture_training_failure", False))
        self._episode_capture_frames = []
        self._completed_failure_frames = None
        self._failure_capture_complete = False
        self._failure_capture_error = None

        # Continuous action space matching verified model.nu (578)
        self.n_actuators = int(self.model.nu)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy().astype(np.float32)
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy().astype(np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_actuators,), dtype=np.float32
        )

        # Modular sub-components
        obs_cfg = self.config.get("observation", {})
        self.obs_builder = ObservationBuilder(
            model=self.model,
            include_muscle_states=bool(obs_cfg.get("include_muscle_states", True)),
            include_prev_action=bool(obs_cfg.get("include_prev_action", False)),
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_builder.obs_dim,), dtype=np.float32
        )

        cmd_cfg = self.config.get("command", {})
        self.command_gen = VelocityCommandGenerator(
            min_velocity=float(cmd_cfg.get("min_velocity", 0.20)),
            max_velocity=float(cmd_cfg.get("max_velocity", 0.80)),
            mode=str(cmd_cfg.get("mode", "random")),
            fixed_velocity=float(cmd_cfg.get("fixed_velocity", 0.50)),
            discrete_velocities=cmd_cfg.get("discrete_velocities", [0.20, 0.30, 0.50, 0.70, 0.80]),
            change_interval_steps=int(cmd_cfg.get("change_interval_steps", 200)),
            schedule=cmd_cfg.get("schedule"),
        )
        self.allow_mid_episode_change = bool(cmd_cfg.get("allow_mid_episode_change", False))

        self.reward_calc = WalkingRewardCalculator(self.config.get("reward", {}))
        self.term_checker = TerminationChecker(self.config.get("termination", {}))

        # Joint indices for evaluation logging
        self.j_hip_r = self.model.joint("hip_flexion_r").qposadr[0]
        self.j_knee_r = self.model.joint("knee_angle_r").qposadr[0]
        self.j_ankle_r = self.model.joint("ankle_angle_r").qposadr[0]
        self.j_hip_l = self.model.joint("hip_flexion_l").qposadr[0]
        self.j_knee_l = self.model.joint("knee_angle_l").qposadr[0]
        self.j_ankle_l = self.model.joint("ankle_angle_l").qposadr[0]

        self._rng = np.random.default_rng(0)
        self.step_count = 0
        self.prev_action = np.zeros(self.n_actuators, dtype=np.float32)
        self.prev_muscle_ctrl = np.full(self.n_actuators, self.init_ctrl_bias, dtype=np.float32)
        self._renderer: Optional[mujoco.Renderer] = None
        self.current_command = 0.0

    def _map_action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        """Clip policy action in [-1, 1], smooth optionally, and map to [ctrl_low, ctrl_high]."""
        clipped = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_ctrl = self.ctrl_low + 0.5 * (clipped + 1.0) * (self.ctrl_high - self.ctrl_low)
        alpha = self.action_smoothing
        if alpha > 0.0:
            ctrl = (1.0 - alpha) * raw_ctrl + alpha * self.prev_muscle_ctrl
        else:
            ctrl = raw_ctrl
        return np.clip(ctrl, self.ctrl_low, self.ctrl_high).astype(np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.step_count = 0
        self.reward_calc.reset()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # Small standing posture initialization with optional mild walking-ready bias
        options = options or {}
        if self.init_noise_std > 0.0:
            # Perturb lower-limb flexion/ankle gently while keeping pelvis upright
            for jname in ["hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l"]:
                adr = self.model.joint(jname).qposadr[0]
                lo, hi = self.model.jnt_range[self.model.joint(jname).id]
                val = self.data.qpos[adr] + self._rng.normal(0.0, self.init_noise_std)
                self.data.qpos[adr] = float(np.clip(val, lo, hi))

        self.data.ctrl[:] = self.init_ctrl_bias
        if self.model.na > 0:
            self.data.act[:] = self.init_ctrl_bias

        mujoco.mj_forward(self.model, self.data)

        self.prev_action = np.full(self.n_actuators, 2.0 * self.init_ctrl_bias - 1.0, dtype=np.float32)
        self.prev_muscle_ctrl = np.full(self.n_actuators, self.init_ctrl_bias, dtype=np.float32)

        override_v = options.get("command_velocity", None)
        self.current_command = self.command_gen.reset(self._rng, override_velocity=override_v)

        obs, diag = self.obs_builder.build(self.data, self.current_command, self.prev_action)
        if self.capture_training_failure and not self._failure_capture_complete:
            self._episode_capture_frames = []
            self._capture_frame()
        info = {
            "command_velocity": self.current_command,
            "obs_dim": self.obs_builder.obs_dim,
            "action_dim": self.n_actuators,
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        self.current_command = self.command_gen.step(
            self.step_count, self._rng, allow_mid_episode_change=self.allow_mid_episode_change
        )

        muscle_ctrl = self._map_action_to_ctrl(action)
        self.data.ctrl[:] = muscle_ctrl

        try:
            for _ in range(self.frame_skip):
                mujoco.mj_step(self.model, self.data)
            sim_ok = True
        except mujoco.FatalError:
            sim_ok = False

        obs, diag = self.obs_builder.build(self.data, self.current_command, self.prev_action)
        kin = diag["kinematics"]
        con = diag["contacts"]

        if sim_ok:
            terminated, term_reason = self.term_checker.check(self.data, kin, con)
        else:
            terminated, term_reason = True, "simulation_instability"

        truncated = bool((not terminated) and (self.step_count >= self.max_episode_steps))
        if truncated:
            term_reason = "time_limit"

        reward, reward_components = self.reward_calc.compute(
            v_commanded=self.current_command,
            kinematics=kin,
            contacts=con,
            muscle_ctrl=muscle_ctrl,
            prev_muscle_ctrl=self.prev_muscle_ctrl,
            terminated=terminated,
            joint_vel=self.data.qvel,
        )

        self.prev_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.prev_muscle_ctrl = muscle_ctrl

        pelvis_pos = kin["pelvis_pos"]
        lin_vel = kin["pelvis_lin_vel"]
        info: Dict[str, Any] = {
            "step": self.step_count,
            "sim_time": self.step_count * self.dt,
            "command_velocity": float(self.current_command),
            "actual_vx": float(lin_vel[0]),
            "actual_vy": float(lin_vel[1]),
            "actual_vz": float(lin_vel[2]),
            "pelvis_x": float(pelvis_pos[0]),
            "pelvis_y": float(pelvis_pos[1]),
            "pelvis_z": float(pelvis_pos[2]),
            "pelvis_tilt": float(kin["tilt"]),
            "pelvis_roll": float(kin["roll"]),
            "pelvis_yaw": float(kin["yaw"]),
            "hip_r": float(self.data.qpos[self.j_hip_r]),
            "knee_r": float(self.data.qpos[self.j_knee_r]),
            "ankle_r": float(self.data.qpos[self.j_ankle_r]),
            "hip_l": float(self.data.qpos[self.j_hip_l]),
            "knee_l": float(self.data.qpos[self.j_knee_l]),
            "ankle_l": float(self.data.qpos[self.j_ankle_l]),
            "r_contact": float(con["r_contact"]),
            "l_contact": float(con["l_contact"]),
            "r_force": float(con["r_total_force"]),
            "l_force": float(con["l_total_force"]),
            "r_foot_x": float(kin["r_foot_x"]),
            "l_foot_x": float(kin["l_foot_x"]),
            "mean_muscle_act": float(np.mean(muscle_ctrl)),
            "max_muscle_act": float(np.max(muscle_ctrl)),
            "leg_muscle_act": float(np.mean(muscle_ctrl[:100])),
            "control_effort": float(np.mean(muscle_ctrl ** 2)),
            "step_transitions": int(self.reward_calc.step_transitions),
            "termination_reason": term_reason,
            "reward_components": reward_components,
        }
        if self.capture_training_failure and not self._failure_capture_complete:
            self._capture_frame()
            if terminated and term_reason not in ("time_limit", "healthy"):
                self._completed_failure_frames = self._episode_capture_frames
                self._episode_capture_frames = []
                self._failure_capture_complete = True
        return obs, reward, terminated, truncated, info

    def _capture_frame(self) -> None:
        """Append one rendered state while the first failure clip is pending."""
        if len(self._episode_capture_frames) >= 240:
            return
        try:
            self._episode_capture_frames.append(self.render())
        except Exception as exc:
            self._failure_capture_error = f"{type(exc).__name__}: {exc}"
            self.capture_training_failure = False

    def pop_completed_failure_frames(self):
        """Return and clear the captured frames from the first actual failure."""
        frames = self._completed_failure_frames
        self._completed_failure_frames = None
        return frames

    def set_command_config(
        self,
        min_velocity: float,
        max_velocity: float,
        allow_mid_episode_change: bool = False,
        mode: Optional[str] = None,
    ) -> None:
        """Update velocity command range dynamically (used by curriculum stages)."""
        self.command_gen.set_range(min_velocity, max_velocity)
        self.allow_mid_episode_change = bool(allow_mid_episode_change)
        if mode is not None:
            self.command_gen.mode = mode

    def render(self) -> np.ndarray:
        if self._renderer is None:
            prepare_model_for_render(self.model)
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        cam = self.camera_name if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name) >= 0 else -1
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()
