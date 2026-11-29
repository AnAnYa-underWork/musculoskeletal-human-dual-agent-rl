import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

class MSHumanSquatEnv(gym.Env):
    """
    Gymnasium environment for MS-Human-700 visual squatting task.
    Supports MS-Human-700-WeldedFeet.xml or MS-Human-700-Locomotion.xml.
    
    Uses Joint Trajectory Guidance (Hips, Knees, Ankles, Pelvis height) to train
    100 muscle actuators for realistic visual squatting.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path=None, frame_skip=5, max_episode_steps=500, task_type="cyclic", target_squat_height=0.58):
        super().__init__()
        
        if xml_path is None:
            welded_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
            loco_path = os.path.abspath("MS-Human-700-Locomotion.xml")
            xml_path = welded_path if os.path.exists(welded_path) else loco_path
            
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"MuJoCo XML file not found at: {xml_path}")
            
        self.xml_path = xml_path
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.task_type = task_type
        self.target_squat_height = target_squat_height
        self.phase_offset = 0.0
        
        # Load MuJoCo Model & Data
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Joint Indices for Guidance
        self.j_hip_r = self.model.joint('hip_flexion_r').qposadr[0]
        self.j_knee_r = self.model.joint('knee_angle_r').qposadr[0]
        self.j_ankle_r = self.model.joint('ankle_angle_r').qposadr[0]
        self.j_hip_l = self.model.joint('hip_flexion_l').qposadr[0]
        self.j_knee_l = self.model.joint('knee_angle_l').qposadr[0]
        self.j_ankle_l = self.model.joint('ankle_angle_l').qposadr[0]
        
        # Action space: [-1, 1] normalized actions mapped to muscle activation [0, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32
        )
        
        # Observation space computation
        obs_dim = self.model.nq + self.model.nv + 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        self.step_count = 0
        self.dt = self.model.opt.timestep * self.frame_skip
        self.stand_height = 0.95

    def _get_target_targets(self):
        cycle_time = 3.0
        t = self.step_count * self.dt
        phase = (2.0 * np.pi * t) / cycle_time + self.phase_offset
        
        if self.task_type == "static":
            target_knee = 1.15
            target_hip = 0.9
            target_ankle = -0.3
            target_h = self.target_squat_height
        else:
            # Deep cyclic squat trajectory
            factor = 0.5 * (1.0 - np.cos(phase)) # Cycles smoothly from 0.0 -> 1.0 -> 0.0
            target_knee = 1.25 * factor          # Deep Knee Flexion (0.0 -> 1.25 rad = 72 deg)
            target_hip = 0.95 * factor           # Deep Hip Flexion (0.0 -> 0.95 rad = 54 deg)
            target_ankle = -0.35 * factor        # Ankle Dorsiflexion (0.0 -> -0.35 rad)
            target_h = self.stand_height - (self.stand_height - self.target_squat_height) * factor
            
        return target_knee, target_hip, target_ankle, target_h, phase

    def _get_obs(self):
        qpos = self.data.qpos.flat.copy()
        qvel = self.data.qvel.flat.copy()
        
        target_knee, target_hip, target_ankle, target_h, phase = self._get_target_targets()
        current_h = self.data.xpos[1, 2]
        height_error = current_h - target_h
        
        sin_phase = np.sin(phase)
        cos_phase = np.cos(phase)
        
        obs = np.concatenate([
            qpos,
            qvel,
            np.array([
                target_knee, target_hip, target_ankle, target_h,
                height_error, sin_phase, cos_phase, current_h
            ], dtype=np.float32)
        ]).astype(np.float32)
        
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        
        if seed is not None:
            np.random.seed(seed)
            
        self.phase_offset = np.random.uniform(0.0, 2.0 * np.pi)
        
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0.25
        
        # Set initial qpos according to randomized phase to break standing local minimum
        target_knee, target_hip, target_ankle, target_h, _ = self._get_target_targets()
        self.data.qpos[self.j_knee_r] = target_knee
        self.data.qpos[self.j_knee_l] = target_knee
        self.data.qpos[self.j_hip_r] = target_hip
        self.data.qpos[self.j_hip_l] = target_hip
        self.data.qpos[self.j_ankle_r] = target_ankle
        self.data.qpos[self.j_ankle_l] = target_ankle
        self.data.qpos[self.model.joint('pelvis_ty').qposadr[0]] = -(self.stand_height - target_h) * 0.9

        
        mujoco.mj_forward(self.model, self.data)
        self.stand_height = 0.95
        
        obs = self._get_obs()
        return obs, {}


    def step(self, action):
        self.step_count += 1
        
        # Map normalized action [-1, 1] to muscle activation [0, 1]
        muscle_ctrl = np.clip((action + 1.0) / 2.0, 0.0, 1.0)
        self.data.ctrl[:] = muscle_ctrl
        
        # Advance physics simulation
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            
        obs = self._get_obs()
        
        pelvis_x = self.data.xpos[1, 0]
        pelvis_y = self.data.xpos[1, 1]
        pelvis_z = self.data.xpos[1, 2]
        
        target_knee, target_hip, target_ankle, target_h, _ = self._get_target_targets()
        
        # Current joint positions
        knee_r = self.data.qpos[self.j_knee_r]
        knee_l = self.data.qpos[self.j_knee_l]
        hip_r = self.data.qpos[self.j_hip_r]
        hip_l = self.data.qpos[self.j_hip_l]
        ankle_r = self.data.qpos[self.j_ankle_r]
        ankle_l = self.data.qpos[self.j_ankle_l]
        
        # 1. Joint Trajectory Tracking Reward (Knees, Hips, Ankles)
        knee_err = 0.5 * ((knee_r - target_knee)**2 + (knee_l - target_knee)**2)
        hip_err = 0.5 * ((hip_r - target_hip)**2 + (hip_l - target_hip)**2)
        ankle_err = 0.5 * ((ankle_r - target_ankle)**2 + (ankle_l - target_ankle)**2)
        
        r_joints = np.exp(-4.0 * (knee_err + hip_err + 0.5 * ankle_err))
        
        # 2. Height Tracking Reward
        height_err = abs(pelvis_z - target_h)
        r_height = np.exp(-10.0 * (height_err ** 2))
        
        # 3. Torso Upright Reward
        quat = self.data.qpos[3:7] # w, x, y, z
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        torso_up_z = 1.0 - 2.0 * (x**2 + y**2)
        r_upright = np.exp(-8.0 * ((1.0 - torso_up_z) ** 2))
        
        # 4. Position Drift Penalty
        r_pos = np.exp(-5.0 * (pelvis_x**2 + pelvis_y**2))
        
        # 5. Muscle Energy Penalty
        r_effort = -0.01 * np.mean(muscle_ctrl ** 2)
        
        # Knee ground collision check
        knee_r_z = self.data.xpos[self.model.body("tibia_r").id, 2]
        knee_l_z = self.data.xpos[self.model.body("tibia_l").id, 2]
        is_kneeling = (knee_r_z < 0.20) or (knee_l_z < 0.20)
        
        # 6. Survival Bonus
        is_upright = torso_up_z > 0.1
        is_above_fall = pelvis_z > 0.35
        is_below_jump = pelvis_z < 1.35
        r_alive = 1.0 if (is_upright and is_above_fall and is_below_jump and not is_kneeling) else 0.0
        
        # Total Weighted Reward
        reward = float(
            2.5 * r_joints + 1.5 * r_height + 1.0 * r_upright + 0.5 * r_pos + r_effort + r_alive
        )
        if is_kneeling:
            reward -= 20.0
            
        terminated = bool(not (is_upright and is_above_fall and is_below_jump and not is_kneeling))

        truncated = bool(self.step_count >= self.max_episode_steps)
        
        info = {
            "pelvis_z": pelvis_z,
            "target_z": target_h,
            "knee_angle": 0.5 * (knee_r + knee_l),
            "target_knee": target_knee,
            "height_error": height_err,
            "r_joints": r_joints,
            "r_height": r_height,
        }
        
        return obs, reward, terminated, truncated, info

    def render(self):
        if not hasattr(self, "_renderer") or self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()


if __name__ == "__main__":
    env = MSHumanSquatEnv()
    obs, _ = env.reset()
    print("MSHumanSquatEnv loaded successfully!")
    print(f"Action space (muscles): {env.action_space.shape[0]}")
    print(f"Observation space: {obs.shape[0]}")
    
    # Run 100 test steps with random muscle activations
    for s in range(100):
        action = env.action_space.sample()
        obs, r, term, trunc, info = env.step(action)
        if term:
            break
    print(f"100 steps executed! Final Knee Angle: {info['knee_angle']:.3f} rad (target: {info['target_knee']:.3f} rad)")
