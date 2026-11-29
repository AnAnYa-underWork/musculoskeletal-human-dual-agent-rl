import os
import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

unlocked_xml_path = os.path.abspath("MS-Human-700-TrainUnlockedTilt.xml")

class TightUprightEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, frame_skip=5, max_episode_steps=500):
        super().__init__()
        self.xml_path = unlocked_xml_path
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.j_knee_r = self.model.joint('knee_angle_r').qposadr[0]
        self.j_knee_l = self.model.joint('knee_angle_l').qposadr[0]
        self.j_hip_r = self.model.joint('hip_flexion_r').qposadr[0]
        self.j_hip_l = self.model.joint('hip_flexion_l').qposadr[0]
        self.j_ankle_r = self.model.joint('ankle_angle_r').qposadr[0]
        self.j_ankle_l = self.model.joint('ankle_angle_l').qposadr[0]
        self.j_tilt = self.model.joint('pelvis_tilt').qposadr[0]
        self.j_height = self.model.joint('pelvis_ty').qposadr[0]
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 8
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.step_count = 0
        self.dt = self.model.opt.timestep * self.frame_skip
        self.stand_height = 0.95
        self.target_squat_height = 0.58
        self.phase_offset = 0.0

    def _get_target_targets(self):
        cycle_time = 3.0
        t = self.step_count * self.dt
        phase = (2.0 * np.pi * t) / cycle_time + self.phase_offset
        factor = 0.5 * (1.0 - np.cos(phase))
        
        target_knee = 1.25 * factor
        target_hip = 0.95 * factor
        target_ankle = -0.35 * factor
        target_h = self.stand_height - (self.stand_height - self.target_squat_height) * factor
        # Slight natural forward lean during squat descent (-0.12 rad = -7 deg)
        target_tilt = -0.12 * factor
        return target_knee, target_hip, target_ankle, target_h, target_tilt, phase

    def _get_obs(self):
        qpos = self.data.qpos.flat.copy()
        qvel = self.data.qvel.flat.copy()
        target_knee, target_hip, target_ankle, target_h, target_tilt, phase = self._get_target_targets()
        current_h = self.data.xpos[1, 2]
        height_error = current_h - target_h
        
        obs = np.concatenate([
            qpos, qvel,
            np.array([target_knee, target_hip, target_ankle, target_h,
                      height_error, np.sin(phase), np.cos(phase), current_h], dtype=np.float32)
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
        
        target_knee, target_hip, target_ankle, target_h, target_tilt, _ = self._get_target_targets()
        self.data.qpos[self.j_knee_r] = target_knee
        self.data.qpos[self.j_knee_l] = target_knee
        self.data.qpos[self.j_hip_r] = target_hip
        self.data.qpos[self.j_hip_l] = target_hip
        self.data.qpos[self.j_ankle_r] = target_ankle
        self.data.qpos[self.j_ankle_l] = target_ankle
        self.data.qpos[self.j_height] = -(self.stand_height - target_h) * 0.9
        self.data.qpos[self.j_tilt] = target_tilt
        
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        muscle_ctrl = np.clip((action + 1.0) / 2.0, 0.0, 1.0)
        self.data.ctrl[:] = muscle_ctrl
        
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            
        obs = self._get_obs()
        pelvis_x = self.data.xpos[1, 0]
        pelvis_y = self.data.xpos[1, 1]
        pelvis_z = self.data.xpos[1, 2]
        
        target_knee, target_hip, target_ankle, target_h, target_tilt, _ = self._get_target_targets()
        knee_r = self.data.qpos[self.j_knee_r]
        knee_l = self.data.qpos[self.j_knee_l]
        hip_r = self.data.qpos[self.j_hip_r]
        hip_l = self.data.qpos[self.j_hip_l]
        ankle_r = self.data.qpos[self.j_ankle_r]
        ankle_l = self.data.qpos[self.j_ankle_l]
        tilt = self.data.qpos[self.j_tilt]
        
        # 1. Joint tracking
        knee_err = 0.5 * ((knee_r - target_knee)**2 + (knee_l - target_knee)**2)
        hip_err = 0.5 * ((hip_r - target_hip)**2 + (hip_l - target_hip)**2)
        ankle_err = 0.5 * ((ankle_r - target_ankle)**2 + (ankle_l - target_ankle)**2)
        r_joints = np.exp(-4.0 * (knee_err + hip_err + 0.5 * ankle_err))
        
        # 2. Height tracking
        r_height = np.exp(-10.0 * ((pelvis_z - target_h)**2))
        
        # 3. Precision Upright Posture Reward (Targeted tilt: perfectly upright or slight forward lean)
        tilt_err = tilt - target_tilt
        r_upright = np.exp(-30.0 * (tilt_err ** 2))
        # Extra severe penalty if leaning backward (tilt > 0.02 rad = 1.1 deg)
        if tilt > 0.02:
            r_upright *= np.exp(-40.0 * ((tilt - 0.02)**2))
            
        # 4. Position stability & effort
        r_pos = np.exp(-5.0 * (pelvis_x**2 + pelvis_y**2))
        r_effort = -0.01 * np.mean(muscle_ctrl ** 2)
        
        knee_r_z = self.data.xpos[self.model.body("tibia_r").id, 2]
        knee_l_z = self.data.xpos[self.model.body("tibia_l").id, 2]
        is_kneeling = (knee_r_z < 0.20) or (knee_l_z < 0.20)
        
        # Strict fall boundaries: backward tilt > 0.12 rad (6.8 deg) terminates!
        is_backward_fall = tilt > 0.12
        is_forward_fall = tilt < -0.45
        is_above_fall = pelvis_z > 0.35
        is_below_jump = pelvis_z < 1.35
        is_alive = (not is_backward_fall) and (not is_forward_fall) and is_above_fall and is_below_jump and (not is_kneeling)
        
        r_alive = 1.0 if is_alive else 0.0
        
        reward = float(2.5 * r_joints + 1.5 * r_height + 4.0 * r_upright + 0.5 * r_pos + r_effort + r_alive)
        if is_backward_fall:
            reward -= 25.0
        if is_kneeling:
            reward -= 20.0
            
        terminated = bool(not is_alive)
        truncated = bool(self.step_count >= self.max_episode_steps)
        
        info = {
            "knee_angle": 0.5 * (knee_r + knee_l),
            "pelvis_tilt": tilt,
            "pelvis_z": pelvis_z,
            "target_tilt": target_tilt
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if not hasattr(self, "_renderer") or self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()


if __name__ == "__main__":
    def make_env_fn(rank):
        def _init():
            env = TightUprightEnv()
            env.reset(seed=rank)
            return env
        return _init

    num_cpu = 8
    print(f"[INFO] Launching {num_cpu} CPU environments for Precision Upright Training...")
    vec_env = SubprocVecEnv([make_env_fn(i) for i in range(num_cpu)])
    
    # Load previous unlocked checkpoint to fine-tune directly
    init_model_path = "ms_human_squat_unlocked_tilt_ppo.zip"
    if os.path.exists(init_model_path):
        print(f"[INFO] Fine-tuning from existing checkpoint: {init_model_path}")
        model = PPO.load(init_model_path, env=vec_env, device="cpu", learning_rate=1.5e-4, ent_coef=0.002)
    else:
        print("[INFO] Creating fresh PPO policy...")
        model = PPO(policy="MlpPolicy", env=vec_env, learning_rate=2e-4, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.002, verbose=1, device="cpu")
        
    timesteps = 120000
    print(f"[INFO] Training for {timesteps} timesteps to eliminate backward tilt...")
    model.learn(total_timesteps=timesteps)
    
    final_save_path = "ms_human_squat_perfect_upright_ppo"
    model.save(final_save_path)
    print(f"[SUCCESS] Saved precision upright policy to: {final_save_path}.zip")
    vec_env.close()
