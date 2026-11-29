import os
import mujoco
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

# Test with MSHumanSquatEnv logic
xml_path = os.path.abspath("MS-Human-700-Phase2.xml")
env = MSHumanSquatEnv(xml_path=xml_path, task_type="cyclic")
policy = PPO.load("ms_human_squat_ppo.zip", device="cpu")

print(f"Model nu: {env.model.nu}")
obs, _ = env.reset(seed=42)

# Overwrite phase_offset to 0 so it starts from top
env.phase_offset = 0.0
env.data.qpos[env.j_knee_r] = 0.0
env.data.qpos[env.j_knee_l] = 0.0
env.data.qpos[env.j_hip_r] = 0.0
env.data.qpos[env.j_hip_l] = 0.0
env.data.qpos[env.model.joint('pelvis_ty').qposadr[0]] = 0.0
mujoco.mj_forward(env.model, env.data)

knee_angles = []
pelvis_heights = []

for s in range(300):
    obs = env._get_obs()
    # Predict action for 100 legs
    leg_action, _ = policy.predict(obs, deterministic=True)
    
    # 578 actions: 100 legs + 478 torso at low baseline tone
    torso_action = np.full(478, -0.95, dtype=np.float32) # maps to ( -0.95 + 1 ) / 2 = 0.025 (resting tone)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, r, term, trunc, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(env.data.xpos[1, 2])

print(f"Test with resting torso tone:")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Min Pelvis Height: {np.min(pelvis_heights):.3f} m")
print(f"Max Pelvis Height: {np.max(pelvis_heights):.3f} m")
print(f"Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
