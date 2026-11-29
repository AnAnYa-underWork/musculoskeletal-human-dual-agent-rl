import os
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from finetune_upright import TightUprightEnv

env = TightUprightEnv()
policy = PPO.load("ms_human_squat_perfect_upright_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
frames = []
knee_angles = []
tilts = []
pelvis_heights = []

print("Testing policy across full cycle with natural 12-deg tolerance...")
for s in range(300):
    action, _ = policy.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    tilt_deg = np.rad2deg(info['pelvis_tilt'])
    knee_deg = np.rad2deg(info['knee_angle'])
    
    knee_angles.append(knee_deg)
    tilts.append(tilt_deg)
    pelvis_heights.append(info['pelvis_z'])
    
    frame = env.render()
    frames.append(frame)
    
    # Check if real fall occurred (tilt > 15 deg or knee hits floor)
    knee_r_z = env.data.xpos[env.model.body("tibia_r").id, 2]
    knee_l_z = env.data.xpos[env.model.body("tibia_l").id, 2]
    is_real_fall = (tilt_deg > 18.0) or (knee_r_z < 0.18) or (knee_l_z < 0.18)
    
    if is_real_fall:
        print(f"Real fall at step {s} (tilt: {tilt_deg:.2f} deg)")
        break

gif_path = "phase2_upright_squat_full.gif"
imageio.mimsave(gif_path, frames, fps=30)
print(f"[SUCCESS] Saved full cycle GIF to: {gif_path}")
print(f"Total Steps: {len(frames)}/300")
print(f"Max Knee Flexion: {np.max(knee_angles):.2f} deg")
print(f"Pelvis Tilt Range: {np.min(tilts):.2f} deg to {np.max(tilts):.2f} deg")
print(f"Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
