import os
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from finetune_upright import TightUprightEnv

env = TightUprightEnv()
policy_path = "ms_human_squat_perfect_upright_ppo.zip"
print(f"[INFO] Loading fine-tuned policy: {policy_path}")
policy = PPO.load(policy_path, device="cpu")

obs, _ = env.reset(seed=42)
frames = []
knee_angles = []
tilts = []
pelvis_heights = []

print("[INFO] Rendering precision upright squat simulation...")
for s in range(300):
    action, _ = policy.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    knee_angles.append(info['knee_angle'])
    tilts.append(np.rad2deg(info['pelvis_tilt']))
    pelvis_heights.append(info['pelvis_z'])
    
    frame = env.render()
    frames.append(frame)
    if terminated or truncated:
        print(f"Terminated at step {s}")
        break

gif_path = "phase2_perfect_upright_squat.gif"
imageio.mimsave(gif_path, frames, fps=30)
print(f"[SUCCESS] Saved GIF to: {gif_path}")

try:
    mp4_path = "phase2_perfect_upright_squat.mp4"
    imageio.mimsave(mp4_path, frames, fps=30)
    print(f"[SUCCESS] Saved MP4 to: {mp4_path}")
except Exception as e:
    print(f"Could not save MP4: {e}")

print(f"Total Frames: {len(frames)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Pelvis Tilt Range: {np.min(tilts):.2f} deg to {np.max(tilts):.2f} deg")
print(f"Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
