import os
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from train_unlocked_tilt import UnlockedTiltEnv

env = UnlockedTiltEnv()
policy = PPO.load("ms_human_squat_unlocked_tilt_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
frames = []
knee_angles = []
tilts = []
pelvis_heights = []

print("Rendering policy trained with UNLOCKED TILT...")
for s in range(300):
    action, _ = policy.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    knee_angles.append(info['knee_angle'])
    tilts.append(np.rad2deg(info['pelvis_tilt']))
    pelvis_heights.append(info['pelvis_z'])
    
    frame = env.render()
    frames.append(frame)
    if terminated or truncated:
        print(f"Episode terminated at step {s}")
        break

gif_path = "unlocked_tilt_trained_squat.gif"
imageio.mimsave(gif_path, frames, fps=30)
print(f"[SUCCESS] Saved GIF to: {gif_path}")
print(f"Total Frames: {len(frames)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Pelvis Tilt Range: {np.min(tilts):.2f} deg to {np.max(tilts):.2f} deg")
print(f"Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
