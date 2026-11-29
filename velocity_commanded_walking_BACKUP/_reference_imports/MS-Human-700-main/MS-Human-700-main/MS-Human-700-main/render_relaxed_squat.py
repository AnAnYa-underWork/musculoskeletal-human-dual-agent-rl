import os
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

# Read current Phase 2 XML
with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

# 1. Unlock pelvis_tilt and add natural lumbar compliance
xml_unlocked = xml.replace('<joint name="lock_pelvis_tilt" joint1="pelvis_tilt" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_unlocked = xml_unlocked.replace(
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0" damping="0" />',
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0.1" damping="15" stiffness="80" />'
)

# 2. Unlock subtalar foot joint (pronation/supination)
xml_unlocked = xml_unlocked.replace('<joint name="lock_subtalar_r" joint1="subtalar_angle_r" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_unlocked = xml_unlocked.replace('<joint name="lock_subtalar_l" joint1="subtalar_angle_l" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

unlocked_xml_path = "MS-Human-700-Phase2-Relaxed.xml"
with open(unlocked_xml_path, "w") as f:
    f.write(xml_unlocked)

print(f"Saved {unlocked_xml_path} with unlocked pelvis_tilt and foot subtalar joints!")

env = MSHumanSquatEnv(xml_path=unlocked_xml_path, task_type="cyclic")
model = PPO.load("ms_human_squat_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
frames = []
knee_angles = []
tilts = []

for s in range(300):
    leg_action, _ = model.predict(obs, deterministic=True)
    torso_action = np.full(478, -1.0, dtype=np.float32)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, reward, terminated, truncated, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    tilt_deg = np.rad2deg(env.data.qpos[env.model.joint('pelvis_tilt').qposadr[0]])
    tilts.append(tilt_deg)
    
    frame = env.render()
    frames.append(frame)
    if terminated or truncated:
        break

gif_path = "phase2_relaxed_squat.gif"
imageio.mimsave(gif_path, frames, fps=30)
print(f"[SUCCESS] Saved relaxed squat video to: {gif_path}")
print(f"Frames: {len(frames)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Max Forward Torso Tilt: {np.max(tilts):.2f} deg")
