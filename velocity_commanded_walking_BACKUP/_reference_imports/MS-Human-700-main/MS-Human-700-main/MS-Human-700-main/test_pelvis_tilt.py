import os
import mujoco
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

# Load Phase 2 XML
with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

# Test removing lock_pelvis_tilt
xml_test = xml.replace('<joint name="lock_pelvis_tilt" joint1="pelvis_tilt" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

# Also add natural lumbar stiffness and damping to pelvis_tilt joint:
# <joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0" damping="0" />
# replace with damping="15" stiffness="80"
xml_test = xml_test.replace(
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0" damping="0" />',
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0.1" damping="15" stiffness="80" />'
)

test_xml_path = "scratch_test_pelvis_tilt.xml"
with open(test_xml_path, "w") as f:
    f.write(xml_test)

env = MSHumanSquatEnv(xml_path=test_xml_path, task_type="cyclic")
model = PPO.load("ms_human_squat_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
knee_angles = []
pelvis_heights = []
pelvis_tilts = []

for s in range(300):
    leg_action, _ = model.predict(obs, deterministic=True)
    torso_action = np.full(478, -1.0, dtype=np.float32)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, reward, terminated, truncated, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(env.data.xpos[1, 2])
    
    # pelvis_tilt joint
    tilt_val = env.data.qpos[env.model.joint('pelvis_tilt').qposadr[0]]
    pelvis_tilts.append(tilt_val)
    
    if terminated:
        print(f"Terminated at step {s}")
        break

print(f"--- RESULTS WITH UNLOCKED PELVIS TILT (Natural Compliance) ---")
print(f"Completed steps: {len(knee_angles)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Pelvis Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
print(f"Pelvis Tilt Range: {np.rad2deg(np.min(pelvis_tilts)):.2f} deg to {np.rad2deg(np.max(pelvis_tilts)):.2f} deg")
print(f"Did it fall or terminate? {terminated}")

if os.path.exists(test_xml_path):
    os.remove(test_xml_path)
