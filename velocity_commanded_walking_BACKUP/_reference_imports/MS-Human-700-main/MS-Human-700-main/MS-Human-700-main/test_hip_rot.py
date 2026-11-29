import os
import mujoco
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

# 1. Unlock pelvis_tilt with natural lumbar compliance
xml_test = xml.replace('<joint name="lock_pelvis_tilt" joint1="pelvis_tilt" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_test = xml_test.replace(
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0" damping="0" />',
    '<joint name="pelvis_tilt" pos="0 0 0" axis="0 0 1" limited="false" range="-1.5708 1.5708" armature="0.1" damping="15" stiffness="80" />'
)

# 2. Unlock subtalar joint
xml_test = xml_test.replace('<joint name="lock_subtalar_r" joint1="subtalar_angle_r" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_test = xml_test.replace('<joint name="lock_subtalar_l" joint1="subtalar_angle_l" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

# 3. Unlock hip rotation
xml_test = xml_test.replace('<joint name="lock_hip_rot_r" joint1="hip_rotation_r" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_test = xml_test.replace('<joint name="lock_hip_rot_l" joint1="hip_rotation_l" polycoef="0 0 0 0 0" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

test_xml_path = "scratch_test_hip_rot.xml"
with open(test_xml_path, "w") as f:
    f.write(xml_test)

env = MSHumanSquatEnv(xml_path=test_xml_path, task_type="cyclic")
model = PPO.load("ms_human_squat_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
knee_angles = []
pelvis_heights = []

for s in range(300):
    leg_action, _ = model.predict(obs, deterministic=True)
    torso_action = np.full(478, -1.0, dtype=np.float32)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, reward, terminated, truncated, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(env.data.xpos[1, 2])
    
    if terminated:
        print(f"Terminated at step {s}")
        break

print(f"--- RESULTS WITH UNLOCKED TILT + SUBTALAR + HIP ROTATION ---")
print(f"Completed steps: {len(knee_angles)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Pelvis Height Drop: {(np.max(pelvis_heights) - np.min(pelvis_heights))*100:.1f} cm")
print(f"Did it fall or terminate? {terminated}")

if os.path.exists(test_xml_path):
    os.remove(test_xml_path)
