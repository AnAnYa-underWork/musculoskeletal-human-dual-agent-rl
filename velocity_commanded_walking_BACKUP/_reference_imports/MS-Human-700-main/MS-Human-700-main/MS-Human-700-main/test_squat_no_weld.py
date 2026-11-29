import os
import mujoco
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

# Create XML without heel welds
with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

xml_no_weld = xml.replace('<weld name="weld_calcn_r" body1="calcn_r" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_no_weld = xml_no_weld.replace('<weld name="weld_calcn_l" body1="calcn_l" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

tmp_xml = "scratch_no_weld.xml"
with open(tmp_xml, "w") as f:
    f.write(xml_no_weld)

env = MSHumanSquatEnv(xml_path=tmp_xml, task_type="cyclic")
model = PPO.load("ms_human_squat_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
knee_angles = []
pelvis_heights = []
foot_slip = []

for s in range(300):
    leg_action, _ = model.predict(obs, deterministic=True)
    torso_action = np.full(478, -1.0, dtype=np.float32)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, reward, terminated, truncated, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(env.data.xpos[1, 2])
    
    # Check if heel slipped
    calcn_z = env.data.xpos[env.model.body("calcn_r").id, 2]
    calcn_x = env.data.xpos[env.model.body("calcn_r").id, 0]
    foot_slip.append((calcn_x, calcn_z))
    
    if terminated:
        print(f"Terminated early at step {s}")
        break

print(f"Simulation Without Heel Welds:")
print(f"Total Steps Completed: {len(knee_angles)}/300")
print(f"Max Knee Flexion: {np.rad2deg(np.max(knee_angles)):.2f} deg")
print(f"Min Pelvis Height: {np.min(pelvis_heights):.3f} m")
print(f"Max Pelvis Height: {np.max(pelvis_heights):.3f} m")

if os.path.exists(tmp_xml):
    os.remove(tmp_xml)
