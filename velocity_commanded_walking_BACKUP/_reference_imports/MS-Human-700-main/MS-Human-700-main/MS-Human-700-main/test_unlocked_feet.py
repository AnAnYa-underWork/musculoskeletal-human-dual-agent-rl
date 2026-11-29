import os
import mujoco
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

# Load Phase 2 XML
with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

# 1. Remove rigid heel welds
xml_test = xml.replace('<weld name="weld_calcn_r" body1="calcn_r" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_test = xml_test.replace('<weld name="weld_calcn_l" body1="calcn_l" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

# 2. Add high friction to floor (rubber mat: friction="2.5 0.1 0.1")
xml_test = xml_test.replace(
    '<geom name="floor" size="10 1 0.1" type="plane" material="grid_vis" />',
    '<geom name="floor" size="10 1 0.1" type="plane" material="grid_vis" friction="2.5 0.1 0.1" condim="4" />'
)

# 3. Add high friction to skin default class
xml_test = xml_test.replace(
    '<default class="skin">\n      <geom type="capsule" group="1" rgba="0.8 0.7 0.5 0.2" />\n    </default>',
    '<default class="skin">\n      <geom type="capsule" group="1" rgba="0.8 0.7 0.5 0.2" friction="2.5 0.1 0.1" condim="4" />\n    </default>'
)

test_xml_path = "scratch_test_unlocked_feet.xml"
with open(test_xml_path, "w") as f:
    f.write(xml_test)

print("Created test XML with UNLOCKED FEET (Contact Friction only)!")

env = MSHumanSquatEnv(xml_path=test_xml_path, task_type="cyclic")
model = PPO.load("ms_human_squat_ppo.zip", device="cpu")

obs, _ = env.reset(seed=42)
knee_angles = []
pelvis_heights = []
calcn_positions = []

for s in range(300):
    leg_action, _ = model.predict(obs, deterministic=True)
    torso_action = np.full(478, -1.0, dtype=np.float32)
    full_action = np.concatenate([leg_action, torso_action])
    
    obs, reward, terminated, truncated, info = env.step(full_action)
    knee_r = env.data.qpos[env.j_knee_r]
    knee_l = env.data.qpos[env.j_knee_l]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(env.data.xpos[1, 2])
    
    calcn_r_pos = env.data.xpos[env.model.body("calcn_r").id].copy()
    calcn_positions.append(calcn_r_pos)
    
    if terminated:
        print(f"Terminated at step {s}")
        break

calcn_arr = np.array(calcn_positions)
max_slip_x = np.max(np.abs(calcn_arr[:, 0] - calcn_arr[0, 0])) * 100.0 # in cm
max_slip_y = np.max(np.abs(calcn_arr[:, 1] - calcn_arr[0, 1])) * 100.0 # in cm
max_knee = np.rad2deg(np.max(knee_angles))
h_drop = (np.max(pelvis_heights) - np.min(pelvis_heights)) * 100.0

print(f"--- RESULTS WITH UNLOCKED FEET (Contact Friction Only) ---")
print(f"Completed steps: {len(knee_angles)}/300")
print(f"Max Knee Flexion: {max_knee:.2f} deg")
print(f"Pelvis Height Drop: {h_drop:.1f} cm")
print(f"Max Heel Slip (X): {max_slip_x:.2f} cm")
print(f"Max Heel Slip (Y): {max_slip_y:.2f} cm")
print(f"Did it fall or terminate? {terminated}")

if os.path.exists(test_xml_path):
    os.remove(test_xml_path)
