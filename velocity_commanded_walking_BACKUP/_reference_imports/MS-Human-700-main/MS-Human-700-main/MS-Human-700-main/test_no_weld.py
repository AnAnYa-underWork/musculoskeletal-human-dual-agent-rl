import os
import mujoco
import numpy as np

with open("MS-Human-700-Phase2.xml", "r") as f:
    xml = f.read()

# Remove heel welds
xml_no_weld = xml.replace('<weld name="weld_calcn_r" body1="calcn_r" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')
xml_no_weld = xml_no_weld.replace('<weld name="weld_calcn_l" body1="calcn_l" solimp="0.999 0.999 0.001" solref="0.001 1" />', '')

m = mujoco.MjModel.from_xml_string(xml_no_weld)
d = mujoco.MjData(m)

mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)

# Step physics 500 steps under gravity
for _ in range(500):
    mujoco.mj_step(m, d)

print("Without heel weld:")
print(f"Pelvis pos: {d.xpos[1]}")
print(f"Calcn_r pos: {d.xpos[m.body('calcn_r').id]}")
print(f"Calcn_l pos: {d.xpos[m.body('calcn_l').id]}")
