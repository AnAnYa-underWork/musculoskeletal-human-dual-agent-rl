import os
import time
import mujoco
import numpy as np

# Create test XML with torso tendons and muscles
with open("MS-Human-700-WeldedFeet.xml", "r") as f:
    xml = f.read()

torso_includes = """
  <include file="Tendon/Tendon_Torso.xml" />
  <include file="Muscle/Muscle_Torso.xml" />
"""
xml_phase2 = xml.replace("</mujoco>", torso_includes + "\n</mujoco>")

phase2_xml_path = "MS-Human-700-Phase2.xml"
with open(phase2_xml_path, "w") as f:
    f.write(xml_phase2)

print(f"Created {phase2_xml_path}!")

model = mujoco.MjModel.from_xml_path(phase2_xml_path)
data = mujoco.MjData(model)

print(f"Phase 2 Model: nq={model.nq}, nv={model.nv}, nu (muscles)={model.nu}")

# Benchmark 2000 steps
t0 = time.time()
n_steps = 2000
for _ in range(n_steps):
    data.ctrl[:] = np.random.uniform(0.1, 0.5, size=model.nu)
    mujoco.mj_step(model, data)
t1 = time.time()

fps = n_steps / (t1 - t0)
print(f"Benchmark: {n_steps} steps took {t1 - t0:.2f}s -> {fps:.1f} steps/second")
