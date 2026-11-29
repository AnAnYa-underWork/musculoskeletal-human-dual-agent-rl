import mujoco
import os

xml_path = "MS-Human-700-WeldedFeet.xml"
with open(xml_path, "r") as f:
    xml = f.read()

torso_includes = """
  <include file="Tendon/Tendon_Torso.xml" />
  <include file="Muscle/Muscle_Torso.xml" />
"""

xml_with_torso = xml.replace("</mujoco>", torso_includes + "\n</mujoco>")

test_xml_path = "scratch_test_torso.xml"
with open(test_xml_path, "w") as f:
    f.write(xml_with_torso)

try:
    m = mujoco.MjModel.from_xml_path(test_xml_path)
    print(f"Successfully loaded model with torso muscles!")
    print(f"nq: {m.nq}, nv: {m.nv}, nu (muscles): {m.nu}")
except Exception as e:
    print(f"Failed to load: {e}")
finally:
    if os.path.exists(test_xml_path):
        os.remove(test_xml_path)
