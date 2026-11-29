import os
import mujoco
import imageio

xml_path = "MS-Human-700-Phase2.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# Set to init keyframe
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data)
img = renderer.render()

imageio.imwrite("phase2_torso_render_preview.png", img)
print("Saved phase2_torso_render_preview.png successfully!")
