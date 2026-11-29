import os
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO

# Load Phase 2 model with 578 muscles
xml_path = os.path.abspath("MS-Human-700-Phase2.xml")
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

print(f"Loaded Phase 2 Model: {xml_path}")
print(f"Total Actuators: {model.nu} (100 legs + 478 torso)")

# Load trained PPO policy
policy_path = os.path.abspath("ms_human_squat_ppo.zip")
policy = PPO.load(policy_path, device="cpu")
print(f"Loaded trained PPO policy from: {policy_path}")

# Setup rendering
renderer = mujoco.Renderer(model, height=480, width=640)

# Reset to init
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

dt = model.opt.timestep * 5  # frame skip = 5 -> dt = 0.01s
cycle_time = 3.0
stand_height = 0.95
target_squat_height = 0.58

frames = []
knee_angles = []
pelvis_heights = []

print("Running Phase 2 visual simulation with 578 muscles...")

for step in range(300):
    t = step * dt
    phase = (2.0 * np.pi * t) / cycle_time
    factor = 0.5 * (1.0 - np.cos(phase))
    
    target_knee = 1.25 * factor
    target_hip = 0.95 * factor
    target_ankle = -0.35 * factor
    target_h = stand_height - (stand_height - target_squat_height) * factor
    
    current_h = data.xpos[1, 2]
    height_error = current_h - target_h
    sin_phase = np.sin(phase)
    cos_phase = np.cos(phase)
    
    # Construct observation (80-dim)
    qpos = data.qpos.flat.copy()
    qvel = data.qvel.flat.copy()
    obs = np.concatenate([
        qpos,
        qvel,
        np.array([target_knee, target_hip, target_ankle, target_h, height_error, sin_phase, cos_phase, current_h], dtype=np.float32)
    ]).astype(np.float32)
    
    # Get action from trained policy for leg muscles
    leg_action, _ = policy.predict(obs, deterministic=True)
    leg_ctrl = np.clip((leg_action + 1.0) / 2.0, 0.0, 1.0)
    
    # Phase 2 Core Bracing: Torso muscles engage with active posture stabilization
    # Baseline abdominal and spinal tone: 0.25 + slight modulation with hip flexion
    torso_ctrl = np.full(478, 0.25 + 0.10 * factor, dtype=np.float32)
    
    full_ctrl = np.concatenate([leg_ctrl, torso_ctrl])
    data.ctrl[:] = full_ctrl
    
    # Advance physics simulation (frame_skip = 5)
    for _ in range(5):
        mujoco.mj_step(model, data)
        
    # Record metrics
    knee_r = data.qpos[model.joint('knee_angle_r').qposadr[0]]
    knee_l = data.qpos[model.joint('knee_angle_l').qposadr[0]]
    knee_angles.append(0.5 * (knee_r + knee_l))
    pelvis_heights.append(data.xpos[1, 2])
    
    # Render frame
    renderer.update_scene(data)
    frames.append(renderer.render())

# Save outputs
gif_path = "phase2_deep_squat_simulation.gif"
imageio.mimsave(gif_path, frames, fps=30)
print(f"[SUCCESS] Saved Phase 2 GIF to: {gif_path}")

max_knee_deg = np.rad2deg(np.max(knee_angles))
min_h = np.min(pelvis_heights)
max_h = np.max(pelvis_heights)
print(f"Max Knee Flexion: {max_knee_deg:.2f} deg")
print(f"Pelvis Height: {min_h:.3f}m -> {max_h:.3f}m (drop: {(max_h - min_h)*100:.1f} cm)")
