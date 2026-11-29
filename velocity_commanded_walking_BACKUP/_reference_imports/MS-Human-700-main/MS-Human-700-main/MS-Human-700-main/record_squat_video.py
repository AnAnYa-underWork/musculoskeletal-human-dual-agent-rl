import os
import shutil
import numpy as np
import imageio
import mujoco
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

def record_video(model_path="ms_human_squat_ppo.zip", output_mp4="deep_squat_simulation.mp4", max_steps=300):
    xml_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
    env = MSHumanSquatEnv(xml_path=xml_path, task_type="cyclic")
    
    print(f"[INFO] Loading model from: {model_path}", flush=True)
    model = PPO.load(model_path, device="cpu")
    
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    frames = []
    
    obs, _ = env.reset(seed=42)
    print("[INFO] Rendering frames...", flush=True)
    
    for s in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Update scene camera & render frame
        renderer.update_scene(env.data, camera="record_camera")
        frame = renderer.render()
        frames.append(frame)
        
        if terminated or truncated:
            break
            
    print(f"[INFO] Writing {len(frames)} frames to {output_mp4}...", flush=True)
    imageio.mimsave(output_mp4, frames, fps=30)
    
    output_gif = output_mp4.replace(".mp4", ".gif")
    print(f"[INFO] Writing GIF to {output_gif}...", flush=True)
    imageio.mimsave(output_gif, frames, fps=30)
    
    # Copy to artifacts directory
    artifact_dir = r"C:\Users\ratho\.gemini\antigravity\brain\8d81707d-3267-4ebb-aab9-d665b7363be3"
    if os.path.exists(artifact_dir):
        shutil.copy(output_mp4, os.path.join(artifact_dir, os.path.basename(output_mp4)))
        shutil.copy(output_gif, os.path.join(artifact_dir, os.path.basename(output_gif)))
        print(f"[SUCCESS] Copied video & GIF to artifact folder: {artifact_dir}", flush=True)

if __name__ == "__main__":
    record_video()
