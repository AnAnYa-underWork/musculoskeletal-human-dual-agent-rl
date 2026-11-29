import os
import numpy as np
import imageio
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

def render_policy_gif(model_path="ms_human_squat_ppo.zip", output_gif="ms_human_squat_trained.gif", max_steps=300):
    xml_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
    env = MSHumanSquatEnv(xml_path=xml_path, task_type="cyclic")
    
    print(f"[INFO] Loading model from: {model_path}", flush=True)
    model = PPO.load(model_path, device="cpu")
    
    frames = []
    obs, _ = env.reset(seed=42)
    
    print("[INFO] Rendering frames...", flush=True)
    for s in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render image from Mujoco renderer
        frame = env.render()
        frames.append(frame)
        
        if terminated or truncated:
            break
            
    print(f"[INFO] Saving GIF with {len(frames)} frames to: {output_gif}", flush=True)
    imageio.mimsave(output_gif, frames, fps=30)
    print("[SUCCESS] GIF rendering complete!", flush=True)


if __name__ == "__main__":
    render_policy_gif()
