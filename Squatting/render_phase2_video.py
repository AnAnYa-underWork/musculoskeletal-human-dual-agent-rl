import os
import imageio
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

def render_phase2(output_gif="phase2_deep_squat.gif", output_mp4="phase2_deep_squat.mp4", max_steps=300):
    xml_path = os.path.abspath("MS-Human-700-Phase2.xml")
    env = MSHumanSquatEnv(xml_path=xml_path, task_type="cyclic")
    
    print(f"[INFO] Loaded Phase 2 model: {xml_path} ({env.model.nu} muscles)")
    model = PPO.load("ms_human_squat_ppo.zip", device="cpu")
    print("[INFO] Loaded PPO policy.")
    
    obs, _ = env.reset(seed=42)
    frames = []
    
    print("[INFO] Rendering Phase 2 frames with full upper body torso musculature...")
    for s in range(max_steps):
        leg_action, _ = model.predict(obs, deterministic=True)
        # 578 muscles: 100 legs + 478 torso muscles
        torso_action = np.full(478, -1.0, dtype=np.float32)
        full_action = np.concatenate([leg_action, torso_action])
        
        obs, reward, terminated, truncated, info = env.step(full_action)
        frame = env.render()
        frames.append(frame)
        
        if terminated or truncated:
            break
            
    print(f"[INFO] Collected {len(frames)} frames. Saving GIF to {output_gif}...")
    imageio.mimsave(output_gif, frames, fps=30)
    
    try:
        print(f"[INFO] Saving MP4 to {output_mp4}...")
        imageio.mimsave(output_mp4, frames, fps=30)
    except Exception as e:
        print(f"[WARNING] Could not save MP4: {e}")
        
    print("[SUCCESS] Phase 2 video rendering complete!")

if __name__ == "__main__":
    render_phase2()
