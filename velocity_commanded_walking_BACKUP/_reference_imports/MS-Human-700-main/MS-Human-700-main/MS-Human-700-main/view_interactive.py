import os
import time
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

def launch_interactive_viewer(model_path="ms_human_squat_ppo.zip"):
    print("=" * 70)
    print("     MS-Human-700 Interactive Policy Viewer (MuJoCo Simulator)")
    print("=" * 70)
    
    if os.path.exists(os.path.abspath("MS-Human-700-WeldedFeet.xml")):
        xml_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
    else:
        xml_path = os.path.abspath("MS-Human-700-Locomotion.xml")
    env = MSHumanSquatEnv(xml_path=xml_path, task_type="cyclic")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained policy model not found at: {model_path}")
        return
        
    print(f"[INFO] Loading trained policy: {model_path}")
    model = PPO.load(model_path, device="cpu")
    
    print("[INFO] Launching interactive MuJoCo viewer window...")
    obs, _ = env.reset(seed=42)
    
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        start = time.time()
        while viewer.is_running():
            step_start = time.time()
            
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                obs, _ = env.reset()
                
            # Sync viewer state with data
            viewer.sync()
            
            # Maintain real-time step delay (50 FPS)
            time_until_next_step = env.dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    launch_interactive_viewer()
