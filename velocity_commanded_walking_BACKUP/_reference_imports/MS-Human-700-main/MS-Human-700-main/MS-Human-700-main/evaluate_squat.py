import os
import argparse
import numpy as np
from stable_baselines3 import PPO
from ms_human_squat_env import MSHumanSquatEnv

def evaluate(model_path="ms_human_squat_ppo.zip", num_episodes=5, task_type="cyclic"):
    print("=" * 70, flush=True)
    print("       MS-Human-700 Squatting Policy Evaluation", flush=True)
    print("=" * 70, flush=True)
    
    if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Trained model checkpoint not found at: {model_path}", flush=True)
        return
        
    if os.path.exists(os.path.abspath("MS-Human-700-WeldedFeet.xml")):
        xml_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
    else:
        xml_path = os.path.abspath("MS-Human-700-Locomotion.xml")
    env = MSHumanSquatEnv(xml_path=xml_path, task_type=task_type)
    
    print(f"[INFO] Loading trained policy from: {model_path}", flush=True)
    model = PPO.load(model_path, device="cpu")
    
    episode_rewards = []
    episode_height_errors = []
    episode_lengths = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        total_reward = 0.0
        step = 0
        errors = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step += 1
            errors.append(info.get("height_error", 0.0))
            
        mean_error = np.mean(errors) if errors else 0.0
        episode_rewards.append(total_reward)
        episode_height_errors.append(mean_error)
        episode_lengths.append(step)
        
        print(f"Episode {ep + 1}: Steps = {step:3d}, Total Reward = {total_reward:7.2f}, Mean Squat Error = {mean_error*100:5.2f} cm", flush=True)
        
    print("-" * 70, flush=True)
    print(f"Evaluation Summary ({num_episodes} Episodes):", flush=True)
    print(f"  * Average Reward:       {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}", flush=True)
    print(f"  * Average Squat Error:  {np.mean(episode_height_errors)*100:.2f} cm", flush=True)
    print(f"  * Average Episode Len:  {np.mean(episode_lengths):.1f} steps", flush=True)
    print("=" * 70, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MS-Human-700 Squat RL Policy")
    parser.add_argument("--model", type=str, default="ms_human_squat_ppo.zip", help="Path to saved model zip file")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--task", type=str, default="cyclic", choices=["cyclic", "static"], help="Squat task mode")
    
    args = parser.parse_args()
    evaluate(model_path=args.model, num_episodes=args.episodes, task_type=args.task)
