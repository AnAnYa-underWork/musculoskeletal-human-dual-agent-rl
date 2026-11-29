import os
import argparse
import time
import torch
import numpy as np
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from ms_human_squat_env import MSHumanSquatEnv

def make_env(rank, xml_path, task_type="cyclic", seed=0):
    def _init():
        env = MSHumanSquatEnv(
            xml_path=xml_path,
            frame_skip=5,
            max_episode_steps=500,
            task_type=task_type
        )
        env.reset(seed=seed + rank)
        return env
    return _init

def train(total_timesteps=200000, num_cpu=8, task_type="cyclic", model_save_path="ms_human_squat_ppo"):
    print("=" * 70)
    print("      MS-Human-700 Squatting RL Policy Training (CPU Vectorized)")
    print("=" * 70)
    
    if os.path.exists(os.path.abspath("MS-Human-700-WeldedFeet.xml")):
        xml_path = os.path.abspath("MS-Human-700-WeldedFeet.xml")
    elif os.path.exists(os.path.abspath("MS-Human-700-Locomotion.xml")):
        xml_path = os.path.abspath("MS-Human-700-Locomotion.xml")
    else:
        xml_path = os.path.abspath("MS-Human-700.xml")
        
    print(f"[INFO] Environment Model: {xml_path}")
    print(f"[INFO] Task Type: {task_type}")
    print(f"[INFO] CPU Workers: {num_cpu}")
    print(f"[INFO] Total Timesteps: {total_timesteps}")
    print(f"[INFO] Device: CPU (Optimized for AMD Ryzen multi-core throughput)")
    print("-" * 70)
    
    # Create Vectorized Environments
    if num_cpu > 1:
        env_fns = [make_env(i, xml_path, task_type) for i in range(num_cpu)]
        vec_env = SubprocVecEnv(env_fns)
    else:
        env_fns = [make_env(0, xml_path, task_type)]
        vec_env = DummyVecEnv(env_fns)
        
    # Configure PPO Policy Network & Hyperparameters
    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(pi=[256, 256], vf=[256, 256])
    )
    
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.001,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="cpu",
        tensorboard_log=None
    )
    
    # Setup Checkpoints
    checkpoint_callback = CheckpointCallback(
        save_freq=max(10000 // num_cpu, 1000),
        save_path="./checkpoints/",
        name_prefix="ms_human_squat"
    )
    
    start_time = time.time()
    print("[INFO] Starting PPO Training Loop...")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)
    total_time = time.time() - start_time
    
    print("-" * 70)
    print(f"[SUCCESS] Training Completed in {total_time:.2f} seconds!")
    print(f"[INFO] Overall Steps per Second (FPS): {total_timesteps / total_time:.2f}")
    
    model.save(model_save_path)
    print(f"[INFO] Saved final policy model to: {model_save_path}.zip")
    vec_env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MS-Human-700 Squat RL Policy")
    parser.add_argument("--timesteps", type=int, default=200000, help="Total RL training timesteps")
    parser.add_argument("--cpus", type=int, default=8, help="Number of parallel CPU worker envs")
    parser.add_argument("--task", type=str, default="cyclic", choices=["cyclic", "static"], help="Squat task mode")
    parser.add_argument("--out", type=str, default="ms_human_squat_ppo", help="Output model filename")
    
    args = parser.parse_args()
    train(
        total_timesteps=args.timesteps,
        num_cpu=args.cpus,
        task_type=args.task,
        model_save_path=args.out
    )
