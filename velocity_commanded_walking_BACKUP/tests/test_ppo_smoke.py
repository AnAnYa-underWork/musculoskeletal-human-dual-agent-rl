"""Smoke tests for PPO agent, rollout buffer, checkpointing, and resume."""

import os
import sys
import copy
import shutil
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from training.train import train_walking
from agent import PPOAgent


def test_ppo_smoke_and_resume(tmp_path):
    with open("configs/baseline.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cfg["experiment_name"] = "_smoke_test"
    cfg["training"]["num_envs"] = 2
    cfg["training"]["total_timesteps"] = 1024
    cfg["training"]["save_freq_steps"] = 512
    cfg["ppo"]["n_steps"] = 256
    cfg["ppo"]["batch_size"] = 128
    cfg["ppo"]["n_epochs"] = 2
    cfg["curriculum"]["enabled"] = False

    out_dir = str(tmp_path / "smoke_run")
    summary1 = train_walking(cfg, output_dir=out_dir)
    assert summary1["global_steps_completed"] >= 1024
    assert os.path.exists(summary1["checkpoints"]["best"])
    assert os.path.exists(summary1["checkpoints"]["final"])
    assert os.path.exists(os.path.join(summary1["log_dir"], "training_metrics.csv"))
    assert os.path.exists(os.path.join(summary1["log_dir"], "episode_metrics.csv"))

    # Verify loading & resume
    agent, meta = PPOAgent.load(summary1["checkpoints"]["final"])
    assert meta["global_steps"] >= 1024

    cfg["training"]["total_timesteps"] = 1536
    summary2 = train_walking(cfg, output_dir=out_dir, resume_path=summary1["checkpoints"]["final"])
    assert summary2["global_steps_completed"] >= 1536
