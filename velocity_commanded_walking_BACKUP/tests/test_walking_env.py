"""Unit and integration tests for MSHumanWalkingEnv."""

import os
import sys
import yaml
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from environment import MSHumanWalkingEnv


@pytest.fixture
def baseline_config():
    with open("configs/baseline.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_env_creation_and_spaces(baseline_config):
    env = MSHumanWalkingEnv(config=baseline_config)
    obs, info = env.reset(seed=42)
    assert env.n_actuators == 578
    assert env.action_space.shape == (578,)
    assert obs.shape == env.observation_space.shape
    assert obs.shape[0] == env.obs_builder.obs_dim
    assert np.all(np.isfinite(obs))
    manifest = env.obs_builder.manifest()
    assert sum(m["dim"] for m in manifest) == obs.shape[0]
    env.close()


def test_command_conditioning_and_step(baseline_config):
    env = MSHumanWalkingEnv(config=baseline_config)
    for target_v in [0.20, 0.50, 0.80]:
        obs, info = env.reset(seed=7, options={"command_velocity": target_v})
        assert np.isclose(info["command_velocity"], target_v)
        assert np.isclose(obs[-2], target_v, atol=1e-5)

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        assert next_obs.shape == obs.shape
        assert np.all(np.isfinite(next_obs))
        assert np.isfinite(reward)
        assert "reward_components" in step_info
        for k in ["R_velocity", "R_posture", "R_gait", "R_stability", "C_effort", "C_fall", "R_total"]:
            assert k in step_info["reward_components"]
    env.close()


def test_render_frame(baseline_config):
    env = MSHumanWalkingEnv(config=baseline_config, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(env.action_space.sample())
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (480, 640, 3)
    assert frame.dtype == np.uint8
    env.close()


def test_gymnasium_checker_compatibility(baseline_config):
    from gymnasium.utils.env_checker import check_env
    env = MSHumanWalkingEnv(config=baseline_config)
    check_env(env, skip_render_check=True)
    env.close()
