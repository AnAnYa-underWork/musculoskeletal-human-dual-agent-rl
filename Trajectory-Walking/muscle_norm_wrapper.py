from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class MuscleNormWrapper(gym.ActionWrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=self.env.action_space.shape,
            dtype=np.float32,
        )

    def action(self, action: Any) -> np.ndarray:
        action_array = np.asarray(action, dtype=np.float32)
        return 1.0 / (1.0 + np.exp(-5.0 * (action_array - 0.5)))
