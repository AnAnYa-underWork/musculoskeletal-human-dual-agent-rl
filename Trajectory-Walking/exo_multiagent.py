"""Cooperative human-muscle and exoskeleton-knee action decomposition."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from exo_hip_ankle import KNEE_ASSIST_MODEL_PATH, make_knee_assist_gait_env

AgentRole = Literal["human", "exo"]
HUMAN_ACTION_COUNT = 87
EXO_ACTION_COUNT = 1
JOINT_ACTION_COUNT = HUMAN_ACTION_COUNT + EXO_ACTION_COUNT

PartnerPolicy = Callable[[np.ndarray], np.ndarray]


class SplitControlEnv(gym.Wrapper):
    """Train one policy while composing its actions with a fixed teammate."""

    def __init__(
        self,
        env: gym.Env,
        role: AgentRole,
        partner_policy: PartnerPolicy | None,
    ) -> None:
        super().__init__(env)
        if self.env.action_space.shape != (JOINT_ACTION_COUNT,):
            raise ValueError(
                f"Expected the joint action space to have {JOINT_ACTION_COUNT} controls"
            )
        self.role = role
        self.partner_policy = partner_policy
        own_count = HUMAN_ACTION_COUNT if role == "human" else EXO_ACTION_COUNT
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(own_count,), dtype=np.float32
        )
        self._observation: np.ndarray | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._observation = np.asarray(observation, dtype=np.float32)
        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._observation is None:
            raise RuntimeError("reset() must be called before step()")
        own_action = np.asarray(action, dtype=np.float32)
        if own_action.shape != self.action_space.shape:
            raise ValueError(
                f"{self.role} action must have shape {self.action_space.shape}, "
                f"got {own_action.shape}"
            )
        own_action = np.clip(own_action, -1.0, 1.0)
        if self.partner_policy is None:
            if self.role != "human":
                raise ValueError("The exoskeleton agent needs a trained human partner")
            partner_action = np.zeros(EXO_ACTION_COUNT, dtype=np.float32)
        else:
            partner_action = np.asarray(
                self.partner_policy(self._observation), dtype=np.float32
            )
            expected_shape = (
                EXO_ACTION_COUNT if self.role == "human" else HUMAN_ACTION_COUNT,
            )
            if partner_action.shape != expected_shape:
                raise ValueError(
                    f"Partner action must have shape {expected_shape}, "
                    f"got {partner_action.shape}"
                )
            partner_action = np.clip(partner_action, -1.0, 1.0)

        if self.role == "human":
            joint_action = np.concatenate((own_action, partner_action))
        else:
            joint_action = np.concatenate((partner_action, own_action))
        observation, reward, terminated, truncated, info = self.env.step(joint_action)
        self._observation = np.asarray(observation, dtype=np.float32)
        return observation, reward, terminated, truncated, info


def make_split_agent_env(
    role: AgentRole,
    partner_policy: PartnerPolicy | None,
    **env_kwargs: Any,
) -> SplitControlEnv:
    if not KNEE_ASSIST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Powered-knee model not found: {KNEE_ASSIST_MODEL_PATH}"
        )
    return SplitControlEnv(
        make_knee_assist_gait_env(**env_kwargs),
        role=role,
        partner_policy=partner_policy,
    )
