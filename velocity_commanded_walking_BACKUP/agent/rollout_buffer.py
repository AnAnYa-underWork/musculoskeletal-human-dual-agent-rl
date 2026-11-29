"""On-policy rollout buffer with Generalized Advantage Estimation (GAE)."""

from typing import Generator, Tuple
import numpy as np
import torch


class RolloutBuffer:
    """Stores vectorized transitions and computes GAE advantages and returns."""

    def __init__(self, n_steps: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.n_steps = int(n_steps)
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.obs = np.zeros((self.n_steps, self.num_envs, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.n_steps, self.num_envs, self.act_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.rewards = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.dones = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.values = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.advantages = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.returns = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_returns_and_advantage(
        self, last_values: np.ndarray, last_dones: np.ndarray, gamma: float, gae_lambda: float
    ) -> None:
        last_gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_values = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def get_batches(
        self, batch_size: int
    ) -> Generator[Tuple[torch.Tensor, ...], None, None]:
        total_size = self.n_steps * self.num_envs
        b_obs = torch.as_tensor(self.obs.reshape(total_size, self.obs_dim), device=self.device)
        b_actions = torch.as_tensor(self.actions.reshape(total_size, self.act_dim), device=self.device)
        b_log_probs = torch.as_tensor(self.log_probs.reshape(total_size), device=self.device)
        b_advantages = torch.as_tensor(self.advantages.reshape(total_size), device=self.device)
        b_returns = torch.as_tensor(self.returns.reshape(total_size), device=self.device)
        b_values = torch.as_tensor(self.values.reshape(total_size), device=self.device)

        indices = np.arange(total_size)
        np.random.shuffle(indices)
        for start in range(0, total_size, batch_size):
            mb_idx = indices[start : start + batch_size]
            yield (
                b_obs[mb_idx],
                b_actions[mb_idx],
                b_log_probs[mb_idx],
                b_advantages[mb_idx],
                b_returns[mb_idx],
                b_values[mb_idx],
            )
