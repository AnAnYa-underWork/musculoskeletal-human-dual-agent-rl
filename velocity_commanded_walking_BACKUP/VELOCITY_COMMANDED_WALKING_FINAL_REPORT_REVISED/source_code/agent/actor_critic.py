"""Diagonal Gaussian Actor-Critic MLP and running observation normalizer."""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation function: {name}")


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(in_dim: int, hidden_sizes: List[int], act_name: str) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev_dim = in_dim
    for h in hidden_sizes:
        layers.append(_layer_init(nn.Linear(prev_dim, h)))
        layers.append(_get_activation(act_name))
        prev_dim = h
    return nn.Sequential(*layers)


class RunningMeanStd:
    """Welford online mean and variance estimator for observation normalization."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-8)
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> Dict[str, object]:
        return {"mean": self.mean, "var": self.var, "count": self.count, "clip": self.clip}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])
        self.clip = float(state.get("clip", 10.0))


class ActorCritic(nn.Module):
    """Separate MLP Actor (Diagonal Gaussian) and Critic networks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: List[int] = None,
        activation: str = "tanh",
        init_log_std: float = -0.5,
    ) -> None:
        super().__init__()
        hidden_sizes = hidden_sizes or [256, 256]
        last_dim = hidden_sizes[-1]

        self.actor_backbone = _build_mlp(obs_dim, hidden_sizes, activation)
        # Small gain on policy mean head keeps initial muscle actions near neutral
        self.actor_mean = _layer_init(nn.Linear(last_dim, act_dim), std=0.01)
        # Initialize bias slightly negative (~ -0.7 -> ctrl ~ 0.15) to avoid saturating 578 muscles at 0.5
        nn.init.constant_(self.actor_mean.bias, -0.7)

        self.actor_log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

        self.critic_backbone = _build_mlp(obs_dim, hidden_sizes, activation)
        self.critic_head = _layer_init(nn.Linear(last_dim, 1), std=1.0)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_backbone(obs)).squeeze(-1)

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor_mean(self.actor_backbone(obs))
        log_std = torch.clamp(self.actor_log_std, min=-4.0, max=1.0)
        std = torch.exp(log_std)
        return Normal(mean, std)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor = None, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs)
        if action is None:
            action = dist.mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(obs)
        return action, log_prob, entropy, value
