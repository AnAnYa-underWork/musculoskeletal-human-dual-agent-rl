"""Proximal Policy Optimization (PPO) agent with GAE, clipping, and resume support."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from agent.actor_critic import ActorCritic, RunningMeanStd
from agent.rollout_buffer import RolloutBuffer
from agent.checkpoint import save_checkpoint, load_checkpoint


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


class PPOAgent:
    """Clean PPO implementation supporting training, resuming, and deterministic inference."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: Dict[str, Any],
        num_envs: int = 1,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.config = config
        self.num_envs = int(num_envs)

        ppo_cfg = config.get("ppo", {})
        obs_cfg = config.get("observation", {})

        self.device = resolve_device(str(config.get("device", "auto")))
        self.hidden_sizes = list(ppo_cfg.get("hidden_sizes", [256, 256]))
        self.activation = str(ppo_cfg.get("activation", "tanh"))
        self.learning_rate = float(ppo_cfg.get("learning_rate", 3e-4))
        self.lr_schedule = str(ppo_cfg.get("lr_schedule", "linear"))
        self.gamma = float(ppo_cfg.get("gamma", 0.99))
        self.gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
        self.clip_range = float(ppo_cfg.get("clip_range", 0.2))
        self.ent_coef = float(ppo_cfg.get("ent_coef", 0.01))
        self.vf_coef = float(ppo_cfg.get("vf_coef", 0.5))
        self.max_grad_norm = float(ppo_cfg.get("max_grad_norm", 0.5))
        self.n_steps = int(ppo_cfg.get("n_steps", 1024))
        self.batch_size = int(ppo_cfg.get("batch_size", 256))
        self.n_epochs = int(ppo_cfg.get("n_epochs", 10))
        self.target_kl = ppo_cfg.get("target_kl", None)
        self.normalize_advantage = bool(ppo_cfg.get("normalize_advantage", True))
        self.init_log_std = float(ppo_cfg.get("init_log_std", -0.5))

        self.normalize_obs = bool(obs_cfg.get("normalize_obs", True))
        self.clip_obs = float(obs_cfg.get("clip_obs", 10.0))
        self.obs_rms: Optional[RunningMeanStd] = (
            RunningMeanStd((self.obs_dim,), clip=self.clip_obs) if self.normalize_obs else None
        )

        self.policy = ActorCritic(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            init_log_std=self.init_log_std,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.learning_rate, eps=1e-5)
        self.buffer = RolloutBuffer(
            n_steps=self.n_steps,
            num_envs=self.num_envs,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            device=self.device,
        )

    def normalize_observations(self, obs: np.ndarray, update: bool = False) -> np.ndarray:
        if self.obs_rms is None:
            return np.asarray(obs, dtype=np.float32)
        if update:
            self.obs_rms.update(obs)
        return self.obs_rms.normalize(obs)

    @torch.no_grad()
    def select_action(
        self, obs: np.ndarray, deterministic: bool = False, update_rms: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        norm_obs = self.normalize_observations(obs, update=update_rms)
        single = norm_obs.ndim == 1
        if single:
            norm_obs = norm_obs[None, :]
        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
        action_t, log_prob_t, _, value_t = self.policy.get_action_and_value(
            obs_t, deterministic=deterministic
        )
        action = action_t.cpu().numpy()
        log_prob = log_prob_t.cpu().numpy()
        value = value_t.cpu().numpy()
        if single:
            return action[0], float(log_prob[0]), float(value[0])
        return action, log_prob, value

    @torch.no_grad()
    def predict_value(self, obs: np.ndarray) -> np.ndarray:
        norm_obs = self.normalize_observations(obs, update=False)
        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
        return self.policy.get_value(obs_t).cpu().numpy()

    def update_learning_rate(self, progress_remaining: float) -> float:
        if self.lr_schedule == "linear":
            lr = max(self.learning_rate * progress_remaining, 1e-6)
        else:
            lr = self.learning_rate
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return float(lr)

    def update(self, progress_remaining: float = 1.0) -> Dict[str, float]:
        current_lr = self.update_learning_rate(progress_remaining)

        actor_losses, critic_losses, entropies, kls, clip_fracs, grad_norms = [], [], [], [], [], []
        early_stop = False

        for _ in range(self.n_epochs):
            if early_stop:
                break
            for b_obs, b_actions, b_old_log_probs, b_adv, b_ret, b_old_val in self.buffer.get_batches(self.batch_size):
                if self.normalize_advantage and b_adv.numel() > 1:
                    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

                _, new_log_prob, entropy, new_value = self.policy.get_action_and_value(
                    b_obs, action=b_actions
                )
                log_ratio = new_log_prob - b_old_log_probs
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    per_dim_kl = approx_kl / max(self.act_dim, 1)
                    clip_frac = ((ratio - 1.0).abs() > self.clip_range).float().mean().item()

                if self.target_kl is not None and per_dim_kl > 1.5 * float(self.target_kl):
                    early_stop = True
                    break

                surr1 = b_adv * ratio
                surr2 = b_adv * torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = 0.5 * ((new_value - b_ret) ** 2).mean()
                entropy_loss = -entropy.mean()

                loss = actor_loss + self.vf_coef * critic_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.mean().item()))
                kls.append(float(approx_kl))
                clip_fracs.append(float(clip_frac))
                grad_norms.append(float(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm))

        # Explained variance across the entire rollout
        y_true = self.buffer.returns.reshape(-1)
        y_pred = self.buffer.values.reshape(-1)
        var_y = float(np.var(y_true))
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

        mean_std = float(torch.exp(torch.clamp(self.policy.actor_log_std, -4.0, 1.0)).mean().item())

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "explained_variance": explained_var,
            "action_std": mean_std,
            "learning_rate": current_lr,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        }

    def save(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        save_checkpoint(
            path=path,
            policy=self.policy,
            optimizer=self.optimizer,
            obs_rms=self.obs_rms,
            config=self.config,
            metadata=metadata or {},
        )

    @classmethod
    def load(cls, path: str, device: str = "auto") -> Tuple["PPOAgent", Dict[str, Any]]:
        ckpt = load_checkpoint(path, map_location="cpu")
        cfg = ckpt["config"]
        cfg = dict(cfg)
        cfg["device"] = device
        meta = ckpt.get("metadata", {})
        obs_dim = int(meta.get("obs_dim") or ckpt["model_state_dict"]["actor_backbone.0.weight"].shape[1])
        act_dim = int(meta.get("act_dim") or ckpt["model_state_dict"]["actor_mean.weight"].shape[0])
        agent = cls(obs_dim=obs_dim, act_dim=act_dim, config=cfg, num_envs=1)
        agent.policy.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            agent.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("obs_rms") is not None and agent.obs_rms is not None:
            agent.obs_rms.load_state_dict(ckpt["obs_rms"])
        return agent, meta
