"""Training callbacks for checkpointing, best-model tracking, and stage transitions."""

import os
from typing import Any, Dict


class CheckpointManager:
    """Handles periodic, best, latest, and stage checkpoints."""

    def __init__(self, ckpt_dir: str, save_freq_steps: int = 25000) -> None:
        self.ckpt_dir = os.path.abspath(ckpt_dir)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.save_freq_steps = int(save_freq_steps)
        self.last_saved_step = 0
        self.best_reward = -float("inf")

    def maybe_save_periodic(self, agent: Any, global_steps: int, metadata: Dict[str, Any]) -> None:
        if global_steps - self.last_saved_step >= self.save_freq_steps:
            path = os.path.join(self.ckpt_dir, f"step_{global_steps}.pt")
            agent.save(path, metadata=metadata)
            agent.save(os.path.join(self.ckpt_dir, "latest_model.pt"), metadata=metadata)
            self.last_saved_step = global_steps

    def maybe_save_best(self, agent: Any, mean_reward: float, metadata: Dict[str, Any]) -> bool:
        if mean_reward > self.best_reward:
            self.best_reward = float(mean_reward)
            agent.save(os.path.join(self.ckpt_dir, "best_model.pt"), metadata=metadata)
            return True
        return False

    def save_stage(self, agent: Any, stage_name: str, metadata: Dict[str, Any]) -> str:
        path = os.path.join(self.ckpt_dir, f"stage_{stage_name}.pt")
        agent.save(path, metadata=metadata)
        return path
