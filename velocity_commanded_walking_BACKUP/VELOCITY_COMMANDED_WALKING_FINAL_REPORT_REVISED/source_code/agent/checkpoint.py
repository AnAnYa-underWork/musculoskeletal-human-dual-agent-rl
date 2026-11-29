"""Checkpoint save/load utilities including normalization stats and resume state."""

import os
from typing import Any, Dict, Optional
import torch


def save_checkpoint(
    path: str,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    obs_rms: Optional[Any],
    config: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "obs_rms": obs_rms.state_dict() if obs_rms is not None else None,
        "config": config,
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)
