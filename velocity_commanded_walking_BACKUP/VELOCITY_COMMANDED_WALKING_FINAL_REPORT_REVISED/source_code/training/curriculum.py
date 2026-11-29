"""4-stage curriculum manager with measurable transition criteria."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class CurriculumStage:
    name: str
    min_velocity: float
    max_velocity: float
    allow_mid_episode_change: bool
    min_steps: int
    max_steps: int
    success_ep_len: float
    success_vel_mae: float


class CurriculumManager:
    """Manages progressive training stages from standing balance to command changes."""

    def __init__(self, config: Dict[str, Any]) -> None:
        cur_cfg = config.get("curriculum", {})
        self.enabled = bool(cur_cfg.get("enabled", True))
        raw_stages = cur_cfg.get("stages", [])
        if not raw_stages:
            self.enabled = False
        self.stages: List[CurriculumStage] = [
            CurriculumStage(
                name=str(s["name"]),
                min_velocity=float(s["min_velocity"]),
                max_velocity=float(s["max_velocity"]),
                allow_mid_episode_change=bool(s.get("allow_mid_episode_change", False)),
                min_steps=int(s.get("min_steps", 20000)),
                max_steps=int(s.get("max_steps", 60000)),
                success_ep_len=float(s.get("success_ep_len", 350.0)),
                success_vel_mae=float(s.get("success_vel_mae", 0.25)),
            )
            for s in raw_stages
        ]
        self.stage_idx = 0
        self.stage_steps = 0
        self.history: List[Dict[str, Any]] = []

    @property
    def current_stage(self) -> Optional[CurriculumStage]:
        if not self.enabled or not self.stages:
            return None
        return self.stages[self.stage_idx]

    def should_advance(
        self,
        steps_in_stage: int,
        recent_ep_lens: List[float],
        recent_vel_maes: List[float],
        global_steps: int,
    ) -> Optional[str]:
        """Return transition reason if curriculum should advance to next stage."""
        if not self.enabled or self.stage_idx >= len(self.stages) - 1:
            return None
        st = self.current_stage
        assert st is not None
        if steps_in_stage < st.min_steps:
            return None

        mean_len = float(np.mean(recent_ep_lens)) if recent_ep_lens else 0.0
        mean_mae = float(np.mean(recent_vel_maes)) if recent_vel_maes else 999.0

        reason = None
        if mean_len >= st.success_ep_len and mean_mae <= st.success_vel_mae:
            reason = f"criteria_met(ep_len={mean_len:.1f}>={st.success_ep_len}, mae={mean_mae:.3f}<={st.success_vel_mae})"
        elif steps_in_stage >= st.max_steps:
            reason = f"max_steps_reached({steps_in_stage}>={st.max_steps}, ep_len={mean_len:.1f}, mae={mean_mae:.3f})"

        if reason is not None:
            self.history.append(
                {
                    "from_stage": st.name,
                    "to_stage": self.stages[self.stage_idx + 1].name,
                    "global_steps": int(global_steps),
                    "stage_steps": int(steps_in_stage),
                    "mean_ep_len": mean_len,
                    "mean_vel_mae": mean_mae,
                    "reason": reason,
                }
            )
            self.stage_idx += 1
            return reason
        return None
