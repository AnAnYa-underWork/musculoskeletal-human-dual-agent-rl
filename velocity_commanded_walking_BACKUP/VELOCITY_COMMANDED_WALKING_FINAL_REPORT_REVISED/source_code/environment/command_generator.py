"""Velocity command generator supporting fixed, random, and step-change schedules."""

from typing import Dict, List, Optional, Tuple
import numpy as np


class VelocityCommandGenerator:
    """Generates target forward walking velocity commands (m/s)."""

    def __init__(
        self,
        min_velocity: float = 0.20,
        max_velocity: float = 0.80,
        mode: str = "random",
        fixed_velocity: float = 0.50,
        discrete_velocities: Optional[List[float]] = None,
        change_interval_steps: int = 200,
        schedule: Optional[List[Tuple[int, float]]] = None,
    ) -> None:
        self.min_velocity = float(min_velocity)
        self.max_velocity = float(max_velocity)
        self.mode = mode
        self.fixed_velocity = float(fixed_velocity)
        self.discrete_velocities = discrete_velocities or [0.20, 0.30, 0.50, 0.70, 0.80]
        self.change_interval_steps = int(change_interval_steps)
        self.schedule = schedule or [(0, 0.20), (200, 0.50), (400, 0.80), (600, 0.30)]
        self.current_command: float = self.fixed_velocity

    def set_range(self, min_velocity: float, max_velocity: float) -> None:
        self.min_velocity = float(min_velocity)
        self.max_velocity = float(max_velocity)

    def reset(self, rng: np.random.Generator, override_velocity: Optional[float] = None) -> float:
        if override_velocity is not None:
            self.current_command = float(override_velocity)
        elif self.mode == "fixed":
            self.current_command = self.fixed_velocity
        elif self.mode == "discrete":
            valid = [v for v in self.discrete_velocities if self.min_velocity <= v <= self.max_velocity]
            pool = valid if valid else [self.min_velocity, self.max_velocity]
            self.current_command = float(rng.choice(pool))
        elif self.mode == "schedule":
            self.current_command = float(self.schedule[0][1])
        else:
            # Uniform continuous sampling across [min_velocity, max_velocity]
            self.current_command = float(rng.uniform(self.min_velocity, self.max_velocity))
        return self.current_command

    def step(self, step_count: int, rng: np.random.Generator, allow_mid_episode_change: bool = False) -> float:
        if self.mode == "schedule":
            cmd = self.schedule[0][1]
            for trigger_step, vel in self.schedule:
                if step_count >= trigger_step:
                    cmd = vel
            self.current_command = float(cmd)
        elif allow_mid_episode_change and self.change_interval_steps > 0:
            if step_count > 0 and step_count % self.change_interval_steps == 0:
                if self.mode == "discrete":
                    valid = [v for v in self.discrete_velocities if self.min_velocity <= v <= self.max_velocity]
                    pool = valid if valid else [self.min_velocity, self.max_velocity]
                    self.current_command = float(rng.choice(pool))
                else:
                    self.current_command = float(rng.uniform(self.min_velocity, self.max_velocity))
        return self.current_command

    def get_config(self) -> Dict[str, object]:
        return {
            "min_velocity": self.min_velocity,
            "max_velocity": self.max_velocity,
            "mode": self.mode,
            "fixed_velocity": self.fixed_velocity,
            "discrete_velocities": list(self.discrete_velocities),
            "change_interval_steps": self.change_interval_steps,
        }
