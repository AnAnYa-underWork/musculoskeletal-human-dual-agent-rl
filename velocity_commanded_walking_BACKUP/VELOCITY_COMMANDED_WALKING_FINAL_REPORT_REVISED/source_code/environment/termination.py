"""Episode termination logic with explicit reason codes."""

from typing import Dict, Tuple
import numpy as np
import mujoco


class TerminationChecker:
    """Evaluates fall, posture violation, non-foot contact, and numerical stability."""

    def __init__(self, config: Dict[str, float]) -> None:
        self.min_pelvis_height = float(config.get("min_pelvis_height", 0.55))
        self.max_pelvis_height = float(config.get("max_pelvis_height", 1.35))
        self.max_pitch_rad = float(config.get("max_pitch_rad", 0.65))
        self.max_roll_rad = float(config.get("max_roll_rad", 0.55))
        self.max_yaw_rad = float(config.get("max_yaw_rad", 1.00))
        self.min_torso_up_z = float(config.get("min_torso_up_z", 0.40))
        self.terminate_on_non_foot_contact = bool(config.get("terminate_on_non_foot_contact", True))

    def check(
        self,
        data: mujoco.MjData,
        kinematics: Dict[str, object],
        contacts: Dict[str, float],
    ) -> Tuple[bool, str]:
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            return True, "simulation_instability"

        pelvis_z = float(kinematics["pelvis_pos"][2])
        tilt = abs(float(kinematics["tilt"]))
        roll = abs(float(kinematics["roll"]))
        yaw = abs(float(kinematics["yaw"]))
        torso_up_z = float(kinematics["torso_up_z"])

        if pelvis_z < self.min_pelvis_height:
            return True, "pelvis_height_low"
        if pelvis_z > self.max_pelvis_height:
            return True, "pelvis_height_high"
        if tilt > self.max_pitch_rad or torso_up_z < self.min_torso_up_z:
            return True, "excessive_pitch"
        if roll > self.max_roll_rad:
            return True, "excessive_roll"
        if yaw > self.max_yaw_rad:
            return True, "excessive_yaw"
        if self.terminate_on_non_foot_contact and contacts.get("non_foot_floor_contact", 0.0) > 0.5:
            return True, "non_foot_contact"

        return False, "healthy"
