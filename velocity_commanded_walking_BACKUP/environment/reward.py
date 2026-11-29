"""Configurable walking reward function with per-component logging."""

from typing import Dict, Tuple
import numpy as np


class WalkingRewardCalculator:
    """
    Computes:
      R_total = w_velocity * R_velocity
              + w_posture  * R_posture
              + w_gait     * R_gait
              + w_stability * R_stability
              - w_effort   * C_effort
              - w_fall     * C_fall
    and logs each term individually.
    """

    def __init__(self, config: Dict[str, float]) -> None:
        self.w_velocity = float(config.get("w_velocity", 2.0))
        self.w_posture = float(config.get("w_posture", 1.2))
        self.w_gait = float(config.get("w_gait", 0.8))
        self.w_stability = float(config.get("w_stability", 1.0))
        self.w_effort = float(config.get("w_effort", 0.15))
        self.w_fall = float(config.get("w_fall", 10.0))
        self.sigma_velocity = float(config.get("sigma_velocity", 0.25))
        self.target_pelvis_height = float(config.get("target_pelvis_height", 0.92))
        self.alive_bonus = float(config.get("alive_bonus", 0.5))

        self.last_single_stance: str = "none"
        self.step_transitions: int = 0

    def reset(self) -> None:
        self.last_single_stance = "none"
        self.step_transitions = 0

    def compute(
        self,
        v_commanded: float,
        kinematics: Dict[str, object],
        contacts: Dict[str, float],
        muscle_ctrl: np.ndarray,
        prev_muscle_ctrl: np.ndarray,
        terminated: bool,
        joint_vel: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        pelvis_pos = kinematics["pelvis_pos"]
        lin_vel = kinematics["pelvis_lin_vel"]
        ang_vel = kinematics["pelvis_ang_vel"]

        vx = float(lin_vel[0])
        vy = float(lin_vel[1])
        vz = float(lin_vel[2])
        pelvis_y = float(pelvis_pos[1])
        pelvis_z = float(pelvis_pos[2])

        tilt = float(kinematics["tilt"])
        roll = float(kinematics["roll"])
        yaw = float(kinematics["yaw"])

        # 1. Velocity tracking reward
        v_err = vx - v_commanded
        r_velocity = float(np.exp(-((v_err) ** 2) / (self.sigma_velocity ** 2)))
        # Penalize backward motion when forward walking is commanded
        if v_commanded > 0.05 and vx < 0.0:
            r_velocity *= float(np.exp(3.0 * vx))

        # 2. Upright posture & heading alignment
        r_posture = float(np.exp(-6.0 * (tilt ** 2) - 8.0 * (roll ** 2) - 4.0 * (yaw ** 2)))

        # 3. Stability: pelvis height, minimal lateral drift, smooth trunk rates
        r_height = float(np.exp(-20.0 * ((pelvis_z - self.target_pelvis_height) ** 2)))
        r_lateral = float(np.exp(-3.0 * (pelvis_y ** 2) - 4.0 * (vy ** 2)))
        r_vz = float(np.exp(-2.0 * (vz ** 2) - 0.1 * float(np.sum(ang_vel ** 2))))
        r_stability = 0.50 * r_height + 0.30 * r_lateral + 0.20 * r_vz + self.alive_bonus

        # 4. Gait progression & alternating foot contact without sliding
        r_con = contacts["r_contact"] > 0.5
        l_con = contacts["l_contact"] > 0.5
        r_foot_z = float(kinematics["r_foot_z"])
        l_foot_z = float(kinematics["l_foot_z"])
        r_foot_vel = np.asarray(kinematics["r_foot_lin_vel"])
        l_foot_vel = np.asarray(kinematics["l_foot_lin_vel"])

        # Foot-ground slip penalty when in contact
        slip_penalty = 0.0
        if r_con:
            slip_penalty += float(r_foot_vel[0] ** 2 + r_foot_vel[1] ** 2)
        if l_con:
            slip_penalty += float(l_foot_vel[0] ** 2 + l_foot_vel[1] ** 2)
        r_no_slip = float(np.exp(-3.0 * slip_penalty))

        if v_commanded <= 0.05:
            # Stage 1 standing: encourage balanced double support & low motion
            r_contact_pattern = 0.5 * (float(r_con) + float(l_con))
            r_gait = 0.6 * r_contact_pattern + 0.4 * r_no_slip
        else:
            # Walking: reward single-support alternation, swing clearance, and stride progression
            alternation_bonus = 0.0
            swing_clearance = 0.0
            if r_con and not l_con:
                if self.last_single_stance == "left":
                    alternation_bonus = 1.0
                    self.step_transitions += 1
                self.last_single_stance = "right"
                swing_clearance = float(np.clip((l_foot_z - 0.025) / 0.06, 0.0, 1.0))
            elif l_con and not r_con:
                if self.last_single_stance == "right":
                    alternation_bonus = 1.0
                    self.step_transitions += 1
                self.last_single_stance = "left"
                swing_clearance = float(np.clip((r_foot_z - 0.025) / 0.06, 0.0, 1.0))
            elif r_con and l_con:
                # Double support is transitional; modest reward if moving forward
                swing_clearance = 0.2 if vx > 0.1 else 0.0
            else:
                # Flight phase penalty for walking speeds
                swing_clearance = 0.0

            single_support = 1.0 if (r_con != l_con) else (0.35 if (r_con and l_con) else 0.0)
            # Encourage forward progress when velocity > 0
            forward_prog = float(np.clip(vx / max(v_commanded, 0.1), 0.0, 1.2))
            r_gait = (
                0.35 * single_support
                + 0.25 * swing_clearance
                + 0.20 * alternation_bonus
                + 0.20 * r_no_slip * forward_prog
            )

        # 5. Effort & smoothness cost
        ctrl_energy = float(np.mean(muscle_ctrl ** 2))
        ctrl_smooth = float(np.mean((muscle_ctrl - prev_muscle_ctrl) ** 2))
        vel_reg = 0.001 * float(np.mean(joint_vel ** 2))
        c_effort = 0.65 * ctrl_energy + 0.35 * ctrl_smooth + min(vel_reg, 0.2)

        # 6. Fall cost
        c_fall = 1.0 if terminated else 0.0

        r_total = (
            self.w_velocity * r_velocity
            + self.w_posture * r_posture
            + self.w_gait * r_gait
            + self.w_stability * r_stability
            - self.w_effort * c_effort
            - self.w_fall * c_fall
        )

        components = {
            "R_velocity": float(r_velocity),
            "R_posture": float(r_posture),
            "R_gait": float(r_gait),
            "R_stability": float(r_stability),
            "C_effort": float(c_effort),
            "C_fall": float(c_fall),
            "weighted_velocity": float(self.w_velocity * r_velocity),
            "weighted_posture": float(self.w_posture * r_posture),
            "weighted_gait": float(self.w_gait * r_gait),
            "weighted_stability": float(self.w_stability * r_stability),
            "weighted_effort": float(-self.w_effort * c_effort),
            "weighted_fall": float(-self.w_fall * c_fall),
            "R_total": float(r_total),
        }
        return float(r_total), components
