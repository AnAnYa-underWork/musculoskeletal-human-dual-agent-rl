"""Gait wrappers for the hip/ankle and powered-knee exoskeleton variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import msgym.envs.locomotionLegs_v1 as locomotion_legs
import mujoco
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "MS-Human-700-Exo-HipAnkle.xml"
KNEE_ASSIST_MODEL_PATH = PROJECT_DIR / "MS-Human-700-Exo-KneeAssist.xml"
KNEE_MOTOR_NAME = "exo_knee_motor_r_sim"
KNEE_MOTOR_LIMIT = 60.0
REFERENCE_FOOT_CONTACT_HEIGHT = 0.045
FALL_PELVIS_HEIGHT = 0.5
FALL_HEAD_HEIGHT = 0.72
FALL_UPRIGHT_THRESHOLD = 0.18
TRACKED_JOINTS = (
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rotation",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
    "ankle_angle_l",
    "subtalar_angle_l",
    "mtp_angle_l",
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "ankle_angle_r",
    "subtalar_angle_r",
    "mtp_angle_r",
)


def _make_model_env(model_path: Path, **kwargs: Any) -> gym.Env:
    if not model_path.is_file():
        raise FileNotFoundError(f"Exoskeleton model not found: {model_path}")

    original_resolver = locomotion_legs.get_ms_human_model_path

    def resolve_model(filename: str) -> str:
        if filename == "MS-Human-700-Locomotion.xml":
            return str(model_path)
        return original_resolver(filename)

    locomotion_legs.get_ms_human_model_path = resolve_model
    try:
        return gym.make("msgym/LocomotionLegsEnv-v1", **kwargs)
    finally:
        locomotion_legs.get_ms_human_model_path = original_resolver


def make_hip_ankle_env(**kwargs: Any) -> gym.Env:
    return _make_model_env(MODEL_PATH, **kwargs)


def make_knee_assist_env(**kwargs: Any) -> gym.Env:
    return _make_model_env(KNEE_ASSIST_MODEL_PATH, **kwargs)


class HipAnkleGaitWrapper(gym.ActionWrapper):
    """Scale muscle actions and optionally command a powered right-knee motor."""

    def __init__(self, env: gym.Env, knee_assist: bool = False) -> None:
        super().__init__(env)
        if self.env.action_space.shape is None:
            raise ValueError("The exoskeleton environment must have a flat action space")
        self.knee_assist = knee_assist
        self.action_count = int(self.env.action_space.shape[0])
        actuator_names = [
            self.unwrapped.model.actuator(i).name
            for i in range(self.unwrapped.model.nu)
        ]
        if actuator_names[-self.action_count :] != actuator_names:
            raise ValueError("Unexpected actuator/action ordering")
        self.muscle_action_count = self.action_count - int(knee_assist)
        if knee_assist:
            if actuator_names[-1] != KNEE_MOTOR_NAME:
                raise ValueError("The powered-knee motor must be the final actuator")
            if not np.allclose(
                self.unwrapped.model.actuator_ctrlrange[-1],
                (-KNEE_MOTOR_LIMIT, KNEE_MOTOR_LIMIT),
            ):
                raise ValueError("The knee-motor range must match its action scaling")
        elif KNEE_MOTOR_NAME in actuator_names:
            raise ValueError("The hip/ankle-only model must not contain a knee motor")
        if any(
            name in actuator_names[: self.muscle_action_count]
            for name in (
                "bflh_r",
                "bfsh_r",
                "gaslat_r",
                "gasmed_r",
                "grac_r",
                "recfem_r",
                "sart_r",
                "semimem_r",
                "semiten_r",
                "tfl_r",
                "vasint_r",
                "vaslat_r",
                "vasmed_r",
            )
        ):
            raise ValueError("Right knee-crossing muscles must not be actuated")
        if self.muscle_action_count != 87 and knee_assist:
            raise ValueError(
                f"Expected 87 muscle controls plus one motor, got {self.action_count} controls"
            )
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_count,),
            dtype=np.float32,
        )

        model = self.unwrapped.model
        joint_ids = {
            name: index for index, name in enumerate(self.unwrapped.joint_name_list)
        }
        self.tracked_joints = TRACKED_JOINTS + (
            ("knee_angle_r",) if knee_assist else ()
        )
        missing_joints = set(self.tracked_joints).difference(joint_ids)
        if missing_joints:
            raise ValueError(f"Gait tracking joints are missing: {sorted(missing_joints)}")
        self.qpos_indices = np.asarray(
            [model.jnt_qposadr[joint_ids[name]] for name in self.tracked_joints],
            dtype=np.intp,
        )
        self.qvel_indices = np.asarray(
            [model.jnt_dofadr[joint_ids[name]] for name in self.tracked_joints],
            dtype=np.intp,
        )
        self.knee_qpos_index = int(model.jnt_qposadr[joint_ids["knee_angle_r"]])
        self.knee_qvel_index = int(model.jnt_dofadr[joint_ids["knee_angle_r"]])
        self.floor_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if self.floor_geom_id < 0:
            raise ValueError("The hip/ankle model must contain the floor geom")
        self.foot_geom_ids: dict[str, set[int]] = {}
        self.foot_body_ids: dict[str, tuple[int, int]] = {}
        for side in ("r", "l"):
            body_ids = tuple(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{body}_{side}")
                for body in ("calcn", "toes")
            )
            if any(body_id < 0 for body_id in body_ids):
                raise ValueError(f"Could not find {side}-side foot bodies")
            self.foot_body_ids[side] = body_ids
            self.foot_geom_ids[side] = {
                geom_id
                for geom_id, body_id in enumerate(model.geom_bodyid)
                if int(body_id) in body_ids
            }

    def action(self, action: Any) -> np.ndarray:
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (self.action_count,):
            raise ValueError(
                f"Expected an action with shape ({self.action_count},), got {values.shape}"
            )
        bounded = np.clip(values, -1.0, 1.0)
        muscle_actions = 1.0 / (1.0 + np.exp(-5.0 * (bounded[: self.muscle_action_count] - 0.5)))
        if self.knee_assist:
            motor_torque = bounded[-1:] * KNEE_MOTOR_LIMIT
            return np.concatenate((muscle_actions, motor_torque)).astype(
                np.float32, copy=False
            )
        return muscle_actions.astype(np.float32, copy=False)

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        base = self.unwrapped
        old_x = float(base.data.xpos[base.pelvis_id, 0])
        old_ref_x = float(base.xpos_ref[base.pelvis_id, 0])
        applied_action = self.action(action)
        obs, _, _, truncated, info = self.env.step(applied_action)

        forward_velocity = (
            float(base.data.xpos[base.pelvis_id, 0]) - old_x
        ) / base.dt
        reference_velocity = (
            float(base.xpos_ref[base.pelvis_id, 0]) - old_ref_x
        ) / base.dt
        actual_qpos = base.data.qpos[self.qpos_indices]
        reference_qpos = base.qpos_ref[self.qpos_indices]
        actual_qvel = base.data.qvel[self.qvel_indices]
        future_qpos = base.qpos_ref_future[0, self.qpos_indices]
        reference_qvel = (future_qpos - reference_qpos) / base.dt
        joint_error = actual_qpos - reference_qpos
        pose_reward = float(np.exp(-np.mean(np.square(joint_error / 0.3))))
        velocity_reward = float(
            np.exp(-np.mean(np.square((actual_qvel - reference_qvel) / 2.0)))
        )
        pelvis_position = base.data.xpos[base.pelvis_id]
        ref_pelvis_position = base.xpos_ref[base.pelvis_id]
        actual_toes = base.data.xpos[base.key_body_ids[2:4]] - pelvis_position
        ref_toes = base.xpos_ref[base.key_body_ids[2:4]] - ref_pelvis_position
        foot_path_reward = float(
            np.exp(-np.mean(np.square((actual_toes - ref_toes) / 0.12)))
        )

        actual_contact = {
            side: self._foot_in_contact(side) for side in ("r", "l")
        }
        expected_contact = {
            side: min(float(base.xpos_ref[body_id, 2]) for body_id in body_ids)
            <= REFERENCE_FOOT_CONTACT_HEIGHT
            for side, body_ids in self.foot_body_ids.items()
        }
        contact_match = {
            side: actual_contact[side] == expected_contact[side]
            for side in ("r", "l")
        }
        foot_contact_reward = float(
            np.mean([float(contact_match[side]) for side in ("r", "l")])
        )
        false_swing_contact = any(
            actual_contact[side] and not expected_contact[side]
            for side in ("r", "l")
        )
        missing_stance_contact = any(
            expected_contact[side] and not actual_contact[side]
            for side in ("r", "l")
        )

        sternum_id, head_id = base.key_body_ids[:2]
        sternum_up = float(base.data.xmat[sternum_id].reshape(3, 3)[2, 1])
        pelvis_height = float(base.data.xpos[base.pelvis_id, 2])
        head_height = float(base.data.xpos[head_id, 2])
        fallen = (
            pelvis_height < FALL_PELVIS_HEIGHT
            or head_height < FALL_HEAD_HEIGHT
            or (
                sternum_up < FALL_UPRIGHT_THRESHOLD
                and pelvis_height < FALL_PELVIS_HEIGHT + 0.25
            )
        )
        speed_reward = float(
            np.exp(-np.square((forward_velocity - reference_velocity) / 0.4))
        )
        motor_effort_penalty = 0.01 * float(
            np.mean(np.square(np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)))
        )
        reward = (
            3.0 * pose_reward
            + 0.5 * velocity_reward
            + 2.0 * foot_path_reward
            + 3.0 * foot_contact_reward
            + speed_reward
            + 0.5 * max(sternum_up, 0.0)
            + 0.1
            - motor_effort_penalty
            - float(false_swing_contact)
            - float(missing_stance_contact)
            - 10.0 * float(fallen)
        )
        info = {
            **info,
            "reward_gait_pose": 3.0 * pose_reward,
            "reward_foot_path": 2.0 * foot_path_reward,
            "reward_foot_contact_match": 3.0 * foot_contact_reward,
            "reward_false_swing_contact": -float(false_swing_contact),
            "reward_missing_stance_contact": -float(missing_stance_contact),
            "right_foot_contact": float(actual_contact["r"]),
            "left_foot_contact": float(actual_contact["l"]),
            "right_foot_contact_expected": float(expected_contact["r"]),
            "left_foot_contact_expected": float(expected_contact["l"]),
            "right_foot_contact_match": float(contact_match["r"]),
            "left_foot_contact_match": float(contact_match["l"]),
            "forward_velocity": forward_velocity,
            "reference_forward_velocity": reference_velocity,
            "right_knee_angle": float(base.data.qpos[self.knee_qpos_index]),
            "right_knee_tracking_error": float(
                base.data.qpos[self.knee_qpos_index]
                - base.qpos_ref[self.knee_qpos_index]
            ),
            "right_knee_velocity_error": float(
                base.data.qvel[self.knee_qvel_index]
                - (base.qpos_ref_future[0, self.knee_qpos_index]
                   - base.qpos_ref[self.knee_qpos_index])
                / base.dt
            ),
            "right_knee_torque": float(applied_action[-1])
            if self.knee_assist
            else 0.0,
        }
        return obs, float(reward), fallen, truncated, info

    def _foot_in_contact(self, side: str) -> bool:
        data = self.unwrapped.data
        foot_geom_ids = self.foot_geom_ids[side]
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            geom_pair = {int(contact.geom1), int(contact.geom2)}
            if (
                self.floor_geom_id in geom_pair
                and foot_geom_ids.intersection(geom_pair)
                and contact.dist <= 0.003
            ):
                return True
        return False


def make_hip_ankle_gait_env(**kwargs: Any) -> gym.Env:
    return HipAnkleGaitWrapper(make_hip_ankle_env(**kwargs))


def make_knee_assist_gait_env(**kwargs: Any) -> gym.Env:
    return HipAnkleGaitWrapper(make_knee_assist_env(**kwargs), knee_assist=True)
