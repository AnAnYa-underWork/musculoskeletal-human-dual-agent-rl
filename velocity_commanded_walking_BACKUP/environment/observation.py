"""Modular observation builder derived dynamically from MS-Human-700 MjModel."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import mujoco


@dataclass
class FeatureSpec:
    name: str
    dim: int
    description: str


class ObservationBuilder:
    """
    Constructs a modular, dynamically-sized observation vector from verified
    MuJoCo model/data fields without hardcoded dimension assumptions.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        include_muscle_states: bool = True,
        include_prev_action: bool = False,
        body_mass: float = 55.0,
    ) -> None:
        self.model = model
        self.include_muscle_states = include_muscle_states
        self.include_prev_action = include_prev_action

        # Verified body IDs
        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "thoracic1")
        if self.torso_id < 0:
            self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sacrum")
        self.calcn_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")
        self.toes_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "toes_r")
        self.calcn_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")
        self.toes_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "toes_l")

        # Verified joint qpos / dof addresses
        self.j_pelvis_tz = model.joint("pelvis_tz").qposadr[0]
        self.j_pelvis_ty = model.joint("pelvis_ty").qposadr[0]
        self.j_pelvis_tx = model.joint("pelvis_tx").qposadr[0]
        self.j_pelvis_tilt = model.joint("pelvis_tilt").qposadr[0]
        self.j_pelvis_list = model.joint("pelvis_list").qposadr[0]
        self.j_pelvis_rot = model.joint("pelvis_rotation").qposadr[0]

        self.d_pelvis_tz = model.joint("pelvis_tz").dofadr[0]
        self.d_pelvis_ty = model.joint("pelvis_ty").dofadr[0]
        self.d_pelvis_tx = model.joint("pelvis_tx").dofadr[0]
        self.d_pelvis_tilt = model.joint("pelvis_tilt").dofadr[0]
        self.d_pelvis_list = model.joint("pelvis_list").dofadr[0]
        self.d_pelvis_rot = model.joint("pelvis_rotation").dofadr[0]

        # All qpos indices except pelvis_tx (horizontal forward drift is translation-invariant)
        self.qpos_keep_idx = np.array(
            [i for i in range(model.nq) if i != self.j_pelvis_tx], dtype=np.int32
        )

        # Contact geom IDs for right and left feet + floor
        self.floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.r_heel_geoms = self._find_geom_ids(["calcn_skin_1_r", "calcn_skin_2_r", "calcn_skin_3_r"])
        self.r_toe_geoms = self._find_geom_ids(["toes_skin_1_r", "toes_skin_2_r"])
        self.l_heel_geoms = self._find_geom_ids(["calcn_skin_1_l", "calcn_skin_2_l", "calcn_skin_3_l"])
        self.l_toe_geoms = self._find_geom_ids(["toes_skin_1_l", "toes_skin_2_l"])

        self.total_mass = float(np.sum(model.body_mass))
        if self.total_mass <= 0:
            self.total_mass = body_mass
        self.body_weight = self.total_mass * 9.81

        # Build feature manifest dynamically
        self.specs: List[FeatureSpec] = [
            FeatureSpec("joint_pos", len(self.qpos_keep_idx), "Joint positions excluding translation-invariant pelvis_tx"),
            FeatureSpec("joint_vel", int(model.nv), "All generalized joint velocities qvel"),
            FeatureSpec("pelvis_pos_rel", 2, "Pelvis lateral position (world y) and height (world z)"),
            FeatureSpec("pelvis_lin_vel", 3, "Pelvis world linear velocity [vx, vy, vz]"),
            FeatureSpec("pelvis_ang_vel", 3, "Pelvis world angular velocity [wx, wy, wz]"),
            FeatureSpec("trunk_orientation", 8, "Pelvis euler [tilt, list, rot], world quat [w,x,y,z], upright z-projection"),
            FeatureSpec("trunk_ang_vel", 3, "Upper trunk world angular velocity [wx, wy, wz]"),
            FeatureSpec("pelvis_height", 1, "Explicit pelvis world height z (m)"),
            FeatureSpec("foot_contacts", 8, "Normalized heel/toe forces, binary contact flags, and foot heights (R, L)"),
        ]
        if self.include_muscle_states and model.na > 0:
            self.specs.append(
                FeatureSpec("muscle_states", int(model.na), "Hill-type muscle activation states mjData.act")
            )
        if self.include_prev_action:
            self.specs.append(
                FeatureSpec("prev_action", int(model.nu), "Previous control action")
            )
        self.specs.append(
            FeatureSpec("velocity_command", 2, "Commanded forward velocity v_cmd and current tracking error (v_cmd - vx)")
        )

        self.obs_dim: int = sum(s.dim for s in self.specs)

    def _find_geom_ids(self, names: List[str]) -> set:
        ids = set()
        for n in names:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            if gid >= 0:
                ids.add(gid)
        return ids

    def extract_contact_metrics(self, data: mujoco.MjData) -> Dict[str, float]:
        """Compute left/right heel & toe ground reaction forces and contact flags."""
        r_heel_f = 0.0
        r_toe_f = 0.0
        l_heel_f = 0.0
        l_toe_f = 0.0
        non_foot_floor_contact = False

        r_all = self.r_heel_geoms | self.r_toe_geoms
        l_all = self.l_heel_geoms | self.l_toe_geoms
        foot_all = r_all | l_all

        c_force = np.zeros(6, dtype=np.float64)
        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if g1 != self.floor_geom_id and g2 != self.floor_geom_id:
                continue
            other = g2 if g1 == self.floor_geom_id else g1
            mujoco.mj_contactForce(self.model, data, i, c_force)
            fn = float(max(0.0, c_force[0]))  # normal force along contact frame X
            if other in self.r_heel_geoms:
                r_heel_f += fn
            elif other in self.r_toe_geoms:
                r_toe_f += fn
            elif other in self.l_heel_geoms:
                l_heel_f += fn
            elif other in self.l_toe_geoms:
                l_toe_f += fn
            elif other not in foot_all:
                non_foot_floor_contact = True

        r_total = r_heel_f + r_toe_f
        l_total = l_heel_f + l_toe_f
        return {
            "r_heel_force": r_heel_f,
            "r_toe_force": r_toe_f,
            "r_total_force": r_total,
            "l_heel_force": l_heel_f,
            "l_toe_force": l_toe_f,
            "l_total_force": l_total,
            "r_contact": 1.0 if r_total > 15.0 else 0.0,
            "l_contact": 1.0 if l_total > 15.0 else 0.0,
            "non_foot_floor_contact": float(non_foot_floor_contact),
        }

    def extract_kinematics(self, data: mujoco.MjData) -> Dict[str, object]:
        """Extract verified pelvis, trunk, and lower-limb kinematics."""
        pelvis_pos = data.xpos[self.pelvis_id].copy()
        pelvis_quat = data.xquat[self.pelvis_id].copy()  # [w, x, y, z]
        pelvis_mat = data.xmat[self.pelvis_id].reshape(3, 3)

        # In pelvis local frame (+90 deg about X): local Y points world +Z (up)
        # Check world Z component of pelvis local up vector (column 1 of xmat)
        torso_up_z = float(pelvis_mat[2, 1])

        # World 6D velocity: mj_objectVelocity returns [ang_x, ang_y, ang_z, lin_x, lin_y, lin_z]
        pelvis_vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.pelvis_id, pelvis_vel6, 0)
        trunk_vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.torso_id, trunk_vel6, 0)

        tilt = float(data.qpos[self.j_pelvis_tilt])
        roll = float(data.qpos[self.j_pelvis_list])
        yaw = float(data.qpos[self.j_pelvis_rot])

        r_foot_x = float(data.xpos[self.calcn_r_id, 0])
        r_foot_z = float(min(data.xpos[self.calcn_r_id, 2], data.xpos[self.toes_r_id, 2]))
        l_foot_x = float(data.xpos[self.calcn_l_id, 0])
        l_foot_z = float(min(data.xpos[self.calcn_l_id, 2], data.xpos[self.toes_l_id, 2]))

        # Foot world linear velocities (for anti-slip penalty)
        r_vel6 = np.zeros(6, dtype=np.float64)
        l_vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.calcn_r_id, r_vel6, 0)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.calcn_l_id, l_vel6, 0)

        return {
            "pelvis_pos": pelvis_pos,
            "pelvis_quat": pelvis_quat,
            "torso_up_z": torso_up_z,
            "pelvis_lin_vel": pelvis_vel6[3:6].copy(),
            "pelvis_ang_vel": pelvis_vel6[0:3].copy(),
            "trunk_ang_vel": trunk_vel6[0:3].copy(),
            "tilt": tilt,
            "roll": roll,
            "yaw": yaw,
            "r_foot_x": r_foot_x,
            "r_foot_z": r_foot_z,
            "l_foot_x": l_foot_x,
            "l_foot_z": l_foot_z,
            "r_foot_lin_vel": r_vel6[3:6].copy(),
            "l_foot_lin_vel": l_vel6[3:6].copy(),
        }

    def build(
        self,
        data: mujoco.MjData,
        v_commanded: float,
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Assemble the full observation vector and return cached state diagnostics."""
        kin = self.extract_kinematics(data)
        con = self.extract_contact_metrics(data)

        qpos_feat = data.qpos[self.qpos_keep_idx]
        qvel_feat = np.clip(data.qvel.flat, -20.0, 20.0) / 5.0

        pelvis_pos = kin["pelvis_pos"]
        pelvis_pos_rel = np.array([pelvis_pos[1], pelvis_pos[2] - 0.94], dtype=np.float32)
        pelvis_lin_vel = kin["pelvis_lin_vel"]
        pelvis_ang_vel = kin["pelvis_ang_vel"] / 5.0

        trunk_orient = np.array(
            [
                kin["tilt"],
                kin["roll"],
                kin["yaw"],
                kin["pelvis_quat"][0],
                kin["pelvis_quat"][1],
                kin["pelvis_quat"][2],
                kin["pelvis_quat"][3],
                kin["torso_up_z"],
            ],
            dtype=np.float32,
        )
        trunk_ang_vel = kin["trunk_ang_vel"] / 5.0
        pelvis_height = np.array([pelvis_pos[2]], dtype=np.float32)

        bw = self.body_weight
        foot_contacts = np.array(
            [
                np.clip(con["r_heel_force"] / bw, 0.0, 3.0),
                np.clip(con["r_toe_force"] / bw, 0.0, 3.0),
                con["r_contact"],
                np.clip(con["l_heel_force"] / bw, 0.0, 3.0),
                np.clip(con["l_toe_force"] / bw, 0.0, 3.0),
                con["l_contact"],
                kin["r_foot_z"],
                kin["l_foot_z"],
            ],
            dtype=np.float32,
        )

        parts = [
            qpos_feat.astype(np.float32),
            qvel_feat.astype(np.float32),
            pelvis_pos_rel,
            pelvis_lin_vel.astype(np.float32),
            pelvis_ang_vel.astype(np.float32),
            trunk_orient,
            trunk_ang_vel.astype(np.float32),
            pelvis_height,
            foot_contacts,
        ]
        if self.include_muscle_states and self.model.na > 0:
            parts.append(np.clip(data.act.flat, 0.0, 1.0).astype(np.float32))
        if self.include_prev_action:
            parts.append(prev_action.astype(np.float32))

        vx = float(pelvis_lin_vel[0])
        cmd_feat = np.array([v_commanded, v_commanded - vx], dtype=np.float32)
        parts.append(cmd_feat)

        obs = np.concatenate(parts).astype(np.float32)
        diagnostics = {"kinematics": kin, "contacts": con}
        return obs, diagnostics

    def manifest(self) -> List[Dict[str, object]]:
        return [{"name": s.name, "dim": s.dim, "description": s.description} for s in self.specs]
