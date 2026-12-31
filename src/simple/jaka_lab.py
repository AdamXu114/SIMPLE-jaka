"""Shared world-space poses for the conference table, JAKA and the Isaac viewer."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from simple.datasets.jaka_schema import JAKA_JOINT_NAMES

DATA = Path(__file__).resolve().parents[2] / "data"
TABLE = DATA / "scenes/conference_table.xml"
ROBOT = DATA / "robots/jaka/Khan_mini_simplified_new_bigfeet.xml"
CUBE = "grasp_cube"
# Linux abstract socket for the original binary pose stream.
ENDPOINT = f"ipc://@simple-jaka-lab-{os.getuid()}"

# Wire order is independent of compiled body IDs. The right wrist has two underscores.
BODY_NAMES = (
    "base_link",
    "Left_hip_pitch_Link",
    "Left_hip_roll_Link",
    "Left_hip_yaw_Link",
    "Left_knee_Link",
    "Left_ankle_pitch_Link",
    "Left_ankle_roll_Link",
    "Right_hip_pitch_Link",
    "Right_hip_roll_Link",
    "Right_hip_yaw_Link",
    "Right_knee_Link",
    "Right_ankle_pitch_Link",
    "Right_ankle_roll_Link",
    "waist_yaw_Link",
    "Left_shoulder_pitch_Link",
    "Left_shoulder_roll_Link",
    "Left_shoulder_yaw_Link",
    "Left_elbow_Link",
    "Left_wrist_roll_Link",
    "Left_wrist_yaw_Link",
    "Right_shoulder_pitch_Link",
    "Right_shoulder_roll_Link",
    "Right_shoulder_yaw_Link",
    "Right_elbow_Link",
    "Right_wrist_roll_Link",
    "Right_wrist_yaw__Link",
    "Neck_yaw_Link",
    "Neck_pitch_Link",
)


def layout():
    world = ET.parse(TABLE).find("worldbody")
    start = world.find("site[@name='jaka_start']")
    cube = world.find(f"body[@name='{CUBE}']")
    return tuple(np.fromstring(node.attrib["pos"], sep=" ") for node in (start, cube))


def body_names():
    return [*BODY_NAMES, CUBE]


class LabKinematics:
    """Map SDK feedback to world poses without advancing the simulation."""

    def __init__(self):
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(ROBOT))
        self.data = mujoco.MjData(self.model)
        self.body_ids = [self.model.body(name).id for name in BODY_NAMES]
        self.joints = [self.model.joint(name).qposadr[0] for name in JAKA_JOINT_NAMES]
        self.start, cube = layout()
        self.cube_pose = [*cube, 1, 0, 0, 0]

    def frame(self, base_pos_w, sim_base_quat_wxyz, joint_pos):
        import mujoco

        if (
            np.shape(base_pos_w) != (3,)
            or np.shape(sim_base_quat_wxyz) != (4,)
            or np.shape(joint_pos) != (len(self.joints),)
        ):
            raise ValueError("Expected base XYZ, quaternion wxyz and 27 JAKA joints")
        qpos = self.data.qpos
        qpos[:3] = base_pos_w
        qpos[3:7] = sim_base_quat_wxyz
        qpos[self.joints] = joint_pos
        if not np.isfinite(qpos).all() or not np.isclose(np.linalg.norm(qpos[3:7]), 1):
            raise ValueError("Expected finite feedback and a unit base quaternion")
        mujoco.mj_forward(self.model, self.data)
        bodies = np.column_stack(
            (self.data.xpos[self.body_ids], self.data.xquat[self.body_ids])
        )
        return np.vstack((bodies, self.cube_pose))

    def sdk_frame(self, state):
        # Only body_pos_w[0] is populated. body_quat_w[0] is the IMU orientation.
        try:
            return self.frame(
                state["body_pos_w"][0], state["sim_base_quat_wxyz"], state["joint_pos"]
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "Expected SDK simulation state with body_pos_w[0], "
                "sim_base_quat_wxyz and joint_pos"
            ) from exc


def initial_frame():
    fk = LabKinematics()
    arm = [0, -1.57, 0, 1.57, 0, 0.3]
    joints = [0] * 13 + arm * 2 + [0, 0]
    return body_names(), fk.frame(fk.start, [1, 0, 0, 0], joints)
