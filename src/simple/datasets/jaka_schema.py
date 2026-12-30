"""Raw OpenHLM feature order shared by the recorder and offline converter."""

from simple.jaka_rl.config import JOINT_NAMES

JAKA_JOINT_NAMES = list(JOINT_NAMES)
OPENHLM_STATE_NAMES = JAKA_JOINT_NAMES + ["root_roll", "root_pitch", "yaw_vel"]
OPENHLM_ACTION_NAMES = (
    OPENHLM_STATE_NAMES
    + ["anchor_lin_vel_x", "anchor_lin_vel_y", "anchor_lin_vel_z"]
    + ["anchor_pos_w_x", "anchor_pos_w_y", "anchor_pos_w_z"]
    + ["anchor_quat_w_w", "anchor_quat_w_x", "anchor_quat_w_y", "anchor_quat_w_z"]
)
