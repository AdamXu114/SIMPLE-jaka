"""Raw Khan Mini feedback order in B12 recordings and SDK state messages."""

JAKA_JOINT_NAMES = [
    "Left_hip_pitch_joint",
    "Left_hip_roll_joint",
    "Left_hip_yaw_joint",
    "Left_knee_joint",
    "Left_ankle_pitch_joint",
    "Left_ankle_roll_joint",
    "Right_hip_pitch_joint",
    "Right_hip_roll_joint",
    "Right_hip_yaw_joint",
    "Right_knee_joint",
    "Right_ankle_pitch_joint",
    "Right_ankle_roll_joint",
    "waist_yaw_joint",
    "Left_shoulder_pitch_joint",
    "Left_shoulder_roll_joint",
    "Left_shoulder_yaw_joint",
    "Left_elbow_joint",
    "Left_wrist_roll_joint",
    "Left_wrist_yaw_joint",
    "Right_shoulder_pitch_joint",
    "Right_shoulder_roll_joint",
    "Right_shoulder_yaw_joint",
    "Right_elbow_joint",
    "Right_wrist_roll_joint",
    "Right_wrist_yaw_joint",
    "Neck_yaw_joint",
    "Neck_pitch_joint",
]
OPENHLM_STATE_NAMES = JAKA_JOINT_NAMES + ["root_roll", "root_pitch", "yaw_vel"]
OPENHLM_ACTION_NAMES = (
    OPENHLM_STATE_NAMES
    + ["anchor_lin_vel_x", "anchor_lin_vel_y", "anchor_lin_vel_z"]
    + ["anchor_pos_w_x", "anchor_pos_w_y", "anchor_pos_w_z"]
    + ["anchor_quat_w_w", "anchor_quat_w_x", "anchor_quat_w_y", "anchor_quat_w_z"]
)
