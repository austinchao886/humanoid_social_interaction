"""Map a synchronized SONIC capture to Dataset Contract v1 paired arrays."""
import numpy as np


def paired_fields(data):
    xy = data["visitor_xy_yaw"][:, :2]
    return dict(
        measured_joint_pos_rad=data["measured32"][:, :29],
        measured_joint_vel_rad_s=data["measured_joint_vel_rad_s"],
        measured_root_position_m=data["root_pose"][:, :3],
        measured_root_quat_wxyz=data["root_pose"][:, 3:7],
        measured_root_lin_vel_m_s=data["root_velocity"][:, :3],
        measured_root_ang_vel_rad_s=data["root_velocity"][:, 3:],
        reference_joint_pos_rad=data["target32"][:, :29],
        reference_joint_vel_rad_s=data["target_joint_vel_rad_s"],
        reference_root_quat_wxyz=data["target_root_quat_wxyz"],
        visitor_position_xy_m=xy[:, None, :],
        visitor_yaw_rad=data["visitor_xy_yaw"][:, 2:3],
        visitor_velocity_xy_m_s=(np.diff(xy, axis=0, prepend=xy[:1]) / 0.02)[:, None, :],
    )
