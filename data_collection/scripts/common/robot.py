"""G1 joint ordering used by the recorded trajectories and reference exporters."""

G1_JOINT_NAMES = (
    [
        f"{side}_{part}_joint"
        for side in ["left", "right"]
        for part in [
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        ]
    ]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [
        f"{side}_{part}_joint"
        for side in ["left", "right"]
        for part in [
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        ]
    ]
)
