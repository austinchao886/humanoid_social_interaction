"""Convert named ARDY poses to a 50 Hz demonstration without altering world yaw."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def resample(data, skill):
    times = data["time_s"]
    names = data["joint_names"]
    joints = data["joint_pos_rad"]
    rates = data["joint_vel_rad_s"]
    root = data["root_pose_wxyz_m"]
    n = len(times)
    if (n < 2 or times.shape != (n,) or not np.allclose(times, np.arange(n) / 25)
            or names.shape != (29,) or len(set(names)) != 29 or not skill.strip()
            or joints.shape != (n, 29) or rates.shape != joints.shape or root.shape != (n, 7)
            or not all(np.isfinite(x).all() for x in (root, joints, rates))
            or not np.allclose(np.linalg.norm(root[:, 3:], axis=1), 1, atol=1e-5)):
        raise ValueError("Expected a 25 Hz finite G1 clip with unit quaternions and a skill")
    ticks = np.arange(2 * n) / 50
    query = np.minimum(ticks, times[-1])
    rotations = Rotation.from_quat(np.roll(root[:, 3:], -1, axis=1))
    quats = np.roll(Slerp(times, rotations)(query).as_quat(), 1, axis=1)
    flips = np.sum(quats[1:] * quats[:-1], axis=1) < 0
    quats[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]

    def interpolate(values):
        return np.column_stack([np.interp(query, times, v) for v in values.T])

    velocity = interpolate(rates)
    velocity[-1] = 0  # The final half-frame holds the last pose.
    return dict(time_s=ticks, skill_id=skill, joint_names=names,
                reference_joint_pos_rad=interpolate(joints), reference_joint_vel_rad_s=velocity,
                reference_root_quat_wxyz=quats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--skill", required=True)
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as source:
        reference = resample(source, args.skill)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **reference)
