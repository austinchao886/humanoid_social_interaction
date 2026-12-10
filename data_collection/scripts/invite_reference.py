"""Compose review references from measured G1 turn steps and a two-hand exhibit gesture."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT


# Inclusive 50 Hz samples of a right rear footfall with continuous left support.
SOURCE = "0-row-0075"
FIRST = 691
LAST = 782


def smooth_step(t, start, stop):
    u = np.clip((t - start) / (stop - start), 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def arm_target(model, data, names, side, exhibit_side, exhibit, turn_deg=45, shoulder_trim_deg=(0, 0), shoulder_seed_deg=None):
    active = side == exhibit_side
    indices = [i for i, name in enumerate(names) if name.startswith(side + "_") and
               any(part in name for part in ("shoulder", "elbow", "wrist"))]
    ids = [model.joint(names[i]).id for i in indices]
    addr = model.jnt_qposadr[ids]
    neutral = data.qpos[addr].copy()
    shoulder = data.body(side + "_shoulder_pitch_link").xpos.copy()
    hand = data.body(side + "_wrist_yaw_link")
    elbow = data.body(side + "_elbow_link")
    torso = data.body("torso_link").xmat.reshape(3, 3).copy()
    target_dir = exhibit - shoulder
    target_dir /= np.linalg.norm(target_dir)
    if active:
        wrist_goal = shoulder + 0.40 * target_dir
        elbow_goal = shoulder + 0.181 * target_dir
    else:
        # Keep this elbow tucked; the shorter forearm reaches across the chest.
        elbow_goal = shoulder + torso @ [0.045, 0., -0.158]
        towards = exhibit - elbow_goal
        towards /= np.linalg.norm(towards)
        wrist_goal = elbow_goal + 0.177 * towards
        target_dir = towards

    def residual(angles):
        data.qpos[addr] = angles
        mujoco.mj_kinematics(model, data)
        axes = hand.xmat.reshape(3, 3)
        upper = elbow.xpos - shoulder
        forearm = hand.xpos - elbow.xpos
        extension = .9 * (upper / np.linalg.norm(upper) - forearm / np.linalg.norm(forearm)) if active else []
        return np.r_[extension, 5 * (hand.xpos - wrist_goal), 2 * (elbow.xpos - elbow_goal),
                     .38 * (axes[:, 0] - target_dir), .075 * (axes[2, 2] - 1),
                     .015 * (angles - neutral)]

    low, high = model.jnt_range[ids].T
    seed = neutral.copy()
    if active and shoulder_seed_deg is not None:
        yaw_index = indices.index(names.index(f"{side}_shoulder_yaw_joint"))
        seed[yaw_index] = np.deg2rad(shoulder_seed_deg) * (1 if side == "right" else -1)
    solution = least_squares(residual, np.clip(seed, low, high), bounds=(low, high))
    target = solution.x.copy()
    if active:
        # Measured SONIC tracking at the held pose leaves shoulder and elbow flexion.
        # Apply a partial, mirrored correction on the exhibit arm only.
        sign = 1 if side == "right" else -1
        offsets = {"shoulder_pitch": -.17, "shoulder_roll": sign * .13,
                   "shoulder_yaw": sign * .24, "elbow": .32, "wrist_roll": sign * .17}
        rear_fraction = (turn_deg - 45) / 45
        offsets["shoulder_pitch"] += np.deg2rad(13 * rear_fraction + shoulder_trim_deg[0])
        offsets["shoulder_roll"] -= sign * np.deg2rad(16 * rear_fraction + shoulder_trim_deg[1])
        for joint, offset in offsets.items():
            index = indices.index(names.index(f"{side}_{joint}_joint"))
            target[index] += offset
    return indices, np.clip(target, low + .001, high - .001)


def retarget_foot(model, data, names, positions, angles, foot):
    # Preserve the recorded leg timing and retarget the rear placement or planted swivel.
    leg = [names.index(f"{foot}_{joint}_joint") for joint in
           ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    ids = [model.joint(names[i]).id for i in leg]
    addr = model.jnt_qposadr[ids]
    low, high = model.jnt_range[ids].T
    for i, (pose, rpy) in enumerate(zip(positions, angles)):
        phase = smooth_step(i + FIRST, 744, 767)
        if phase == 0:
            continue
        data.qpos[3:7] = np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1)
        initial = pose[leg].copy()
        data.qpos[addr] = initial
        mujoco.mj_kinematics(model, data)
        ankle = data.body(foot + "_ankle_roll_link")
        target = ankle.xpos.copy()
        orient = ankle.xmat.reshape(3, 3).copy()
        if foot == "right":
            target += [-.058 * phase, 0, .040 * np.sin(np.pi * phase)]
        else:
            swivel = Rotation.from_euler("z", -30 * phase, degrees=True).as_matrix()
            orient = swivel @ orient

        def error(x):
            data.qpos[addr] = x
            mujoco.mj_kinematics(model, data)
            return np.r_[8 * (ankle.xpos - target), ankle.xmat - orient.ravel(), .02 * (x - initial)]

        pose[leg] = least_squares(error, initial, bounds=(low, high)).x


def mirrored_channels(values, names):
    opposite = [name.replace("right_", "left_", 1) if name.startswith("right_")
                else name.replace("left_", "right_", 1) for name in names]
    signs = [-1 if "roll" in name or "yaw" in name else 1 for name in names]
    return values[..., [names.index(name) for name in opposite]] * signs


def compose(collection, scene, side, output, turn_deg=45, *, source_episode=SOURCE, first_frame=FIRST,
            yaw_trim_deg=0, shoulder_trim_deg=(0, 0), shoulder_seed_deg=None):
    if not 45 <= turn_deg <= 90 or side not in ("left", "right") or first_frame < 0:
        raise ValueError("Expected a left or right turn of 45–90 degrees and a nonnegative source frame")
    window = slice(first_frame, first_frame + LAST - FIRST + 1)
    with np.load(collection / "episodes" / (source_episode + ".npz"), allow_pickle=False) as sample:
        names = sample["joint_names"].tolist()
        source = sample["measured_joint_pos_rad"]
        if window.stop > len(source):
            raise ValueError("The turn window exceeds the measured source")
        neutral = source[0].copy()
        positions = gaussian_filter1d(source[window], 1.4, axis=0, mode="nearest")
        quats = sample["measured_root_quat_wxyz"][window]
        angles = Rotation.from_quat(np.roll(quats, -1, axis=1)).as_euler("xyz")
        init_root = sample["measured_root_position_m"][first_frame]
    angles = gaussian_filter1d(np.unwrap(angles, axis=0), 1.4, axis=0, mode="nearest")
    # Begin facing the visitor, end with the chest halfway toward the exhibit.
    angles[:, 2] -= angles[0, 2]
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    for foot in ("right", "left"):
        retarget_foot(model, data, names, positions, angles, foot)
    if side == "left":
        positions = mirrored_channels(positions, names)
        neutral = mirrored_channels(neutral, names)
        angles[:, [0, 2]] *= -1
    times = np.arange(350) / 50
    frames = np.clip(np.arange(len(times)) - 85, 0, LAST - FIRST)
    lower = [i for i, n in enumerate(names) if not ("shoulder" in n or "elbow" in n or "wrist" in n)]
    prep = smooth_step(times, .45, 1.65)[:, None]
    q = np.tile(neutral, (len(times), 1))
    q[:, lower] += prep * (positions[frames][:, lower] - neutral[lower])
    rpy = angles[frames].copy()
    sign = -1 if side == "right" else 1
    # Turn the pelvis through the extra arc while the exhibit-side foot is free.
    extra_yaw = np.deg2rad(turn_deg - 45)
    rpy[:, 2] += sign * extra_yaw * smooth_step(times, 2.52, 3.60)
    waist = names.index("waist_yaw_joint")
    reach = smooth_step(times, 1.8, 3.85)
    q[:, waist] += reach * (sign * np.deg2rad(turn_deg + 1) - rpy[-1, 2] - q[-1, waist])

    addr = [model.joint(n).qposadr[0] for n in names]
    data.qpos[:3] = [0, 0, init_root[2]]
    data.qpos[3:7] = np.roll(Rotation.from_euler("xyz", rpy[-1]).as_quat(), 1)
    data.qpos[addr] = q[-1]
    mujoco.mj_kinematics(model, data)
    exhibit = data.body("invite_exhibit").xpos.copy() + [0, 0, .89]
    for arm in ("left", "right"):
        ix, target = arm_target(model, data, names, arm, side, exhibit, turn_deg, shoulder_trim_deg, shoulder_seed_deg)
        q[:, ix] += reach[:, None] * (target - neutral[ix])

    # Keep the hand IK target in exhibit coordinates. Compensate the measured
    # torso tracking error in the timed pelvis and waist reference.
    rear_bias = -15 if side == "right" else -10
    pelvis_bias = np.interp(turn_deg, [45, 90], [6, rear_bias]) + yaw_trim_deg
    waist_bias = np.interp(turn_deg, [45, 90], [6, -3])
    rpy[:, 2] += sign * np.deg2rad(pelvis_bias) * reach
    q[:, waist] += sign * np.deg2rad(waist_bias) * reach
    rotations = np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1, axis=1)
    np.savez_compressed(output, skill_id="invite_to_exhibit", time_s=times, joint_names=names,
                        reference_joint_pos_rad=q, reference_root_quat_wxyz=rotations,
                        reference_joint_vel_rad_s=np.gradient(q, times, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--turn-deg", type=float, default=45)
    parser.add_argument("--collection", type=Path, default=DATA_COLLECTION_ROOT / "data/processed/multi_skill/turn_steps_teacher_v1")
    args = parser.parse_args()
    compose(args.collection, WORKSPACE_ROOT / args.scene, args.side, args.output, args.turn_deg)
