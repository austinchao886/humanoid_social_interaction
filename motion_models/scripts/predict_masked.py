"""Re-run the delivered policy on one recorded episode without starting a tracker."""
import argparse
import json
from pathlib import Path

from common.scripts.sonic_python import use_sonic_python

if __name__ == "__main__":
    use_sonic_python("motion_models.scripts.predict_masked")

import mujoco
import numpy as np
import torch

from motion_models.scripts.masked_flow import pelvis_angles
from motion_models.scripts.masked_inference import MaskedReferencePolicy
from common.scripts.workspace import WORKSPACE_ROOT as ROOT

SCENE = ROOT / "third_party/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"


def main(args):
    torch.set_num_threads(1)
    meta = json.loads(args.episode.with_suffix(".json").read_text())
    schedule = meta["skill_schedule"]
    sim = mujoco.MjModel.from_xml_path(str(SCENE))
    with np.load(args.episode, allow_pickle=False) as archive:
        source = {key: archive[key] for key in archive.files}
    names = source["joint_names"].tolist()
    limits = np.stack([sim.jnt_range[sim.joint(name).id] for name in names])
    policy = MaskedReferencePolicy(args.checkpoint, names, limits, schedule[0]["skill_id"])
    root = np.column_stack((source["measured_root_position_m"], source["measured_root_quat_wxyz"]))
    rates = np.column_stack((source["measured_root_lin_vel_m_s"], source["measured_root_ang_vel_rad_s"]))
    for tick in range(policy.warmup_ticks):
        policy.warmup(tick, root[0], source["measured_joint_pos_rad"][0])
    plans = []
    starts = []
    poses = []
    for frame, seconds in enumerate(source["time_s"]):
        skill = next(s["skill_id"] for s in reversed(schedule) if s["start_s"] <= seconds + 1e-8)
        # Core episodes contain pelvis orientation. The live adapter uses measured torso yaw.
        ref = policy.step(skill=skill, joints=source["measured_joint_pos_rad"][frame],
                          joint_velocities=source["measured_joint_vel_rad_s"][frame], root_pose=root[frame],
                          root_velocity=rates[frame], visitor_xy=source["visitor_position_xy_m"][frame, 0],
                          torso_yaw=float(pelvis_angles(root[frame, 3:])[2]), observation_time_s=seconds)
        poses.append(ref.pose)
        if ref.future_pose is not None:
            starts.append(ref.start_frame)
            plans.append(ref.future_pose)
    predictions = np.asarray(poses)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite reference")
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, time_s=source["time_s"], joint_names=source["joint_names"],
                            sonic_reference=predictions, future_start_frames=starts, future_references=np.asarray(plans))
    print(f"Saved {len(poses)} reference frames and {len(plans)} replans to {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("episode", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
