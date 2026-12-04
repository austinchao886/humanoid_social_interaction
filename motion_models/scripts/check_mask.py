"""Pair the full causal inference stream while perturbing hidden visitor channels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from motion_contracts.artifact import MUJOCO_TO_ISAACLAB
from motion_generation_model.data.observations import pelvis_angles
from motion_models.scripts.trial_policy import BenchmarkPolicy
from motion_models.scripts.masked_inference import MaskedReferencePolicy

DATA = Path("/new/data_collection")


def paired_episode(row, checkpoint):
    meta = json.loads((DATA / row["metadata_path"]).read_text())
    config = {"policy": {"model": "candidate"}, "_resolved": {"checkpoint_container": str(checkpoint)}}
    scene = "/sonic/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
    g1 = mujoco.MjModel.from_xml_path(scene)
    rng = np.random.default_rng(26)
    worst_hidden = 0.
    bearing_effect = 0.
    standalone_delta = 0.
    planned_delta = 0.
    hidden_plan_delta = 0.
    with np.load(DATA / row["trajectory_path"], allow_pickle=False) as d:
        names = d["joint_names"].tolist()
        limits = np.stack([g1.jnt_range[g1.joint(name).id] for name in names])
        policies = [BenchmarkPolicy(config, names, limits, MUJOCO_TO_ISAACLAB) for _ in range(3)]
        independent = MaskedReferencePolicy(checkpoint, names, limits, meta["skill_schedule"][0]["skill_id"])
        # The neutral startup pose is supplied to all three instances.
        arrays = {key: d[key] for key in d.files}
        for p in policies:
            p.model.intent_timeline = [{"time_s": 0., "intent": {
                "wave_greet": "attract_attention_wave_right_hand", "beckon": "beckon_come_closer_both_hands"
            }[meta["skill_schedule"][0]["skill_id"]]}]
            for tick in range(p.model.warmup_frames):
                p.warmup(tick, np.r_[arrays["measured_root_position_m"][0], arrays["measured_root_quat_wxyz"][0]],
                         arrays["measured_joint_pos_rad"][0])
        for tick in range(175):
            independent.warmup(tick, np.r_[arrays["measured_root_position_m"][0], arrays["measured_root_quat_wxyz"][0]],
                               arrays["measured_joint_pos_rad"][0])
        skill = meta["skill_schedule"][0]["skill_id"]
        for i, now in enumerate(arrays["time_s"]):
            robot = {"position_m": arrays["measured_root_position_m"][i], "root_quat_wxyz": arrays["measured_root_quat_wxyz"][i],
                     "joint_positions_rad": arrays["measured_joint_pos_rad"][i], "joint_velocities_rad_s": arrays["measured_joint_vel_rad_s"][i],
                     "root_velocity": np.r_[arrays["measured_root_lin_vel_m_s"][i], arrays["measured_root_ang_vel_rad_s"][i]],
                     "yaw_rad": float(pelvis_angles(arrays["measured_root_quat_wxyz"][i])[2])}
            origin = robot["position_m"][:2]
            delta = arrays["visitor_position_xy_m"][i, 0].astype(float) - origin
            base = {"position_m": origin + delta, "yaw_rad": float(arrays["visitor_yaw_rad"][i, 0]), "track_valid": True,
                    "attention": True, "velocity_m_s": arrays["visitor_velocity_xy_m_s"][i, 0]}
            nuisance = dict(base, position_m=origin + rng.uniform(.35, 3.) * delta, yaw_rad=rng.uniform(-np.pi, np.pi),
                            attention=False, velocity_m_s=rng.normal(0, 2, size=2))
            theta = np.deg2rad(35)
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            rotated = dict(base, position_m=origin + rotation @ delta)
            for phase in meta["skill_schedule"][1:]:
                if abs(phase["start_s"] - now) < 1e-6:
                    skill = phase["skill_id"]
                    for policy in policies:
                        policy.model.set_intent("wave" if phase["skill_id"] == "wave_greet" else "beckon", now)
            outputs = []
            for policy, visitor in zip(policies, (base, nuisance, rotated)):
                ref = policy.predict(SimpleNamespace(robot=robot, visitor=visitor, simulation_time_s=now))
                outputs.append(np.r_[ref.joint_positions, ref.pelvis_orientation_rpy])
            independent_result = independent.step(skill=skill, joints=robot["joint_positions_rad"],
                joint_velocities=robot["joint_velocities_rad_s"], root_pose=np.r_[robot["position_m"], robot["root_quat_wxyz"]],
                root_velocity=robot["root_velocity"], visitor_xy=base["position_m"], torso_yaw=robot["yaw_rad"])
            standalone_delta = max(standalone_delta, float(np.max(np.abs(independent_result.pose - outputs[0]))))
            if independent_result.future_pose is not None:
                tested = policies[0].model
                first = independent_result.start_frame - tested.ref_start
                hidden_plan = policies[1].model.ref
                hidden_plan_delta = max(hidden_plan_delta, float(np.max(np.abs(hidden_plan - tested.ref))))
                planned_delta = max(planned_delta, float(np.max(np.abs(independent_result.future_pose - tested.ref[first:]))))
            worst_hidden = max(worst_hidden, float(np.abs(outputs[0] - outputs[1]).max()))
            bearing_effect = max(bearing_effect, float(np.abs(outputs[0] - outputs[2]).max()))
    return {"episode": row["episode_id"], "skills": [s["skill_id"] for s in meta["skill_schedule"]], "frames": i + 1,
            "max_hidden_plan_delta_rad": hidden_plan_delta, "standalone_delta_rad": standalone_delta, "standalone_plan_delta_rad": planned_delta,
            "max_hidden_delta_rad": worst_hidden, "max_visible_bearing_delta_rad": bearing_effect}


def main(args):
    lines = (DATA / "data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl").read_text().splitlines()
    selected = {}
    for line in lines:
        row = json.loads(line)
        if row["split"] not in ("validation", "val"):
            continue
        meta = json.loads((DATA / row["metadata_path"]).read_text())
        if meta["provenance"]["parameters"]["source_metadata"]["recovery"] is None:
            key = tuple(s["skill_id"] for s in meta["skill_schedule"])
            selected.setdefault(key, row)
    results = [paired_episode(row, args.checkpoint) for row in selected.values()]
    ok = len(results) == 4 and all(max(r["standalone_delta_rad"], r["standalone_plan_delta_rad"], r["max_hidden_delta_rad"], r["max_hidden_plan_delta_rad"]) <= 2e-5 and r["max_visible_bearing_delta_rad"] > .03 for r in results)
    args.output.write_text(json.dumps({"passed": ok, "tolerance_rad": 2e-5, "paired_tests": results}, indent=2))
    if not ok:
        raise SystemExit("Mask or bearing positive control failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
