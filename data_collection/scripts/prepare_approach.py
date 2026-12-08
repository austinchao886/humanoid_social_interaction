"""Match native planner targets to MuJoCo measurements and package a paired collection."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import yaml

from data_collection.scripts.approach_takeover import correction_segment
from data_collection.scripts.yield_metrics import yield_metrics
from data_collection.scripts.range_approach_metrics import range_metrics
from data_collection.scripts.pilot_metrics import pilot_metrics
from data_collection.scripts.approach_quality import turn_first_metrics
from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH, DATA_COLLECTION_ROOT
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.validation.validate_dataset import sha256_file, validate


EPISODE = "approach-turn-follow-001"


def measure(physics, cfg):
    t = physics["time_s"]
    robot = physics["qpos"][:, :2]
    visitor = physics["visitor_xy_yaw"][:, :2]
    delta = visitor - robot
    distance = np.linalg.norm(delta, axis=1)
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - physics["torso_yaw"]
    error = np.degrees(abs(np.arctan2(np.sin(angle), np.cos(angle))))
    turn = (t >= cfg["turn_start_s"]) & (t < cfg["turn_end_s"])
    walk = (t >= cfg["walk_start_s"]) & (t < cfg["walk_end_s"])
    final = t >= t[-1] - 2
    cmds = physics["commands"]
    turning = (cmds[:, 0] >= cfg["turn_start_s"]) & (cmds[:, 0] < cfg["turn_end_s"])
    visitor_turn = np.unwrap(physics["visitor_xy_yaw"][turn, 2])
    visitor_turn_degrees = float(np.degrees(abs(visitor_turn[-1] - visitor_turn[0])))
    visitor_turn_drift = np.linalg.norm(visitor[turn] - visitor[turn][0], axis=1).max()
    within_band = abs(distance[walk] - cfg["desired_distance_m"]) <= 0.10
    metrics = {
        "visitor_turn_degrees": visitor_turn_degrees,
        "visitor_turn_displacement_m": float(visitor_turn_drift),
        "walk_distance_in_band_fraction": float(within_band.mean()),
        "initial_distance_m": float(distance[0]),
        "turn_distance_range_m": [float(distance[turn].min()), float(distance[turn].max())],
        "turn_max_pelvis_displacement_m": float(
            np.linalg.norm(robot[turn] - robot[turn][0], axis=1).max()
        ),
        "turn_idle_fraction": float(np.mean(cmds[turning, 1] == 0)),
        "visitor_walk_displacement_m": float(np.linalg.norm(visitor[walk][-1] - visitor[walk][0])),
        "robot_follow_displacement_m": float(np.linalg.norm(robot[-1] - robot[walk][0])),
        "walking_distance_range_m": [float(distance[walk].min()), float(distance[walk].max())],
        "final_distance_m": float(distance[-1]),
        "final_2s_distance_range_m": [float(distance[final].min()), float(distance[final].max())],
        "max_facing_error_deg": float(error.max()),
        "contact_samples": int(physics["contact"].sum()),
    }
    passed = (
        abs(distance[0] - cfg["initial_distance_m"]) < 0.01
        and np.all(abs(distance[turn | final] - cfg["desired_distance_m"]) <= 0.10)
        and visitor_turn_degrees >= 175
        and visitor_turn_drift < 0.01
        and metrics["visitor_walk_displacement_m"] > 0.8
        and metrics["turn_max_pelvis_displacement_m"] <= 0.06
        and metrics["turn_idle_fraction"] >= 0.95
        and metrics["robot_follow_displacement_m"] > 0.8
        and not metrics["contact_samples"]
        and error.max() <= 15
    )
    return dict(metrics, behavior_passed=bool(passed))


def prepare(raw, dest):
    cfg = yaml.safe_load((raw / "settings.yaml").read_text())["approach_visitor"]
    with np.load(raw / "physics.npz", allow_pickle=False) as bundle:
        sim = dict(bundle)
    with np.load(raw / "planner.npz", allow_pickle=False) as bundle:
        planner = dict(bundle)
    route_id = cfg.get("route_id")
    episode_id = route_id.replace("_","-") + "-001" if route_id else EPISODE
    if cfg.get("range_approach"):
        full_range = range_metrics(sim, cfg)
        write_json(raw / "range_metrics.json", full_range)
        if not full_range["behavior_passed"]:
            raise ValueError(f"Range approach failed: {full_range}")
    if "takeover" in cfg:
        metrics = None
    elif cfg.get("range_approach"):
        metrics = full_range
    elif "yield_response" in cfg:
        metrics = yield_metrics(sim, cfg)
    elif "pilot_motion" in cfg:
        metrics = pilot_metrics(sim, cfg)
    else:
        metrics = turn_first_metrics(sim, cfg) if route_id else measure(sim, cfg)
    if metrics is not None:
        write_json(raw / "metrics.json", metrics)
    if metrics is not None and not metrics["behavior_passed"]:
        raise ValueError(f"Behavior gates failed: {metrics}")
    # Match the measured angles in the very same packet as the tracked joint reference.
    errors, nn = cKDTree(sim["joints"]).query(planner["body_q_measured"], k=2)
    rows = nn[:, 0]
    t = sim["time_s"][rows]
    with (raw / "controller/motion_name.csv").open() as stream:
        labels = {int(r["index"]): r["motion_name"] for r in csv.DictReader(stream)}
    if "takeover" in cfg:
        modes = np.array([labels.get(i, "") for i in planner["index"]])
        event = json.loads((raw / "intervention.json").read_text())
        section, metrics = correction_segment(sim, t, modes, event, cfg["takeover"])
        write_json(raw / "metrics.json", metrics)
        if not metrics["behavior_passed"]:
            raise ValueError(f"Correction failed: {metrics}")
        rows, t, errors = rows[section], t[section], errors[section]
        planner = {key: values[section] for key, values in planner.items()}
    if (
        not np.isfinite(errors).all()
        or errors[:, 0].max() > 2e-6
        or errors[:, 1].min() <= 2e-6
        or np.any(np.diff(rows) <= 0)
        or np.any(np.diff(planner["index"]) != 1)
        or np.diff(t).max() > 0.05
        or ("takeover" not in cfg and (
            t[0] > 0.05 or sim["time_s"][-1] - t[-1] > 0.05
            or any(labels.get(i) != "planner_motion" for i in planner["index"])
        ))
    ):
        raise ValueError("Native planner references do not uniquely align over the whole route")
    sources = [
        "physics.npz",
        "planner.npz",
        "settings.yaml",
        "source_commit.txt",
        "source.patch",
        "controller/motion_name.csv",
        "image_id.txt",
        "vendor_sha256.txt",
        "stand_sha256.txt",
    ]
    if "takeover" in cfg:
        sources.append("intervention.json")
    provenance = {
        "sources": [{"uri": str(raw / n), "sha256": sha256_file(raw / n)} for n in sources],
        "steps": [
            {"program": "collect_approach", "version": "1"},
            {"program": "prepare_approach", "version": "1"},
        ],
        "parameters": {
            "max_joint_match_l2_rad": float(errors[:, 0].max()),
            "first_physics_time_s": float(t[0]),
            "native_index_bounds": [int(planner["index"][0]), int(planner["index"][-1])],
            "scenario": cfg,
            "behavior": metrics,
        },
    }
    fields = dict(
        measured_joint_pos_rad=sim["joints"][rows],
        measured_joint_vel_rad_s=sim["joint_velocities"][rows],
        measured_root_position_m=sim["qpos"][rows, :3],
        measured_root_quat_wxyz=sim["qpos"][rows, 3:7],
        measured_root_lin_vel_m_s=sim["root_velocity"][rows, :3],
        measured_root_ang_vel_rad_s=sim["root_velocity"][rows, 3:],
        reference_joint_pos_rad=planner["body_q_target"],
        reference_root_quat_wxyz=planner["base_quat_target"],
        visitor_position_xy_m=sim["visitor_xy_yaw"][rows, None, :2],
        visitor_yaw_rad=sim["visitor_xy_yaw"][rows, None, 2],
        visitor_velocity_xy_m_s=sim["visitor_velocity"][rows, None, :],
    )
    contract = json.loads(DATASET_CONTRACT_PATH.read_text())
    registry_path = DATA_COLLECTION_ROOT / "data/skills.json"
    registry = json.loads(registry_path.read_text())
    frames = {
        key: {
            "frame_id": "pelvis" if key == "measured_root_ang_vel_rad_s" else "world",
            "axes": "Right-handed +X forward, +Y left, +Z up",
        }
        for key in fields
        if contract["arrays"][key].get("requires_frame")
    }
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / dest.name
        episodes = folder / "episodes"
        episodes.mkdir(parents=True)
        npz = episodes / f"{episode_id}.npz"
        metadata = episodes / f"{episode_id}.json"
        times = t - t[0]
        np.savez_compressed(
            npz,
            time_s=times,
            joint_names=sim["names"],
            visitor_ids=np.array(["visitor_1"]),
            **{k: np.ascontiguousarray(v, dtype=np.float32) for k, v in fields.items()},
        )
        write_json(
            metadata,
            dict(
                episode_id=episode_id,
                collection_id=dest.name,
                provenance=provenance,
                group_id=cfg.get("group_id", route_id or "straight-turn-away-v1"),
                frames=frames,
                skill_schedule=[
                    dict(start_s=0.0, end_s=float(times[-1] + 0.02), skill_id="approach_visitor")
                ],
                timing=dict(
                    time_basis="episode_relative_seconds",
                    nominal_hz=50,
                    sampling_mode="measured_timestamps",
                    alignment="reference_at_t_measured_at_t",
                    alignment_evidence="Each native reference and measured joint vector share one g1_debug packet. "
                    "All 29 measured angles identify a unique physics substep and timestamp.",
                ),
                validation=dict(status="pending", validator_version="1.0.0", validated_at=None),
            ),
        )
        robot = folder / "robot.json"
        write_json(robot, {"robot_model": "g1_29dof", "joint_names": sim["names"].tolist()})
        write_json(
            folder / "collection.json",
            dict(
                collection_id=dest.name,
                record_type="paired",
                skill_ids=["approach_visitor"],
                contract=dict(
                    id=contract["id"],
                    version=contract["version"],
                    sha256=sha256_file(DATASET_CONTRACT_PATH),
                ),
                skill_registry=dict(
                    id=registry["registry_id"],
                    version=registry["registry_version"],
                    sha256=sha256_file(registry_path),
                ),
                robot_spec=dict(path=robot.name, sha256=sha256_file(robot)),
                created_at=datetime.now(timezone.utc).isoformat(),
                generation=provenance,
                grouping_policy=dict(
                    id="visitor_route", description="Keep repeats of this visitor route together."
                ),
            ),
        )
        entry = dict(
            episode_id=episode_id,
            trajectory_path=str(npz.relative_to(folder)),
            trajectory_sha256=sha256_file(npz),
            metadata_path=str(metadata.relative_to(folder)),
            metadata_sha256=sha256_file(metadata),
        )
        (folder / "manifest.jsonl").write_text(json.dumps(entry) + "\n")
        report = validate(folder, DATASET_CONTRACT_PATH, registry_path, for_training=True)
        write_json(raw / "validation.json", report)
        if report["status"] != "passed":
            raise ValueError(f"Dataset Contract v1 validation failed: {report}")
        folder.rename(dest)
    print(f"Paired {len(t)} samples; max matching error {errors[:, 0].max():.2e} rad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("collection", type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.collection)
