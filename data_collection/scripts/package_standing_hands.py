"""Admit synchronized standing-skill replays to Dataset Contract v1."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT, DATASET_CONTRACT_PATH
from data_collection.scripts.validation.validate_dataset import sha256_file, validate
from data_collection.scripts.validation.validate_selection import validate as validate_selection


def save(path, value):
    write_json(path, value, indent=2)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def episode(source_dir, collection, robot, contract):
    info = json.loads((source_dir / "source.json").read_text())
    episode_id = info.get("episode_id", info["group"])
    run_dir = WORKSPACE_ROOT / json.loads((source_dir / "run.json").read_text())["output"]
    data_file = run_dir / "synchronized.npz"
    with np.load(data_file, allow_pickle=False) as data:
        if np.any(data["visitor_contact"]):
            raise ValueError(f"Visitor contact in {run_dir}")
        names = data["joint_names"].tolist()
        if robot and names != robot:
            raise ValueError("Joint order changed across trials")
        t = data["physics_time_s"] - data["physics_time_s"][0]
        if not np.allclose(np.diff(t), 0.02, atol=1e-7, rtol=0):
            raise ValueError("Measured time discontinuity")
        skills = data["skill"]
        starts = np.r_[0, np.flatnonzero(skills[1:] != skills[:-1]) + 1]
        bounds = np.r_[t[starts], t[-1] + 0.02]
        schedule = [
            dict(start_s=float(bounds[i]), end_s=float(bounds[i + 1]), skill_id=str(skills[idx]))
            for i, idx in enumerate(starts)
        ]
        xy = data["visitor_xy_yaw"][:, :2]
        fields = dict(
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
        file = collection / "episodes" / (episode_id + ".npz")
        np.savez_compressed(
            file,
            time_s=t,
            joint_names=np.array(names),
            visitor_ids=np.array(["visitor_1"]),
            **{k: np.ascontiguousarray(v, dtype=np.float32) for k, v in fields.items()},
        )
    frames = {
        k: dict(
            frame_id="pelvis" if k == "measured_root_ang_vel_rad_s" else "world",
            axes="Right-handed +X forward, +Y left, +Z up",
        )
        for k in fields
        if contract["arrays"][k].get("requires_frame")
    }
    provenance = dict(
        sources=[
            dict(uri=str(data_file.relative_to(WORKSPACE_ROOT)), sha256=sha256_file(data_file)),
            dict(uri=info["member"], sha256=info["source_sha256"]),
        ],
        steps=[dict(program="standing_hand_collection", version="1")],
        parameters=dict(
            archive_sha256=info["archive_sha256"],
            original_split=info["split"],
            teacher_entry=info.get("teacher_entry", "full_reach"),
            reference_source="Near source right arm with standing pelvis and legs; native wave/beckon during gestures",
        ),
    )
    timing = dict(
        time_basis="episode_relative_seconds",
        nominal_hz=50,
        sampling_mode="measured_timestamps",
        alignment="reference_at_t_measured_at_t",
        alignment_evidence="Pre-step snapshot aligned to indexed frame in most recently published SONIC packet; response sampled 20 ms later.",
    )
    meta = file.with_suffix(".json")
    save(
        meta,
        dict(
            episode_id=episode_id,
            collection_id=collection.name,
            group_id=info["group"],
            skill_schedule=schedule,
            timing=timing,
            provenance=provenance,
            frames=frames,
            validation=dict(status="pending", validator_version="1.0.0", validated_at=None),
        ),
    )
    item = dict(
        episode_id=episode_id,
        trajectory_path="episodes/" + file.name,
        trajectory_sha256=sha256_file(file),
        metadata_path="episodes/" + meta.name,
        metadata_sha256=sha256_file(meta),
    )
    return names, item, sorted(set(skills.tolist())), info["split"], info["group"]


def package(source, name, gesture_switches=False):
    root = DATA_COLLECTION_ROOT
    dest = root / "data/processed/multi_skill" / name
    selection = root / "data/datasets" / name
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Choose a collection name without path components")
    if dest.exists():
        raise FileExistsError("Choose a fresh collection and selection name")
    dest.parent.mkdir(parents=True, exist_ok=True)
    registry_file = root / "data/skills.json"
    registry = json.loads(registry_file.read_text())
    contract = json.loads(DATASET_CONTRACT_PATH.read_text())
    spec = dict(id=contract["id"], version=contract["version"], sha256=sha256_file(DATASET_CONTRACT_PATH))
    rows, selected, codes, names = [], [], set(), []
    with TemporaryDirectory(dir=dest.parent) as temp:
        collection = Path(temp) / name
        (collection / "episodes").mkdir(parents=True)
        captures = sorted(source.glob("near_*")) + sorted(source.glob("near_*/raised"))
        expected_splits = Counter(train=44, val=8, test=8)
        if gesture_switches:
            supplementary = sorted(source.glob("near_*/gesture_switches"))
            extra_splits = Counter(
                json.loads((src / "source.json").read_text())["split"] for src in supplementary
            )
            if extra_splits != {"train": 8, "val": 2, "test": 2}:
                raise ValueError("Incomplete gesture-switch supplement")
            captures.extend(supplementary)
            expected_splits.update(extra_splits)
        for src in captures:
            names, row, skills, split, group = episode(src, collection, names, contract)
            codes.update(skills)
            rows.append(row)
            item = dict(row, collection_id=name, group_id=group, skill_ids=skills, split=split)
            for key in ("trajectory_path", "metadata_path"):
                item[key] = str(dest.relative_to(root) / row[key])
            selected.append(item)
        groups = {r["group_id"]: r["split"] for r in selected}
        if (
            Counter(groups.values()) != {"train": 36, "val": 6, "test": 6}
            or Counter(r["split"] for r in selected) != expected_splits
        ):
            raise ValueError("Incomplete original near split")
        write_rows(collection / "manifest.jsonl", rows)
        save(collection / "robot.json", dict(robot_model="g1_29dof", joint_names=names))
        save(
            collection / "collection.json",
            dict(
                collection_id=name,
                record_type="paired",
                skill_ids=sorted(codes),
                contract=spec,
                skill_registry=dict(
                    id=registry["registry_id"],
                    version=registry["registry_version"],
                    sha256=sha256_file(registry_file),
                ),
                robot_spec=dict(path="robot.json", sha256=sha256_file(collection / "robot.json")),
                created_at=datetime.now(timezone.utc).isoformat(),
                generation=dict(
                    sources=[dict(uri="manifest.jsonl", sha256=sha256_file(collection / "manifest.jsonl"))],
                    steps=[dict(program="package_standing_hands", version="1")],
                    parameters=dict(near_groups=len(groups), episodes=len(rows)),
                ),
                grouping_policy=dict(
                    id="original_near_episode",
                    description="Keep all derived windows in the original source episode split.",
                ),
            ),
        )
        report = validate(collection, DATASET_CONTRACT_PATH, registry_file, for_training=True)
        if report["status"] != "passed":
            raise ValueError(str(report)[:3000])
        collection.rename(dest)
        try:
            with TemporaryDirectory(dir=selection.parent) as temp:
                stage = Path(temp) / name
                stage.mkdir()
                write_rows(stage / "manifest.jsonl", selected)
                save(
                    stage / "dataset.json",
                    dict(
                        schema_version=1,
                        skill_registry=registry["registry_version"],
                        dataset_id=name,
                        episode_count=len(rows),
                        collection_contracts={str(dest.relative_to(root)): spec},
                    ),
                )
                result = validate_selection(stage, root, training=True)
                if result["status"] != "passed":
                    raise ValueError(result)
                save(stage / "validation.json", result)
                if selection.exists():
                    if any(
                        (stage / f).read_bytes() != (selection / f).read_bytes()
                        for f in ("dataset.json", "manifest.jsonl", "validation.json")
                    ):
                        raise ValueError(
                            "Existing selection differs from the newly captured data; use a fresh name"
                        )
                else:
                    stage.rename(selection)
        except BaseException:
            dest.rename(collection)
            raise
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path)
    parser.add_argument("name")
    parser.add_argument("--gesture-switches", action="store_true")
    args = parser.parse_args()
    package(args.sources, args.name, args.gesture_switches)
