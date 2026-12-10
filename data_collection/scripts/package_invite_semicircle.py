"""Package the first passing synchronized capture of each invitation case."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT
from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT, DATASET_CONTRACT_PATH
from data_collection.scripts.synchronized_fields import paired_fields
from data_collection.scripts.validation.validate_dataset import sha256_file, validate


def source_record(path):
    resolved = path.resolve()
    uri = str(resolved.relative_to(WORKSPACE_ROOT)) if resolved.is_relative_to(WORKSPACE_ROOT) else resolved.as_uri()
    return dict(uri=uri, sha256=sha256_file(path))


def package(report, outputs, dest):
    review = json.loads(report.read_text())
    chosen = {}
    for row in review["trials"]:
        if not row["failures"]:
            chosen.setdefault(row["case"]["id"], row)
    attempted = {row["case"]["id"] for row in review["trials"]}
    if set(review["expected_ids"]) != attempted:
        raise ValueError("Complete the scheduled cases before publishing the collection")
    if not chosen:
        raise ValueError("No passing captures")
    if dest.exists():
        raise FileExistsError(dest)
    contract = json.loads(DATASET_CONTRACT_PATH.read_text())
    registry_path = DATA_COLLECTION_ROOT / "data/skills.json"
    registry = json.loads(registry_path.read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        episodes = stage / "episodes"
        episodes.mkdir(parents=True)
        manifest = []
        names = None
        for case_id, row in sorted(chosen.items()):
            case = row["case"]
            trial = outputs / row["trial"]
            capture = trial / "synchronized.npz"
            info = json.loads((trial / "trial.json").read_text())
            if info["settings"]["invite_case"] != case or info["demonstration_sha256"] != row["reference_sha256"]:
                raise ValueError(f"Review and trial disagree for {case_id}")
            if json.loads((trial / "invite_metrics.json").read_text()) != row["metrics"]:
                raise ValueError(f"Measurements differ from the reviewed trial for {case_id}")
            with np.load(capture, allow_pickle=False) as data:
                times = data["physics_time_s"] - data["physics_time_s"][0]
                robot = data["joint_names"].tolist()
                if (names is not None and robot != names) or len(times) != 350 or not np.allclose(np.diff(times), .02):
                    raise ValueError("Incomplete capture or inconsistent joint layout")
                if np.any(data["visitor_contact"]) or not np.all(data["skill"] == "invite_to_exhibit"):
                    raise ValueError("Unexpected skill or visitor contact")
                names = robot
                fields = paired_fields(data)
                offset = np.asarray(case["nominal_g1_xy_m"])
                fields["measured_root_position_m"][:, :2] += offset
                fields["visitor_position_xy_m"] += offset
                file = episodes / (case_id + ".npz")
                np.savez_compressed(file, time_s=times, joint_names=robot, visitor_ids=["visitor_1"],
                                    **{k: np.ascontiguousarray(v, dtype=np.float32) for k, v in fields.items()})
            frames = {k: dict(frame_id="pelvis" if k == "measured_root_ang_vel_rad_s" else "world",
                              axes="Right-handed +X forward, +Y left, +Z up; world XY origin at exhibit")
                      for k in fields if contract["arrays"][k].get("requires_frame")}
            source = dict(uri="turn_steps_teacher_v1/episodes/" + case["source"] + ".npz",
                          sha256=case["source_sha256"])
            meta = file.with_suffix(".json")
            write_json(meta, dict(
                collection_id=dest.name, episode_id=case_id, group_id=case["source_group"],
                skill_schedule=[dict(start_s=0., end_s=7., skill_id="invite_to_exhibit")],
                timing=dict(time_basis="episode_relative_seconds", sampling_mode="measured_timestamps", nominal_hz=50,
                            alignment="reference_at_t_measured_at_t",
                            alignment_evidence="Pre-step state and matching indexed SONIC window frame at 50 Hz."),
                frames=frames, validation=dict(status="pending", validator_version="1.0.0", validated_at=None),
                quality=row["metrics"],
                provenance=dict(sources=[source, source_record(capture), source_record(trial / "trial.json")],
                                steps=[dict(program="package_invite_semicircle", version="1")],
                                parameters=dict(**case, exhibit_center_xyz_m=[0, 0, .89], trial=row["trial"],
                                                reference_sha256=row["reference_sha256"]))), indent=2)
            manifest.append(dict(episode_id=case_id, trajectory_path="episodes/" + file.name,
                                 trajectory_sha256=sha256_file(file), metadata_path="episodes/" + meta.name,
                                 metadata_sha256=sha256_file(meta)))
        (stage / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
        write_json(stage / "robot.json", dict(robot_model="g1_29dof", joint_names=names), indent=2)
        write_json(stage / "collection.json", dict(
            collection_id=dest.name, record_type="paired", skill_ids=["invite_to_exhibit"],
            contract=dict(id=contract["id"], version=contract["version"], sha256=sha256_file(DATASET_CONTRACT_PATH)),
            skill_registry=dict(id=registry["registry_id"], version=registry["registry_version"], sha256=sha256_file(registry_path)),
            robot_spec=dict(path="robot.json", sha256=sha256_file(stage / "robot.json")),
            created_at=datetime.now(timezone.utc).isoformat(),
            generation=dict(sources=[source_record(report)], steps=[dict(program="package_invite_semicircle", version="1")],
                            parameters=dict(planned=len(review["expected_ids"]), admitted=len(chosen))),
            grouping_policy=dict(id="original_turn_source_group", description="Keep all mirrored and retargeted clips from the same original turn group together.")), indent=2)
        result = validate(stage, DATASET_CONTRACT_PATH, registry_path)
        if result["status"] != "passed":
            raise ValueError(str(result)[:5000])
        stage.rename(dest)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(package(args.report, args.outputs, args.destination))
