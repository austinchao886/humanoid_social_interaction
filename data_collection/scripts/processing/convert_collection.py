#!/usr/bin/env python3
"""Convert audited historical collections to v1 without changing source files."""
import argparse
import datetime
import json
import math
import os
import pathlib
import re
import tempfile
import zipfile

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH
from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.common.serialization import pack_npy
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACT = DATASET_CONTRACT_PATH
SKILLS = {
    "attract_attention": "wave_greet",
    "attract_attention_wave_right_hand": "wave_greet",
    "wave_greet": "wave_greet",
    "beckon_closer": "beckon",
    "beckon_come_closer_both_hands": "beckon",
    "beckon": "beckon",
}
MIXED = {"mixed", "multi_intent"}
VERSION = "1.0.0"


def clean(x):
    if isinstance(x, list):
        return [clean(y) for y in x]
    if not isinstance(x, dict):
        return SKILLS.get(x, x) if isinstance(x, str) else x
    out = {}
    for key, val in x.items():
        if key == "legacy_intents":
            continue
        if key in ["intent", "intention", "intent_id"]:
            if val in SKILLS:
                out["skill_id"] = SKILLS[val]
            elif val in MIXED:
                out["collection_type"] = "multi_skill"
            else:
                raise ValueError("Unrecognized skill label " + str(val))
        elif key in [
            "intent_schedule",
            "schedule",
            "requested_schedule",
        ] and isinstance(val, list):
            out[
                {
                    "intent_schedule": "skill_schedule",
                    "schedule": "skill_schedule",
                    "requested_schedule": "requested_skill_schedule",
                }[key]
            ] = clean(val)
        elif key == "intent_text":
            out["skill_description"] = val
        elif key == "intent_switches":
            out["skill_switches"] = val
        else:
            out[key] = clean(val)
    return out


def convert(source, destination, registry):
    source = source.resolve()
    destination = destination.absolute()
    registry = registry.resolve()
    name = source.name
    profile_path = CONTRACT.parent / f"source_{name}_annotations.json"
    if not profile_path.is_file():
        raise ValueError("No audited profile for " + name)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination must not exist")
    if destination.resolve().is_relative_to(source) or source.is_relative_to(
        destination.resolve()
    ):
        raise ValueError("Overlapping source/destination")
    if not destination.parent.is_dir():
        raise ValueError("Destination parent missing")
    c = validator.read_json(CONTRACT)
    profile = validator.read_json(profile_path)
    registry_definition = validator.read_json(registry)
    registered = {s["skill_id"] for s in registry_definition["skills"]}
    registered_hash = validator.sha256_file(registry)
    paired = name == "wave_greet_beckon_recovery_v2"
    sources = []
    rows = [
        json.loads(x)
        for x in (source / "manifest.jsonl").read_text().splitlines()
        if x.strip()
    ]
    ids = set()
    allskills = set()
    manifest = []
    eps = []
    report = {"collection_id": name, "converter_version": VERSION, "episodes": []}

    def track(file_path):
        h = validator.sha256_file(file_path)
        sources.append((file_path, h))
        return {"uri": file_path.as_uri(), "sha256": h}

    manifest_ref = track(source / "manifest.jsonl")
    script = pathlib.Path(__file__).resolve()
    with tempfile.TemporaryDirectory(
        prefix=".collection-convert-", dir=destination.parent
    ) as tmp:
        stage = pathlib.Path(tmp) / name
        stage.mkdir()
        (stage / "episodes").mkdir()
        (stage / profile_path.name).write_bytes(profile_path.read_bytes())
        for row in rows:
            episode_id = row["episode_id"]
            if episode_id in ids or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_-]*", episode_id
            ):
                raise ValueError("Duplicate/unsafe ID")
            ids.add(episode_id)
            file_path = validator.resolve_contained_path(source, row["trajectory_path"])
            metadata_path = file_path.with_suffix(".json")
            input_ref = track(file_path)
            metadata_reference = track(metadata_path)
            meta = validator.read_json(metadata_path)
            if input_ref["sha256"] != row.get("trajectory_sha256"):
                raise ValueError("Source hash mismatch " + episode_id)
            if meta.get("episode_id") != episode_id:
                raise ValueError("Metadata ID mismatch")
            source_arrays = validator.load_npz(file_path)
            n = source_arrays["time_s"].shape[0]
            if (
                n < 2
                or source_arrays["time_s"].dtype != "float64"
                or list(source_arrays["joint_names"].values) != G1_JOINT_NAMES
            ):
                raise ValueError("Invalid time/joints " + episode_id)
            if any(
                y <= x
                for x, y in zip(
                    source_arrays["time_s"].values, source_arrays["time_s"].values[1:]
                )
            ):
                raise ValueError("Invalid clock " + episode_id)
            for key, arr in source_arrays.items():
                if arr.values is None or arr.numeric_errors():
                    raise ValueError("Unsupported/nonfinite " + key)
            offset = source_arrays["time_s"].values[0]
            hz = 50.0
            if (
                "nominal_fps" in source_arrays
                and abs(source_arrays["nominal_fps"].values[0] - hz) > 1e-9
            ):
                raise ValueError("Unexpected Hz")
            end = source_arrays["time_s"].values[-1] - offset + 1 / hz
            schedule = meta.get("schedule") if paired else meta.get("intent_schedule")
            if schedule is None:
                label = meta.get("intent", row.get("skill_id"))
                if label not in SKILLS:
                    raise ValueError("Missing skill schedule " + episode_id)
                schedule = [{"time_s": 0, "intent": label}]
            applied = []
            for s in schedule:
                label = s.get("skill_id", s.get("intent"))
                skill = SKILLS.get(label)
                if skill not in registered:
                    raise ValueError("Unknown schedule skill " + str(label))
                when = float(s["time_s"])
                # source command clock starts at recording origin; shift nonzero switches with sample offset
                when = 0.0 if when == 0 else max(0.0, when - offset)
                if applied and when <= applied[-1]["start_s"]:
                    raise ValueError("Non-increasing schedule")
                if when < end:
                    applied.append({"start_s": when, "end_s": end, "skill_id": skill})
            if not applied or applied[0]["start_s"] != 0:
                raise ValueError("Schedule must start at zero")
            for i in range(len(applied) - 1):
                applied[i]["end_s"] = applied[i + 1]["start_s"]
            allskills.update(x["skill_id"] for x in applied)
            core = {}
            coverage = {}
            rounding = {}
            extras = {}

            def put(key, shape, values, dtype="float32"):
                vals = list(values)
                blob = pack_npy(dtype, shape, vals)
                decoded = validator.NpyArray(blob)
                if dtype == "float32":
                    if any(
                        not math.isfinite(y) or abs(x - y) > 1e-6 + 1e-6 * abs(x)
                        for x, y in zip(vals, decoded.values)
                    ):
                        raise ValueError("Precision tolerance " + key)
                    rounding[key] = max(
                        (abs(x - y) for x, y in zip(vals, decoded.values)), default=0
                    )
                core[key] = blob

            put(
                "time_s",
                (n,),
                [t - offset for t in source_arrays["time_s"].values],
                "float64",
            )
            put("joint_names", (29,), G1_JOINT_NAMES, "unicode")
            coverage.update(
                time_s="core normalized time and recorded offset", joint_names="core"
            )
            prefix = "observed_" if paired else ""
            for old, new in [
                (prefix + "joint_pos_rad", "measured_joint_pos_rad"),
                (prefix + "joint_vel_rad_s", "measured_joint_vel_rad_s"),
            ]:
                if source_arrays[old].shape != (n, 29):
                    raise ValueError("Joint shape mismatch")
                put(new, (n, 29), source_arrays[old].values)
                coverage[old] = "core:" + new
            pose = prefix + "root_pose_wxyz_m"
            vel = prefix + "root_velocity"
            for key, width, parts in [
                (
                    pose,
                    7,
                    [
                        ("measured_root_position_m", 0, 3),
                        ("measured_root_quat_wxyz", 3, 7),
                    ],
                ),
                (
                    vel,
                    6,
                    [
                        ("measured_root_lin_vel_m_s", 0, 3),
                        ("measured_root_ang_vel_rad_s", 3, 6),
                    ],
                ),
            ]:
                if source_arrays[key].shape != (n, width):
                    raise ValueError("Root shape mismatch")
                for new, lo, hi in parts:
                    put(
                        new,
                        (n, hi - lo),
                        [
                            source_arrays[key].values[i * width + j]
                            for i in range(n)
                            for j in range(lo, hi)
                        ],
                    )
                coverage[key] = "core root components"
            if paired:
                if source_arrays["sonic_reference"].shape != (n, 32):
                    raise ValueError("Reference layout mismatch")
                put(
                    "reference_joint_pos_rad",
                    (n, 29),
                    [
                        source_arrays["sonic_reference"].values[i * 32 + j]
                        for i in range(n)
                        for j in range(29)
                    ],
                )
                coverage["sonic_reference"] = (
                    "core reference joints plus exact annotations"
                )
            else:
                put(
                    "foot_contact",
                    source_arrays["foot_contact"].shape,
                    source_arrays["foot_contact"].values,
                    "bool",
                )
                put("foot_names", (2,), ["left", "right"], "unicode")
                coverage["foot_contact"] = "core"
                if all(
                    k in source_arrays
                    for k in ["left_wrist_xyz_torso_m", "right_wrist_xyz_torso_m"]
                ):
                    put(
                        "wrist_position_m",
                        (n, 2, 3),
                        [
                            source_arrays[side + "_wrist_xyz_torso_m"].values[i * 3 + j]
                            for i in range(n)
                            for side in ["left", "right"]
                            for j in range(3)
                        ],
                    )
                    coverage.update(
                        {
                            side + "_wrist_xyz_torso_m": "core wrists"
                            for side in ["left", "right"]
                        }
                    )
                if "elbows_xyz_torso_m" in source_arrays:
                    put(
                        "elbow_position_m",
                        (n, 2, 3),
                        source_arrays["elbows_xyz_torso_m"].values,
                    )
                    coverage["elbows_xyz_torso_m"] = "core elbows"
            pos = "visitor_position_m" if paired else "visitor_xy_world_m"
            speed = (
                "observed_visitor_velocity_m_s"
                if paired
                else "visitor_velocity_world_m_s"
            )
            yaw = "visitor_yaw_rad" if paired else "visitor_yaw_world_rad"
            for key, new, shape in [
                (pos, "visitor_position_xy_m", (n, 1, 2)),
                (speed, "visitor_velocity_xy_m_s", (n, 1, 2)),
                (yaw, "visitor_yaw_rad", (n, 1)),
            ]:
                expected = (n,) if key == yaw else (n, 2)
                if source_arrays[key].shape != expected:
                    raise ValueError("Visitor shape mismatch")
                put(new, shape, source_arrays[key].values)
                coverage[key] = "core:" + new
            actor = "episode_local_visitor_0"
            if paired:
                values = set(source_arrays["visitor_id"].values)
                if len(values) != 1:
                    raise ValueError(
                        "Multiple visitor identities in single-actor source"
                    )
                actor = next(iter(values))
            put("visitor_ids", (1,), [actor], "unicode")
            if "nominal_fps" in source_arrays:
                coverage["nominal_fps"] = "metadata timing"
            if "intent_id" in source_arrays:
                label = source_arrays["intent_id"].values[0]
                if label not in SKILLS and label not in MIXED:
                    raise ValueError("Unknown scalar intent")
                coverage["intent_id"] = "canonical skill schedule"
            with zipfile.ZipFile(file_path) as original:
                for old in source_arrays:
                    if not paired and old in coverage:
                        continue
                    key = "skill_command_id" if old == "intent_command_id" else old
                    if key not in profile["arrays"]:
                        raise ValueError("Unmapped source array " + old)
                    spec = profile["arrays"][key]
                    shape = tuple(n if x == "T" else x for x in spec["shape"])
                    if (
                        source_arrays[old].shape != shape
                        or source_arrays[old].dtype != spec["dtype"]
                    ):
                        raise ValueError("Annotation schema mismatch " + old)
                    if old == "intent_command_id":
                        if any(x not in SKILLS for x in source_arrays[old].values):
                            raise ValueError("Unknown per-frame skill label")
                        blob = pack_npy(
                            "unicode",
                            source_arrays[old].shape,
                            [SKILLS[x] for x in source_arrays[old].values],
                        )
                    else:
                        blob = original.read(old + ".npy")
                    extras[key] = blob
                    coverage[old] = coverage.get(old, "") + ";annotations:" + key
            if set(extras) != set(profile["arrays"]) or set(coverage) != set(
                source_arrays
            ):
                raise ValueError(
                    "Incomplete field coverage "
                    + episode_id
                    + " extras="
                    + str(set(extras) ^ set(profile["arrays"]))
                    + " coverage="
                    + str(set(coverage) ^ set(source_arrays))
                )
            trajectory_path = stage / "episodes" / (episode_id + ".npz")
            annotations_path = stage / "episodes" / (episode_id + ".annotations.npz")
            outmeta = stage / "episodes" / (episode_id + ".json")
            for path, blobs in [(trajectory_path, core), (annotations_path, extras)]:
                with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                    for key, blob in blobs.items():
                        z.writestr(key + ".npy", blob)
            frames = {
                key: {
                    "frame_id": (
                        "pelvis"
                        if key == "measured_root_ang_vel_rad_s"
                        else (
                            "torso"
                            if key in ["wrist_position_m", "elbow_position_m"]
                            else "world"
                        )
                    ),
                    "axes": "Right-handed G1/world axes; X forward at neutral heading, Y left, Z up; visitor XY planar",
                }
                for key in core
                if c["arrays"].get(key, {}).get("requires_frame")
            }
            refs = [input_ref, metadata_reference]
            for more in [file_path.with_suffix(".model.json")]:
                if more.exists():
                    refs.append(track(more))
            group_id = row.get("group_id")
            if meta.get("group_id") != group_id:
                raise ValueError("Group disagreement")
            episode_metadata = {
                "episode_id": episode_id,
                "collection_id": name,
                "skill_schedule": applied,
                "provenance": {
                    "sources": refs,
                    "steps": [{"program": "convert_collection", "version": VERSION}],
                    "parameters": {
                        "original_time_offset_s": offset,
                        "source_metadata": clean(meta),
                        "source_manifest_record": clean(row),
                        "source_collection_id": name,
                        "array_disposition": coverage,
                        "float32_max_abs_error": rounding,
                        "sample_semantics": profile["semantic_notes"],
                        "grouping_resolution": (
                            "unresolved"
                            if group_id is None
                            else "inherited; dataset must enforce shared scene groups"
                        ),
                    },
                },
                "group_id": group_id,
                "timing": {
                    "time_basis": "episode_relative_seconds",
                    "nominal_hz": 50,
                    "sampling_mode": "measured_timestamps",
                    "alignment": (
                        "reference_at_t_measured_at_t" if paired else "single_stream"
                    ),
                },
                "validation": {
                    "status": "pending",
                    "validator_version": validator.VERSION,
                    "validated_at": None,
                },
                "frames": frames,
                "quality": meta.get("quality", {}),
                "annotations": {
                    "path": str(annotations_path.relative_to(stage)),
                    "sha256": validator.sha256_file(annotations_path),
                    "schema_path": profile_path.name,
                    "schema_sha256": validator.sha256_file(stage / profile_path.name),
                },
            }
            if paired:
                episode_metadata["timing"][
                    "alignment_evidence"
                ] = "recovery_numeric.convert exports observed_* from pre-step observations.jsonl and reference row for same decision index; runner.before_step records observation before policy; executed_* remains post-step annotations, not core measured state."
            write_json(outmeta, episode_metadata)
            eps.append(outmeta)
            manifest.append(
                {
                    "episode_id": episode_id,
                    "trajectory_path": str(trajectory_path.relative_to(stage)),
                    "trajectory_sha256": validator.sha256_file(trajectory_path),
                    "metadata_path": str(outmeta.relative_to(stage)),
                    "metadata_sha256": validator.sha256_file(outmeta),
                }
            )
            report["episodes"].append(
                {
                    "episode_id": episode_id,
                    "group_id": group_id,
                    "field_count": len(coverage),
                    "max_rounding_error": max(rounding.values(), default=0),
                }
            )
        if not rows:
            raise ValueError("Empty collection")
        write_json(
            stage / "robot.json",
            {"robot_model": "g1_29dof", "joint_names": G1_JOINT_NAMES},
        )
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        collection_metadata = {
            "collection_id": name,
            "contract": {
                "id": c["id"],
                "version": c["version"],
                "sha256": validator.sha256_file(CONTRACT),
            },
            "skill_registry": {
                "id": registry_definition["registry_id"],
                "version": registry_definition["registry_version"],
                "sha256": registered_hash,
            },
            "skill_ids": sorted(allskills),
            "record_type": "paired" if paired else "measured",
            "robot_spec": {
                "path": "robot.json",
                "sha256": validator.sha256_file(stage / "robot.json"),
            },
            "created_at": timestamp,
            "generation": {
                "sources": [
                    manifest_ref,
                    {"uri": script.as_uri(), "sha256": validator.sha256_file(script)},
                ],
                "steps": [{"program": "convert_collection", "version": VERSION}],
                "parameters": {"source_collection": str(source)},
            },
            "grouping_policy": {
                "id": "preserved_source_scene_groups",
                "description": "Keep matching source scene group IDs/seeds together across collections; null is explicitly unresolved and disallowed for training. Reference paths are provenance, not model inputs.",
            },
        }
        write_json(stage / "collection.json", collection_metadata)

        def save():
            (stage / "manifest.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in manifest)
            )

        save()
        result = validator.validate(stage, CONTRACT, registry)
        if result["status"] != "passed":
            raise ValueError("Validation failed: " + json.dumps(result))
        for row in manifest:
            metadata_path = stage / row["metadata_path"]
            episode_metadata = validator.read_json(metadata_path)
            episode_metadata["validation"] = {
                "status": "passed",
                "validator_version": validator.VERSION,
                "validated_at": timestamp,
            }
            write_json(metadata_path, episode_metadata)
            row["metadata_sha256"] = validator.sha256_file(metadata_path)
        save()
        result = validator.validate(stage, CONTRACT, registry)
        if result["status"] != "passed":
            raise ValueError("Final validation failed")
        for path, h in sources:
            if validator.sha256_file(path) != h:
                raise ValueError("Source changed during conversion")
        if validator.sha256_file(registry) != registered_hash:
            raise ValueError("Registry changed")
        report["validation"] = result
        write_json(stage / "conversion_report.json", report)
        if destination.exists():
            raise ValueError("Destination appeared")
        os.rename(stage, destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    parser.add_argument("--registry", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            convert(arguments.source, arguments.destination, arguments.registry),
            indent=2,
        )
    )
