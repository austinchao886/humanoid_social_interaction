#!/usr/bin/env python3
"""Explicit smoke/fast12/fast16 converter. No default source/destination; never modifies source."""
import argparse
import datetime
import json
import math
import os
import pathlib
import re
import tempfile
import zipfile

from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.common.serialization import pack_npy
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts/dataset/1.0.0/contract.json"
PROFILE = CONTRACT.parent / "wave_annotations.json"
VERSION = "1.1.0"
COLLECTIONS = ("wave_smoke_v1", "wave_fast12_v1", "wave_fast16_v1")
FAST_PROFILE = CONTRACT.parent / "wave_fast_annotations.json"
ALIASES = {"attract_attention", "attract_attention_wave_right_hand", "wave_greet"}
MAP = {
    "joint_pos_rad": "measured_joint_pos_rad",
    "joint_vel_rad_s": "measured_joint_vel_rad_s",
}
SPECIAL = {
    "time_s",
    "joint_names",
    "root_pose_wxyz_m",
    "root_velocity",
    "left_wrist_xyz_torso_m",
    "right_wrist_xyz_torso_m",
    "elbows_xyz_torso_m",
    "foot_contact",
    "visitor_xy_world_m",
    "visitor_yaw_world_rad",
    "visitor_velocity_world_m_s",
    "nominal_fps",
    "intent_id",
}


def clean_metadata(x):
    if isinstance(x, list):
        return [clean_metadata(y) for y in x]
    if not isinstance(x, dict):
        return "wave_greet" if isinstance(x, str) and x in ALIASES else x
    out = {}
    for key, val in x.items():
        if key == "legacy_intents":
            continue
        if key in ("intent", "intention", "intent_id"):
            if val not in ALIASES:
                raise ValueError("unrecognized source skill label")
            out["skill_id"] = "wave_greet"
        else:
            out[key] = clean_metadata(val)
    return out


def convert(source, destination, registry, collection_id="wave_smoke_v1"):
    if collection_id not in COLLECTIONS:
        raise ValueError("unsupported collection")
    is_fast = collection_id != "wave_smoke_v1"
    profile_path = FAST_PROFILE if is_fast else PROFILE
    source = source.resolve()
    destination = destination.absolute()
    registry = registry.resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError("destination must not exist")
    if destination.resolve().is_relative_to(source) or source.is_relative_to(
        destination.resolve()
    ):
        raise ValueError("source and destination must not overlap")
    if not destination.parent.is_dir():
        raise ValueError("destination parent must already exist")
    rows = [
        json.loads(line)
        for line in (source / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if is_fast:
        ids = [r.get("episode_id") for r in rows]
        if (
            len(ids) != 30
            or len(set(ids)) != 30
            or any(
                not isinstance(x, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", x)
                for x in ids
            )
        ):
            raise ValueError("fast collection requires 30 unique safe episode IDs")
    else:
        if {r.get("episode_id") for r in rows} != {
            "000-continue",
            "000-reverse",
        } or len(rows) != 2:
            raise ValueError("only the two wave_smoke_v1 pilot episodes are supported")
    registry_definition = validator.read_json(registry)
    skills = [
        x for x in registry_definition["skills"] if x.get("skill_id") == "wave_greet"
    ]
    if (
        len(skills) != 1
        or not skills[0].get("action_name")
        or any("legacy_intents" in x for x in registry_definition["skills"])
    ):
        raise ValueError("invalid canonical registry")
    contract = validator.read_json(CONTRACT)
    profile = validator.read_json(profile_path)
    extras = set(profile["arrays"])
    special = SPECIAL - (
        {"left_wrist_xyz_torso_m", "elbows_xyz_torso_m"} if is_fast else set()
    )
    expected = set(MAP) | special | extras
    optional = {k for k, s in profile["arrays"].items() if s.get("optional")}
    group_splits = {}
    group_seeds = {}
    sources = []
    prepared = []

    def track(file_path):
        h = validator.sha256_file(file_path)
        sources.append((file_path, h))
        return {"uri": file_path.as_uri(), "sha256": h}

    registry_hash = validator.sha256_file(registry)
    generation_sources = [track(source / "manifest.jsonl")]
    for row in rows:
        episode_id = row["episode_id"]
        file_path = validator.resolve_contained_path(source, row["trajectory_path"])
        meta_path = validator.resolve_contained_path(
            source, "episodes/" + episode_id + ".json"
        )
        if file_path != validator.resolve_contained_path(
            source, "episodes/" + episode_id + ".npz"
        ):
            raise ValueError("unexpected episode path")
        input_ref = track(file_path)
        metadata_reference = track(meta_path)
        if input_ref["sha256"] != row.get("trajectory_sha256"):
            raise ValueError("source trajectory hash mismatch")
        metadata = validator.read_json(meta_path)
        for record in [row, metadata]:
            if (
                record.get("episode_id") != episode_id
                or record.get("trajectory_kind") != "executed_mujoco"
                or record.get("capture_profile") != "crossing-reference"
            ):
                raise ValueError("unverified source capture profile/identity")
            for k in ["intent", "intention", "skill_id"]:
                if k in record and record[k] not in ALIASES:
                    raise ValueError("conflicting skill label")
        if metadata.get("group_id") != row.get("group_id"):
            raise ValueError("metadata group mismatch")
        if is_fast:
            group_id = row.get("group_id")
            scene = metadata.get("visitor_scene", {})
            if (
                not isinstance(group_id, str)
                or not re.fullmatch(r"fork-[0-9]+", group_id)
                or scene.get("branch_group") != group_id
                or not isinstance(scene.get("group_seed"), int)
                or scene.get("group_index") != int(group_id.split("-")[1])
            ):
                raise ValueError("unverified shared scene grouping")
            split = row.get("split")
            if (
                not split
                or group_id in group_splits
                and group_splits[group_id] != split
            ):
                raise ValueError("source group spans splits or lacks split")
            group_splits[group_id] = split
            seed = scene["group_seed"]
            if group_id in group_seeds and group_seeds[group_id] != seed:
                raise ValueError("inconsistent seed for source group")
            group_seeds[group_id] = seed
            expected_hz = (12 if collection_id == "wave_fast12_v1" else 16) / 13.8
            if abs(metadata.get("source", {}).get("wave_hz", 0) - expected_hz) > 1e-9:
                raise ValueError("collection wave frequency mismatch")
        elif row.get("group_id") != "visitor-0":
            raise ValueError("unexpected pilot grouping")
        source_arrays = validator.load_npz(file_path)
        if set(source_arrays) - expected or expected - set(source_arrays) - optional:
            raise ValueError(
                "source array coverage mismatch: "
                + str(sorted(set(source_arrays) ^ expected))
            )
        t = source_arrays["time_s"]
        n = t.shape[0] if len(t.shape) == 1 else 0
        shapes = {
            "time_s": (n,),
            "joint_names": (29,),
            "joint_pos_rad": (n, 29),
            "joint_vel_rad_s": (n, 29),
            "root_pose_wxyz_m": (n, 7),
            "root_velocity": (n, 6),
            "left_wrist_xyz_torso_m": (n, 3),
            "right_wrist_xyz_torso_m": (n, 3),
            "elbows_xyz_torso_m": (n, 2, 3),
            "foot_contact": (n, 2),
            "visitor_xy_world_m": (n, 2),
            "visitor_yaw_world_rad": (n,),
            "visitor_velocity_world_m_s": (n, 2),
            "nominal_fps": (),
            "intent_id": (),
        }
        if is_fast:
            shapes.pop("left_wrist_xyz_torso_m")
            shapes.pop("elbows_xyz_torso_m")
        shapes.update(
            {
                k: tuple(n if d == "T" else d for d in spec["shape"])
                for k, spec in profile["arrays"].items()
            }
        )
        for k, arr in source_arrays.items():
            dtype = (
                "unicode"
                if k in ("joint_names", "intent_id")
                else (
                    "bool"
                    if k == "foot_contact"
                    else profile["arrays"][k]["dtype"] if k in extras else "float64"
                )
            )
            if (
                arr.shape != shapes[k]
                or arr.dtype != dtype
                or arr.values is None
                or arr.numeric_errors()
            ):
                raise ValueError("invalid source array: " + k)
        if n < 2 or list(source_arrays["joint_names"].values) != G1_JOINT_NAMES:
            raise ValueError("invalid sample count or robot joint order")
        if source_arrays["intent_id"].values[0] not in ALIASES:
            raise ValueError("unsupported intent_id")
        hz = source_arrays["nominal_fps"].values[0]
        if abs(hz - 50) > 1e-9:
            raise ValueError("expected 50Hz capture")
        if any(y <= x for x, y in zip(t.values, t.values[1:])):
            raise ValueError("invalid source time grid")
        # Validate duplicate visitor representations before deciding they describe one actor.
        if (
            max(
                abs(x - y)
                for x, y in zip(
                    source_arrays["visitor_xy_world_m"].values,
                    source_arrays["target_xy_world_trajectory_m"].values,
                )
            )
            > 1e-6
        ):
            raise ValueError("visitor target mismatch")
        extra_refs = []
        for suffix in [".model.json"]:
            q = validator.resolve_contained_path(
                source, "episodes/" + episode_id + suffix
            )
            if q.exists():
                extra_refs.append(track(q))
                metadata["capture_model"] = validator.read_json(q)
        prepared.append(
            (
                episode_id,
                source_arrays,
                clean_metadata(metadata),
                input_ref,
                metadata_reference,
                extra_refs,
            )
        )
    script_ref = {
        "uri": pathlib.Path(__file__).resolve().as_uri(),
        "sha256": validator.sha256_file(pathlib.Path(__file__).resolve()),
    }
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {
        "converter_version": VERSION,
        "collection_id": collection_id,
        "source": str(source),
        "record_type": "measured",
        "reference_available": False,
        "episodes": [],
    }
    # All output is built in a sibling temporary directory, validated, then renamed.
    with tempfile.TemporaryDirectory(
        prefix=".wave-convert-", dir=destination.parent
    ) as tmp:
        stage = pathlib.Path(tmp) / "collection"
        stage.mkdir()
        (stage / "episodes").mkdir()
        write_json(
            stage / "robot.json",
            {"robot_model": "g1_29dof", "joint_names": G1_JOINT_NAMES},
        )
        (stage / profile_path.name).write_bytes(profile_path.read_bytes())
        manifest = []
        for (
            episode_id,
            source_arrays,
            metadata,
            source_reference,
            metadata_reference,
            extra_refs,
        ) in prepared:
            n = source_arrays["time_s"].shape[0]
            core = {}
            coverage = {}
            rounding = {}

            def put(name, shape, values, dtype="float32"):
                vals = list(values)
                blob = pack_npy(dtype, shape, vals)
                decoded = validator.NpyArray(blob)
                if dtype == "float32":
                    err = max(
                        (abs(x - y) for x, y in zip(vals, decoded.values)), default=0
                    )
                    if any(
                        not math.isfinite(y) or abs(x - y) > 1e-6 + 1e-6 * abs(x)
                        for x, y in zip(vals, decoded.values)
                    ):
                        raise ValueError(
                            "float32 precision tolerance exceeded: " + name
                        )
                    rounding[name] = err
                core[name] = blob

            def mapped(old, new, shape=None):
                arr = source_arrays[old]
                put(new, shape or arr.shape, arr.values)
                coverage[old] = "core:" + new

            offset = source_arrays["time_s"].values[0]
            put(
                "time_s",
                (n,),
                [x - offset for x in source_arrays["time_s"].values],
                "float64",
            )
            coverage["time_s"] = "core:time_s + provenance original_time_offset_s"
            put("joint_names", (29,), G1_JOINT_NAMES, "unicode")
            coverage["joint_names"] = "core:joint_names"
            for old, new in MAP.items():
                mapped(old, new)
            for old, pieces in [
                (
                    "root_pose_wxyz_m",
                    [
                        ("measured_root_position_m", 0, 3),
                        ("measured_root_quat_wxyz", 3, 7),
                    ],
                ),
                (
                    "root_velocity",
                    [
                        ("measured_root_lin_vel_m_s", 0, 3),
                        ("measured_root_ang_vel_rad_s", 3, 6),
                    ],
                ),
            ]:
                width = source_arrays[old].shape[1]
                for new, lo, hi in pieces:
                    put(
                        new,
                        (n, hi - lo),
                        [
                            source_arrays[old].values[i * width + j]
                            for i in range(n)
                            for j in range(lo, hi)
                        ],
                    )
                coverage[old] = "core:" + ",".join(x[0] for x in pieces)
            if not is_fast:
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
                for side in ["left", "right"]:
                    coverage[side + "_wrist_xyz_torso_m"] = "core:wrist_position_m"
                mapped("elbows_xyz_torso_m", "elbow_position_m")
            put("foot_names", (2,), ["left", "right"], "unicode")
            put("foot_contact", (n, 2), source_arrays["foot_contact"].values, "bool")
            coverage["foot_contact"] = "core:foot_contact"
            put("visitor_ids", (1,), ["episode_local_visitor_0"], "unicode")
            for old, new, shape in [
                ("visitor_xy_world_m", "visitor_position_xy_m", (n, 1, 2)),
                ("visitor_velocity_world_m_s", "visitor_velocity_xy_m_s", (n, 1, 2)),
                ("visitor_yaw_world_rad", "visitor_yaw_rad", (n, 1)),
            ]:
                mapped(old, new, shape)
            coverage["nominal_fps"] = "metadata:timing.nominal_hz"
            coverage["intent_id"] = "metadata:skill_schedule"
            trajectory_path = stage / "episodes" / (episode_id + ".npz")
            annotations_path = stage / "episodes" / (episode_id + ".annotations.npz")
            metadata_path = stage / "episodes" / (episode_id + ".json")
            with zipfile.ZipFile(
                trajectory_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as z:
                for key, blob in core.items():
                    z.writestr(key + ".npy", blob)
            # Exact original NPY member bytes preserve annotation precision and meaning.
            with (
                zipfile.ZipFile(
                    validator.resolve_contained_path(
                        source, "episodes/" + episode_id + ".npz"
                    )
                ) as original,
                zipfile.ZipFile(
                    annotations_path, "w", compression=zipfile.ZIP_DEFLATED
                ) as z,
            ):
                for key in sorted(extras & set(source_arrays)):
                    z.writestr(key + ".npy", original.read(key + ".npy"))
                    coverage[key] = "annotations:" + key
            frames = {}
            for key in core:
                if key in contract["arrays"] and contract["arrays"][key].get(
                    "requires_frame"
                ):
                    frame = (
                        "pelvis"
                        if key == "measured_root_ang_vel_rad_s"
                        else (
                            "torso"
                            if key in ["wrist_position_m", "elbow_position_m"]
                            else "world"
                        )
                    )
                    frames[key] = {
                        "frame_id": frame,
                        "axes": (
                            "right-handed; +X forward at neutral robot heading, +Y left, +Z up; world XY for visitor"
                            if frame == "world"
                            else "right-handed local robot body axes, from G1 model"
                        ),
                    }
            prov = {
                "sources": [source_reference, metadata_reference] + extra_refs,
                "steps": [{"program": "convert_wave_smoke", "version": VERSION}],
                "parameters": {
                    "original_time_offset_s": offset,
                    "source_metadata": metadata,
                    "source_collection_id": collection_id,
                    "sampling_note": "Preserve actual physical sample timestamps; nominal 50Hz is not a uniform-grid guarantee. No resampling.",
                    "array_disposition": coverage,
                    "float32_max_abs_error": rounding,
                    "visitor_id_scope": "episode-local actor index; no cross-episode identity asserted",
                },
            }
            episode_metadata = {
                "episode_id": episode_id,
                "collection_id": collection_id,
                "skill_schedule": [
                    {
                        "start_s": 0,
                        "end_s": source_arrays["time_s"].values[-1] - offset + 1 / 50,
                        "skill_id": "wave_greet",
                    }
                ],
                "provenance": prov,
                "group_id": metadata["group_id"],
                "timing": {
                    "time_basis": "episode_relative_seconds",
                    "nominal_hz": 50,
                    "alignment": "single_stream",
                    "sampling_mode": "measured_timestamps",
                },
                "validation": {
                    "status": "pending",
                    "validator_version": validator.VERSION,
                    "validated_at": None,
                },
                "frames": frames,
                "quality": metadata.get("quality", {}),
                "annotations": {
                    "path": str(annotations_path.relative_to(stage)),
                    "sha256": validator.sha256_file(annotations_path),
                    "schema_path": profile_path.name,
                    "schema_sha256": validator.sha256_file(stage / profile_path.name),
                },
            }
            if set(coverage) != set(source_arrays):
                raise ValueError("unaccounted source arrays")
            write_json(metadata_path, episode_metadata)
            manifest.append(
                {
                    "episode_id": episode_id,
                    "trajectory_path": str(trajectory_path.relative_to(stage)),
                    "trajectory_sha256": validator.sha256_file(trajectory_path),
                    "metadata_path": str(metadata_path.relative_to(stage)),
                    "metadata_sha256": validator.sha256_file(metadata_path),
                }
            )
            report["episodes"].append(
                {
                    "episode_id": episode_id,
                    "array_disposition": coverage,
                    "float32_max_abs_error": rounding,
                }
            )
        collection_metadata = {
            "collection_id": collection_id,
            "contract": {
                "id": contract["id"],
                "version": contract["version"],
                "sha256": validator.sha256_file(CONTRACT),
            },
            "skill_registry": {
                "id": registry_definition["registry_id"],
                "version": registry_definition["registry_version"],
                "sha256": registry_hash,
            },
            "skill_ids": ["wave_greet"],
            "record_type": "measured",
            "robot_spec": {
                "path": "robot.json",
                "sha256": validator.sha256_file(stage / "robot.json"),
            },
            "created_at": timestamp,
            "generation": {
                "sources": generation_sources + [script_ref],
                "steps": [{"program": "convert_wave_smoke", "version": VERSION}],
                "parameters": {
                    "source_collection": str(source),
                    "core_float32_atol": 1e-6,
                    "core_float32_rtol": 1e-6,
                },
            },
            "grouping_policy": (
                {
                    "id": "wave_fast_shared_visitors",
                    "description": "Preserve fork groups; matching scene group_seed/group_index across fast12 and fast16 must stay in the same Dataset split.",
                }
                if is_fast
                else {
                    "id": "source_wave_smoke_fork",
                    "description": "Both continue/reverse share visitor-0 from one source visitor scene; keep together. No cross-collection grouping claim.",
                }
            ),
        }
        write_json(stage / "collection.json", collection_metadata)

        def save_manifest():
            (stage / "manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in manifest)
            )

        save_manifest()
        result = validator.validate(stage, CONTRACT, registry)
        if result["status"] != "passed":
            raise ValueError("output validation failed: " + json.dumps(result))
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
        save_manifest()
        result = validator.validate(stage, CONTRACT, registry)
        if result["status"] != "passed":
            raise ValueError("final validation failed")
        for file_path, h in sources:
            if validator.sha256_file(file_path) != h:
                raise ValueError("source changed during conversion: " + str(file_path))
        if validator.sha256_file(registry) != registry_hash:
            raise ValueError("registry changed during conversion")
        report["validation"] = result
        write_json(stage / "conversion_report.json", report)
        if destination.exists() or destination.is_symlink():
            raise ValueError("destination appeared during conversion")
        os.rename(stage, destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--destination", required=True, type=pathlib.Path)
    parser.add_argument("--registry", required=True, type=pathlib.Path)
    parser.add_argument("--collection", choices=COLLECTIONS, default="wave_smoke_v1")
    arguments = parser.parse_args()
    try:
        report = convert(
            arguments.source,
            arguments.destination,
            arguments.registry,
            arguments.collection,
        )
    except Exception as ex:
        parser.exit(1, str(ex) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
