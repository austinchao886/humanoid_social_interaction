#!/usr/bin/env python3
"""Convert the two named edited-motion folders into v1 reference Collections."""
import argparse
import csv
import datetime
import json
import math
import pathlib
import shutil
import tempfile
import zipfile

from data_collection.scripts.common.paths import DATASET_CONTRACT_PATH
from data_collection.scripts.common.robot import G1_JOINT_NAMES
from data_collection.scripts.common.serialization import pack_npy
from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[2]
VERSION = "1.0.0"


def build(source, destination, registry, kind, definition_source=None):
    source = source.resolve()
    destination = destination.absolute()
    registry = registry.resolve()
    if kind not in ["beckon", "arms"]:
        raise ValueError("Unsupported source type")
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination exists")
    if source == destination.resolve() or destination.resolve().is_relative_to(source):
        raise ValueError("Overlapping output")
    descriptor = validator.read_json(source / "asset.json")
    originals = {
        file_path.name: validator.sha256_file(file_path)
        for file_path in source.iterdir()
        if file_path.is_file()
    }
    for n, h in descriptor["files"].items():
        if originals.get(n) != h:
            raise ValueError("Source hash mismatch " + n)
    registry_hash = validator.sha256_file(registry)
    registry_definition = validator.read_json(registry)
    skills = {x["skill_id"] for x in registry_definition["skills"]}
    contract = validator.read_json(DATASET_CONTRACT_PATH)
    refs = [{"uri": (source / n).as_uri(), "sha256": h} for n, h in originals.items()]
    parameters = {
        "source_files": originals,
        "source_descriptor_provenance": descriptor["provenance"],
        "time_semantics": "Derived reference playback time, not sensor acquisition timestamps.",
    }
    episodes = []
    if kind == "beckon":
        generation = validator.read_json(source / "generation.json")
        fps = generation["source_fps"]
        if fps != 30:
            raise ValueError("Unverified CSV source FPS")
        with (source / "source.csv").open() as f:
            rows = [[float(x) for x in row] for row in csv.reader(f)]
        if len(rows) < 2 or any(
            len(x) != 36 or any(not math.isfinite(y) for y in x) for x in rows
        ):
            raise ValueError("Expected finite xyz+wxyz+29 joint CSV")
        # Original G1 CSV exporter and its arm consumer use [xyz,wxyz,29 ordered joints].
        joints = G1_JOINT_NAMES
        episodes = [
            {
                "id": "beckon_reference_000",
                "skill": "beckon",
                "hz": fps,
                "joints": [x[7:] for x in rows],
                "positions": [x[:3] for x in rows],
                "quaternions": [x[3:7] for x in rows],
            }
        ]
        parameters["source_generation"] = {
            k: val
            for k, val in generation.items()
            if k not in ["intent", "intent_text"]
        }
        parameters["source_fps"] = fps
        parameters["reference_extracted_from"] = "source.csv"
        parameters["source_npz_role"] = (
            "Original generated skeleton output is preserved as provenance, not interpreted as episode joint qpos."
        )
    else:
        if definition_source is None:
            raise ValueError(
                "Verified consumer definition required for arm cycle semantics"
            )
        definition_source = definition_source.resolve()
        text = definition_source.read_text()
        # Pin recognizable original code rather than infer skill order from file names.
        for required in [
            "INTENTS=(WAVE,BECKON)",
            "PERIODS=np.array([13.8/16,1.5])",
            "np.linspace(0.,2*np.pi,self.cycle.shape[1])",
            "initial_pose'][15:29]",
        ]:
            if required not in text:
                raise ValueError("Unrecognized arm-definition semantics")
        refs.append(
            {
                "uri": definition_source.as_uri(),
                "sha256": validator.sha256_file(definition_source),
            }
        )
        source_arrays = validator.load_npz(source / "arm_cycles.npz")
        if (
            set(source_arrays) != {"neutral", "cycle"}
            or source_arrays["neutral"].shape != (14,)
            or source_arrays["cycle"].shape != (2, 101, 14)
        ):
            raise ValueError("Unexpected arm library shape")
        if any(x.numeric_errors() for x in source_arrays.values()):
            raise ValueError("Nonfinite arm library")
        joints = G1_JOINT_NAMES[15:29]
        parameters["neutral_joint_pos_rad"] = list(source_arrays["neutral"].values)
        parameters["neutral_joint_names"] = joints
        parameters["neutral_note"] = (
            "Original static neutral pose; no hold duration was recorded, so no repeated/fabricated neutral episode is emitted."
        )
        for i, (skill, period) in enumerate(
            [("wave_greet", 13.8 / 16), ("beckon", 1.5)]
        ):
            flat = source_arrays["cycle"].values[i * 101 * 14 : (i + 1) * 101 * 14]
            if any(abs(flat[j] - flat[100 * 14 + j]) > 1e-6 for j in range(14)):
                raise ValueError("Cycle endpoints not closed")
            episodes.append(
                {
                    "id": skill + "_cycle_000",
                    "skill": skill,
                    "hz": 100 / period,
                    "joints": [list(flat[k * 14 : (k + 1) * 14]) for k in range(101)],
                    "period_s": period,
                }
            )
        parameters["phase_mapping"] = (
            "101 phase samples include both cycle endpoints, mapped to source consumer periods. No interpolation, fixed 50Hz claim, or leg-joint padding."
        )
    if any(x["skill"] not in skills for x in episodes):
        raise ValueError("Skill absent from Registry")
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = []
    report = {"collection_id": source.name, "record_type": "reference", "episodes": []}
    with tempfile.TemporaryDirectory(
        prefix=".reference-collection-", dir=destination.parent
    ) as tmp:
        stage = pathlib.Path(tmp) / source.name
        stage.mkdir()
        (stage / "episodes").mkdir()
        (stage / "provenance").mkdir()
        # Keep original payloads and generation evidence under provenance; no special active asset category.
        for n in originals:
            if n == "asset.json":
                continue
            shutil.copy2(source / n, stage / "provenance" / n)
        write_json(
            stage / "provenance/source_lineage.json",
            {
                "original_folder": str(source),
                "files": originals,
                "prior_source_provenance": descriptor["provenance"],
            },
        )
        write_json(
            stage / "robot.json",
            {
                "robot_model": (
                    "g1_29dof" if kind == "beckon" else "g1_29dof_arm_subset"
                ),
                "joint_names": joints,
            },
        )
        for e in episodes:
            n = len(e["joints"])
            j = len(joints)
            hz = e["hz"]
            arrays = {
                "time_s": pack_npy("float64", (n,), [i / hz for i in range(n)]),
                "joint_names": pack_npy("unicode", (j,), joints),
                "reference_joint_pos_rad": pack_npy(
                    "float32", (n, j), [x for row in e["joints"] for x in row]
                ),
            }
            frames = {}
            for name, values, width in [
                ("reference_root_position_m", e.get("positions"), 3),
                ("reference_root_quat_wxyz", e.get("quaternions"), 4),
            ]:
                if values is not None:
                    arrays[name] = pack_npy(
                        "float32", (n, width), [x for row in values for x in row]
                    )
                    frames[name] = {
                        "frame_id": "world",
                        "axes": "G1 right-handed world; +Z up, neutral +X forward, +Y left",
                    }
            errors = {}
            check = validator.NpyArray(arrays["reference_joint_pos_rad"])
            original = [x for row in e["joints"] for x in row]
            if any(
                abs(x - y) > 1e-6 + 1e-6 * abs(x)
                for x, y in zip(original, check.values)
            ):
                raise ValueError("Precision tolerance exceeded")
            errors["reference_joint_pos_rad"] = max(
                abs(x - y) for x, y in zip(original, check.values)
            )
            trajectory_path = stage / "episodes" / (e["id"] + ".npz")
            metadata_path = trajectory_path.with_suffix(".json")
            with zipfile.ZipFile(
                trajectory_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as z:
                for name, blob in arrays.items():
                    z.writestr(name + ".npy", blob)
            episode_metadata = {
                "episode_id": e["id"],
                "collection_id": source.name,
                "skill_schedule": [
                    {"start_s": 0, "end_s": n / hz, "skill_id": e["skill"]}
                ],
                "provenance": {
                    "sources": refs,
                    "steps": [
                        {
                            "program": "normalize_reference_collections",
                            "version": VERSION,
                        }
                    ],
                    "parameters": {
                        "source_collection": source.name,
                        "derived_reference": True,
                        "cycle_period_s": e.get("period_s"),
                        "float32_max_abs_error": errors,
                        "grouping_status": "unresolved correlations with source/checkpoint-derived collections",
                    },
                },
                "group_id": None,
                "timing": {
                    "time_basis": "episode_relative_seconds",
                    "nominal_hz": hz,
                    "sampling_mode": "uniform",
                    "alignment": "single_stream",
                },
                "validation": {
                    "status": "pending",
                    "validator_version": validator.VERSION,
                    "validated_at": None,
                },
                "frames": frames,
                "notes": "Reference-only trajectory; not measured robot execution. Joint subset is explicit in robot.json.",
            }
            write_json(metadata_path, episode_metadata)
            manifest.append(
                {
                    "episode_id": e["id"],
                    "trajectory_path": str(trajectory_path.relative_to(stage)),
                    "trajectory_sha256": validator.sha256_file(trajectory_path),
                    "metadata_path": str(metadata_path.relative_to(stage)),
                    "metadata_sha256": validator.sha256_file(metadata_path),
                }
            )
            report["episodes"].append(
                {
                    "episode_id": e["id"],
                    "frames": n,
                    "joints": j,
                    "skill_id": e["skill"],
                    "group_id": None,
                }
            )
        script = pathlib.Path(__file__).resolve()
        collection_metadata = {
            "collection_id": source.name,
            "contract": {
                "id": contract["id"],
                "version": contract["version"],
                "sha256": validator.sha256_file(DATASET_CONTRACT_PATH),
            },
            "skill_registry": {
                "id": registry_definition["registry_id"],
                "version": registry_definition["registry_version"],
                "sha256": registry_hash,
            },
            "skill_ids": sorted({e["skill"] for e in episodes}),
            "record_type": "reference",
            "robot_spec": {
                "path": "robot.json",
                "sha256": validator.sha256_file(stage / "robot.json"),
            },
            "created_at": timestamp,
            "generation": {
                "sources": refs
                + [{"uri": script.as_uri(), "sha256": validator.sha256_file(script)}],
                "steps": [
                    {"program": "normalize_reference_collections", "version": VERSION}
                ],
                "parameters": parameters,
            },
            "grouping_policy": {
                "id": "unresolved_derived_source_correlations",
                "description": "Do not treat these source/checkpoint-derived references as independent training examples; resolve lineage grouping before train/val/test admission.",
            },
        }
        write_json(stage / "collection.json", collection_metadata)

        def save():
            (stage / "manifest.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in manifest)
            )

        save()
        checked = validator.validate(stage, DATASET_CONTRACT_PATH, registry)
        if checked["status"] != "passed":
            raise ValueError("Output invalid " + json.dumps(checked))
        for row in manifest:
            file_path = stage / row["metadata_path"]
            episode_metadata = validator.read_json(file_path)
            episode_metadata["validation"] = {
                "status": "passed",
                "validator_version": validator.VERSION,
                "validated_at": timestamp,
            }
            write_json(file_path, episode_metadata)
            row["metadata_sha256"] = validator.sha256_file(file_path)
        save()
        checked = validator.validate(stage, DATASET_CONTRACT_PATH, registry)
        if checked["status"] != "passed":
            raise ValueError("Final output invalid")
        for name, h in originals.items():
            if validator.sha256_file(source / name) != h:
                raise ValueError("Source changed")
        if validator.sha256_file(registry) != registry_hash:
            raise ValueError("Registry changed")
        report["validation"] = checked
        write_json(stage / "conversion_report.json", report)
        stage.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    parser.add_argument("--registry", type=pathlib.Path, required=True)
    parser.add_argument("--kind", choices=["beckon", "arms"], required=True)
    parser.add_argument("--definition-source", type=pathlib.Path)
    arguments = parser.parse_args()
    print(
        json.dumps(
            build(
                arguments.source,
                arguments.destination,
                arguments.registry,
                arguments.kind,
                arguments.definition_source,
            ),
            indent=2,
        )
    )
