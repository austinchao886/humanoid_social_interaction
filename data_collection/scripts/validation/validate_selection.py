#!/usr/bin/env python3
"""Read-only validation of rebuilt Dataset selection indexes."""
import argparse
import json
import pathlib
import sys

from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[2]


def validate(dataset, root, training=False):
    dataset = dataset.resolve()
    root = root.resolve()
    definition = validator.read_json(dataset / "dataset.json")
    errors = []
    blocked = []
    seen = set()
    groups = {}
    collections = {}
    count = 0
    rows = [
        json.loads(x)
        for x in (dataset / "manifest.jsonl").read_text().splitlines()
        if x.strip()
    ]
    if len(rows) != definition["episode_count"]:
        errors.append("Episode count mismatch")
    for row in rows:
        count += 1
        try:
            identity = (row["collection_id"], row["episode_id"])
            if identity in seen:
                raise ValueError("Duplicate episode selection")
            seen.add(identity)
            trajectory = validator.resolve_contained_path(root, row["trajectory_path"])
            metadata = validator.resolve_contained_path(root, row["metadata_path"])
            collection = trajectory.parent.parent
            if metadata != trajectory.with_suffix(".json"):
                raise ValueError("Metadata/trajectory path mismatch")
            if (
                validator.sha256_file(trajectory) != row["trajectory_sha256"]
                or validator.sha256_file(metadata) != row["metadata_sha256"]
            ):
                raise ValueError("Selected file hash mismatch")
            if collection not in collections:
                collection_metadata = validator.read_json(
                    collection / "collection.json"
                )
                declared = definition["collection_contracts"].get(
                    str(collection.relative_to(root))
                )
                if collection_metadata["contract"] != declared:
                    raise ValueError("Collection contract declaration mismatch")
                checked = validator.validate(
                    collection,
                    ROOT / "contracts/dataset/1.0.0/contract.json",
                    root / "data/skills.json",
                )
                if checked["status"] != "passed":
                    raise ValueError("Referenced collection invalid")
                index = {
                    x["episode_id"]: x
                    for line in (collection / "manifest.jsonl").read_text().splitlines()
                    if line.strip()
                    for x in [json.loads(line)]
                }
                collections[collection] = (collection_metadata, index)
            collection_metadata, index = collections[collection]
            if collection_metadata["collection_id"] != row["collection_id"]:
                raise ValueError("Collection identity mismatch")
            source = index[row["episode_id"]]
            if (
                validator.resolve_contained_path(collection, source["trajectory_path"])
                != trajectory
                or validator.resolve_contained_path(collection, source["metadata_path"])
                != metadata
            ):
                raise ValueError("Selection not in collection manifest")
            episode_metadata = validator.read_json(metadata)
            if row["group_id"] != episode_metadata["group_id"]:
                raise ValueError("Group ID mismatch")
            if row["skill_ids"] != sorted(
                {x["skill_id"] for x in episode_metadata["skill_schedule"]}
            ):
                raise ValueError("Selected skill mismatch")
            split = row["split"]
            if split not in ["train", "val", "validation", "test"]:
                raise ValueError("Invalid split")
            split = "val" if split == "validation" else split
            group_id = episode_metadata["group_id"]
            if group_id is None:
                blocked.append(
                    {"episode_id": row["episode_id"], "reason": "unresolved_group"}
                )
            elif group_id in groups and groups[group_id] != split:
                blocked.append(
                    {
                        "episode_id": row["episode_id"],
                        "reason": "group_crosses_splits",
                        "group_id": group_id,
                    }
                )
            else:
                groups[group_id] = split
            original = episode_metadata["provenance"]["parameters"].get(
                "source_metadata", {}
            )
            if original.get("accepted") is False or original.get("completed") is False:
                blocked.append(
                    {
                        "episode_id": row["episode_id"],
                        "reason": "source_rejected_or_incomplete",
                    }
                )
        except Exception as ex:
            errors.append({"episode_id": row.get("episode_id"), "error": str(ex)})
    if not rows:
        errors.append("Empty dataset")
    return {
        "dataset_id": definition["dataset_id"],
        "status": (
            "failed" if errors else "blocked" if training and blocked else "passed"
        ),
        "episodes": count,
        "collections": len(collections),
        "errors": errors,
        "training_blockers": blocked,
        "model_requirements": "not checked; this validates files, contracts and split grouping only",
    }


if __name__ == "__main__":
    file_path = argparse.ArgumentParser(description=__doc__)
    file_path.add_argument("dataset", type=pathlib.Path)
    file_path.add_argument("--root", type=pathlib.Path, default=ROOT)
    file_path.add_argument("--for-training", action="store_true")
    source_arrays = file_path.parse_args()
    try:
        r = validate(
            source_arrays.dataset, source_arrays.root, source_arrays.for_training
        )
    except Exception as ex:
        r = {"status": "failed", "errors": [str(ex)]}
    print(json.dumps(r, indent=2))
    sys.exit(0 if r["status"] == "passed" else 1)
