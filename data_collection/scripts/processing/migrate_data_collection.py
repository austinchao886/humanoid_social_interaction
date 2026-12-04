#!/usr/bin/env python3
"""One-way, verified historical module migration. Original workspace is never modified."""
import argparse
import datetime
import json
import pathlib
import shutil
import tarfile

from data_collection.scripts.common.serialization import write_json
from data_collection.scripts.processing import convert_collection as collection_converter
from data_collection.scripts.validation import validate_dataset as validator

ROOT = pathlib.Path(__file__).resolve().parents[2]


def copy_verified(source, target):
    h = validator.sha256_file(source)
    if target.exists():
        if validator.sha256_file(target) != h:
            raise ValueError("Destination collision " + str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".partial")
        if tmp.exists():
            raise ValueError("Stale partial copy " + str(tmp))
        shutil.copy2(source, tmp)
        if validator.sha256_file(tmp) != h:
            raise ValueError("Copy hash mismatch")
        tmp.rename(target)
    return h


def migrate(source, target):
    source = source.resolve()
    target = target.resolve()
    if (target / "docs/migration/collection_normalization_report.json").exists():
        raise ValueError(
            "Historical migration is superseded by completed Collection normalization; refusing to recreate obsolete layouts."
        )
    if (
        source == target
        or target.is_relative_to(source)
        or source.is_relative_to(target)
    ):
        raise ValueError("Source/target overlap")
    if not (target / "data/skills.json").is_file():
        raise ValueError("Canonical skill registry required")
    reportdir = target / "docs/migration"
    reportdir.mkdir(parents=True, exist_ok=True)
    inventory_path = reportdir / "source_inventory.json"
    if inventory_path.exists():
        inventory = validator.read_json(inventory_path)
    else:
        inventory = {
            str(file_path.relative_to(source)): {
                "sha256": validator.sha256_file(file_path),
                "bytes": file_path.stat().st_size,
            }
            for file_path in source.rglob("*")
            if file_path.is_file() and "__pycache__" not in file_path.parts
        }
        write_json(inventory_path, inventory)
    print("SOURCE_INVENTORY", len(inventory), flush=True)
    report = {
        "source": str(source),
        "target": str(target),
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "raw_files": 0,
        "collections": [],
        "resources": [],
        "datasets": [],
        "source_files_unchanged": False,
    }
    for rel, info in inventory.items():
        if rel.startswith("data/raw/"):
            copy_verified(source / rel, target / rel)
            report["raw_files"] += 1
    print("RAW_VERIFIED", report["raw_files"], flush=True)
    for manifest in sorted((source / "data/processed").glob("*/*/manifest.jsonl")):
        old = manifest.parent
        rel = old.relative_to(source)
        new = target / rel
        new.parent.mkdir(parents=True, exist_ok=True)
        if new.exists():
            result = validator.validate(
                new, collection_converter.CONTRACT, target / "data/skills.json"
            )
            if result["status"] != "passed":
                raise ValueError("Existing collection invalid " + str(new))
            # Existing smoke is retained only when it references this exact old manifest.
            collection_metadata = validator.read_json(new / "collection.json")
            refs = collection_metadata["generation"]["sources"]
            if not any(
                x["uri"] == manifest.as_uri()
                and x["sha256"] == validator.sha256_file(manifest)
                for x in refs
            ):
                raise ValueError("Existing collection is not this source " + str(new))
            status = "previously_migrated"
        else:
            converted = collection_converter.convert(
                old, new, target / "data/skills.json"
            )
            result = converted["validation"]
            status = "converted"
        unresolved = [
            x["episode_id"]
            for x in result["episodes"]
            if validator.read_json(new / "episodes" / (x["episode_id"] + ".json"))[
                "group_id"
            ]
            is None
        ]
        # Preserve collection-specific recipe, case, rejection and model-description JSON separately.
        for file_path in old.rglob("*.json"):
            if file_path.parent.name == "episodes" and not file_path.name.endswith(
                ".model.json"
            ):
                continue
            if file_path.name == "collection.json":
                continue
            dst = new / "provenance" / file_path.relative_to(old)
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = collection_converter.clean(validator.read_json(file_path))
            if not dst.exists():
                write_json(dst, data)
        for file_path in old.glob("rejected.jsonl"):
            data = [
                collection_converter.clean(json.loads(x))
                for x in file_path.read_text().splitlines()
                if x.strip()
            ]
            dst = new / "provenance" / file_path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_text("".join(json.dumps(x) + "\n" for x in data))
        report["collections"].append(
            {
                "collection": str(rel),
                "status": status,
                "episodes": result["episode_count"],
                "storage_valid": True,
                "unresolved_group_count": len(unresolved),
                "training_admission": (
                    "blocked_unresolved_groups"
                    if unresolved
                    else "requires_dataset_requirements_and_split_validation"
                ),
            }
        )
        print(
            "COLLECTION",
            old.name,
            result["episode_count"],
            "unresolved",
            len(unresolved),
            flush=True,
        )
    rename_report_path = reportdir / "asset_rename_report.json"
    asset_rename = (
        validator.read_json(rename_report_path) if rename_report_path.exists() else None
    )
    if asset_rename:
        for rel in asset_rename["new_assets"]:
            folder = validator.resolve_contained_path(target, rel)
            asset = validator.read_json(folder / "asset.json")
            for name, h in asset["files"].items():
                if (
                    validator.sha256_file(
                        validator.resolve_contained_path(folder, name)
                    )
                    != h
                ):
                    raise ValueError("Renamed asset changed: " + rel)
            report["resources"].append(
                {
                    "path": rel,
                    "artifact_kind": "motion_asset",
                    "asset_id": asset["asset_id"],
                    "status": "preserved_asset_not_episode_collection",
                }
            )
    for folder in sorted((source / "data/processed").glob("*/*")):
        if not folder.is_dir() or (folder / "manifest.jsonl").exists():
            continue
        if asset_rename:
            continue
        for file_path in folder.rglob("*"):
            if file_path.is_file():
                copy_verified(file_path, target / file_path.relative_to(source))
        report["resources"].append(
            {
                "path": str(folder.relative_to(source)),
                "status": "original_reference_asset_not_episode_contract",
            }
        )
    # Canonical YAML recipes are retained; no simulation/generation is started.
    for file_path in (source / "configs").rglob("*"):
        if file_path.is_file():
            destination = target / file_path.relative_to(source)
            if asset_rename and file_path.suffix == ".yaml":
                expected = file_path.read_text()
                for old_path, new_path in asset_rename["renamed_paths"].items():
                    expected = expected.replace(old_path, new_path)
                if destination.exists() and destination.read_text() != expected:
                    raise ValueError(
                        "Config changed independently: " + str(destination)
                    )
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(expected)
            else:
                copy_verified(file_path, destination)
    # Preserve original tools/docs as a non-executable reference archive, not active v1 exporters.
    archive = reportdir / "original_tooling.tar.gz"
    if not archive.exists():
        with tarfile.open(archive, "w:gz") as tar:
            for name in ["tools", "run_files", "docs", "README.md"]:
                file_path = source / name
                if file_path.exists():
                    tar.add(
                        file_path,
                        arcname=name,
                        filter=lambda info: (
                            None
                            if "__pycache__" in info.name or info.name.endswith(".pyc")
                            else info
                        ),
                    )
    for ds in sorted((source / "data/datasets").glob("*/manifest.jsonl")):
        rows = [json.loads(x) for x in ds.read_text().splitlines() if x.strip()]
        out = []
        problems = []
        groups = {}
        collection_contracts = {}
        for row in rows:
            oldfile = source / row["trajectory_path"]
            rel = oldfile.relative_to(source)
            newfile = target / rel
            collection = newfile.parent.parent
            episode_id = row["episode_id"]
            episode_metadata = validator.read_json(newfile.with_suffix(".json"))
            collection_metadata = validator.read_json(collection / "collection.json")
            split = row.get("split")
            group_id = episode_metadata["group_id"]
            if validator.sha256_file(oldfile) != row["trajectory_sha256"]:
                raise ValueError("Original dataset hash mismatch")
            if group_id is None:
                problems.append(
                    {"episode_id": episode_id, "reason": "unresolved_group"}
                )
            else:
                if group_id in groups and groups[group_id] != split:
                    problems.append(
                        {
                            "episode_id": episode_id,
                            "reason": "group_crosses_splits",
                            "group_id": group_id,
                        }
                    )
                groups[group_id] = split
            collection_contracts[str(collection.relative_to(target))] = (
                collection_metadata["contract"]
            )
            out.append(
                {
                    "collection_id": collection_metadata["collection_id"],
                    "episode_id": episode_id,
                    "trajectory_path": str(newfile.relative_to(target)),
                    "trajectory_sha256": validator.sha256_file(newfile),
                    "metadata_path": str(
                        newfile.with_suffix(".json").relative_to(target)
                    ),
                    "metadata_sha256": validator.sha256_file(
                        newfile.with_suffix(".json")
                    ),
                    "split": split,
                    "group_id": group_id,
                    "skill_ids": sorted(
                        {x["skill_id"] for x in episode_metadata["skill_schedule"]}
                    ),
                }
            )
        folder = target / "data/datasets" / ds.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(x) + "\n" for x in out)
        existing = folder / "manifest.jsonl"
        if existing.exists() and existing.read_text() != text:
            raise ValueError("Dataset destination collision " + str(folder))
        if not existing.exists():
            existing.write_text(text)
        definition = {
            "schema_version": 1,
            "dataset_id": ds.parent.name,
            "collection_contracts": collection_contracts,
            "skill_registry": validator.read_json(target / "data/skills.json")[
                "registry_version"
            ],
            "source_manifest": {
                "uri": ds.as_uri(),
                "sha256": validator.sha256_file(ds),
            },
            "episode_count": len(out),
            "admission": {
                "status": (
                    "blocked"
                    if problems
                    else "split_checks_passed_model_requirements_pending"
                ),
                "issues": problems,
            },
        }
        write_json(folder / "dataset.json", definition)
        report["datasets"].append(
            {
                "dataset_id": ds.parent.name,
                "episodes": len(out),
                "admission": definition["admission"]["status"],
                "issues": len(problems),
            }
        )
        # Keep all original selection settings in normalized provenance, not as active definitions.
        for file_path in ds.parent.glob("*.json"):
            dest = folder / "provenance" / file_path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_json(dest, collection_converter.clean(validator.read_json(file_path)))
    catalog = {
        "schema_version": 1,
        "collections": report["collections"],
        "datasets": report["datasets"],
        "resources": report["resources"],
    }
    write_json(target / "data/datasets/catalog.json", catalog)
    # Verify every source file again, including source code and original registry.
    for rel, info in inventory.items():
        file_path = source / rel
        if (
            not file_path.is_file()
            or validator.sha256_file(file_path) != info["sha256"]
        ):
            raise ValueError("Original source changed " + rel)
    report["source_files_unchanged"] = True
    report["source_inventory_files"] = len(inventory)
    report["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(reportdir / "migration_report.json", report)
    print("MIGRATION_COMPLETE", json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--target", required=True, type=pathlib.Path)
    arguments = parser.parse_args()
    migrate(arguments.source, arguments.target)
