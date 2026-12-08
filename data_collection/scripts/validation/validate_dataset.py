#!/usr/bin/env python3
"""Read-only Dataset Contract v1 validator and legacy inventory. Python stdlib only."""
import argparse
import array
import ast
import collections
import datetime
import hashlib
import json
import math
import pathlib
import re
import sys
import zipfile

from common.scripts.json_files import read_json as common_read_json

VERSION = "1.0.0"
DEFAULT_CONTRACT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "contracts/dataset/1.0.0/contract.json"
)


def sha256_file(file_path):
    """Calculate SHA256 without loading the full file into memory."""
    checksum = hashlib.sha256()
    with file_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(file_path):
    """Read contract JSON; NaN and Infinity are rejected."""
    return common_read_json(file_path, reject_nonfinite=True)


def json_value_type(value):
    """Match JSON types, checking bool before int because bool subclasses int."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, (float, int)):
        return "number"
    return "unknown"


def validate_metadata(value, field_spec, path=""):
    errors = []
    types = field_spec.get("type", [])
    types = [types] if isinstance(types, str) else types
    kind = json_value_type(value)
    if types and kind not in types:
        return [path + ": expected " + str(types)]
    if "enum" in field_spec and value not in field_spec["enum"]:
        errors.append(path + ": invalid enum")
    if isinstance(value, str):
        if len(value) < field_spec.get("minLength", 0):
            errors.append(path + ": empty string")
        if "pattern" in field_spec and not re.fullmatch(field_spec["pattern"], value):
            errors.append(path + ": invalid pattern")
        if field_spec.get("format") == "date-time":
            try:
                if (
                    datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo
                    is None
                ):
                    raise ValueError()
            except ValueError:
                errors.append(path + ": expected timezone-aware ISO timestamp")
    if kind == "number" and not math.isfinite(value):
        errors.append(path + ": nonfinite JSON number")
    if kind == "number" and (
        "exclusiveMinimum" in field_spec and value <= field_spec["exclusiveMinimum"]
    ):
        errors.append(path + ": must be positive")
    if isinstance(value, list):
        if len(value) < field_spec.get("minItems", 0):
            errors.append(path + ": empty list")
        for i, x in enumerate(value):
            errors += validate_metadata(
                x, field_spec.get("items", {}), path + "/" + str(i)
            )
    if isinstance(value, dict):
        props = field_spec.get("properties", {})
        for field_name in field_spec.get("required", []):
            if field_name not in value:
                errors.append(path + "/" + field_name + ": required")
        for field_name, field_value in value.items():
            if field_name in props:
                errors += validate_metadata(
                    field_value, props[field_name], path + "/" + field_name
                )
            elif field_spec.get("additionalProperties") is False:
                errors.append(path + "/" + field_name + ": unknown field")
            elif isinstance(field_spec.get("additionalProperties"), dict):
                errors += validate_metadata(
                    field_value,
                    field_spec["additionalProperties"],
                    path + "/" + field_name,
                )
    return errors


def resolve_contained_path(root, relative):
    file_path = pathlib.Path(relative)
    if file_path.is_absolute():
        raise ValueError("absolute path forbidden: " + str(relative))
    file_path = (root / file_path).resolve()
    if not file_path.is_relative_to(root.resolve()):
        raise ValueError("path escapes root: " + relative)
    return file_path


class NpyArray:
    def __init__(self, data):
        if data[:6] != b"\x93NUMPY" or data[6] not in (1, 2, 3):
            raise ValueError("invalid NPY header")
        sizebytes = 2 if data[6] == 1 else 4
        offset = 8 + sizebytes
        length = int.from_bytes(data[8:offset], "little")
        h = ast.literal_eval(
            data[offset : offset + length].decode("utf8" if data[6] == 3 else "latin1")
        )
        self.shape = h["shape"]
        self.descr = h["descr"]
        self.fortran = h["fortran_order"]
        if self.fortran:
            raise ValueError("Fortran arrays unsupported: convert to C order")
        if not isinstance(self.descr, str):
            raise ValueError("structured dtype unsupported")
        dt = self.descr
        kind = dt[1:2]
        width = int(dt[2:])
        count = math.prod(self.shape)
        raw = data[offset + length :]
        if len(raw) != count * width * (4 if kind == "U" else 1):
            raise ValueError("NPY payload size mismatch")
        self.dtype = (
            ("float" + str(width * 8))
            if kind == "f"
            else (
                "bool"
                if kind == "b" and width == 1
                else "unicode" if kind == "U" else dt
            )
        )
        if kind == "f" and width in (4, 8):
            field_value = array.array("f" if width == 4 else "d")
            field_value.frombytes(raw)
            if dt[0] in "<>" and ((dt[0] == "<") != (sys.byteorder == "little")):
                field_value.byteswap()
            self.values = field_value
        elif self.dtype == "bool":
            if any(b not in (0, 1) for b in raw):
                raise ValueError("invalid boolean value")
            self.values = raw
        elif kind == "U":
            encoding = (
                "utf-32-le"
                if dt[0] == "<" or dt[0] == "=" and sys.byteorder == "little"
                else "utf-32-be"
            )
            self.values = [
                raw[i : i + width * 4].decode(encoding).rstrip("\0")
                for i in range(0, len(raw), width * 4)
            ]
        else:
            self.values = None

    def numeric_errors(self):
        if self.dtype not in ("float32", "float64"):
            return []
        return [i for i, x in enumerate(self.values) if not math.isfinite(x)]


def load_npz(file_path):
    with zipfile.ZipFile(file_path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate NPZ members")
        if any(not n.endswith(".npy") or "/" in n for n in names):
            raise ValueError("invalid NPZ member")
        if sum(x.file_size for x in z.infolist()) > 1024**3:
            raise ValueError("episode exceeds 1GiB decode limit")
        return {n[:-4]: NpyArray(z.read(n)) for n in names}


def validate_arrays(arrays, contract, record, robot, episode_metadata):
    errors = []
    specs = contract["arrays"]
    rules = contract["rules"]
    dims = {}
    for key, dim in [
        ("time_s", "T"),
        ("joint_names", "J"),
        ("visitor_ids", "N"),
        ("foot_names", "F"),
    ]:
        if key in arrays and len(arrays[key].shape) == 1:
            dims[dim] = arrays[key].shape[0]
    for field_name, field_spec in specs.items():
        if record in field_spec["required_for"] and field_name not in arrays:
            errors.append(field_name + ": required for " + record)
    for field_name, field_value in arrays.items():
        if field_name.endswith("_valid"):
            base = field_name[:-6]
            if base not in specs or base not in arrays:
                errors.append(field_name + ": orphan mask")
                continue
            if field_value.dtype != "bool" or field_value.shape != arrays[base].shape:
                errors.append(field_name + ": mask shape/dtype mismatch")
            if record in specs[base]["required_for"]:
                errors.append(field_name + ": required core arrays cannot be masked")
            continue
        if field_name not in specs:
            errors.append(field_name + ": unknown array")
            continue
        field_spec = specs[field_name]
        if field_value.dtype != field_spec["dtype"]:
            errors.append(
                field_name
                + ": dtype "
                + field_value.dtype
                + " != "
                + field_spec["dtype"]
            )
        expected = tuple(dims.get(x, x) for x in field_spec["shape"])
        if field_value.shape != expected:
            errors.append(
                field_name
                + ": shape "
                + str(field_value.shape)
                + " != "
                + str(expected)
            )
        for dep in field_spec.get("requires", []):
            if dep not in arrays:
                errors.append(field_name + ": requires " + dep)
        if field_spec.get("requires_frame") and field_name not in episode_metadata.get(
            "frames", {}
        ):
            errors.append(field_name + ": coordinate frame metadata required")
        if field_value.values is None:
            continue
        mask = arrays.get(field_name + "_valid")
        validmask = (
            mask is not None
            and mask.dtype == "bool"
            and mask.shape == field_value.shape
        )
        bad = field_value.numeric_errors()
        if any(
            math.isinf(field_value.values[i]) or not validmask or mask.values[i]
            for i in bad
        ):
            errors.append(
                field_name + ": nonfinite value without valid missing-data mask"
            )
        if (
            field_spec.get("quaternion")
            and len(field_value.shape) == 2
            and field_value.shape[1] == 4
        ):
            for i in range(field_value.shape[0]):
                vals = field_value.values[i * 4 : i * 4 + 4]
                if validmask and not all(mask.values[i * 4 : i * 4 + 4]):
                    continue
                if (
                    all(math.isfinite(x) for x in vals)
                    and abs(math.sqrt(sum(x * x for x in vals)) - 1)
                    > rules["quaternion_norm_tolerance"]
                ):
                    errors.append(field_name + ": quaternion not normalized")
                    break
    if "joint_names" in arrays and list(
        arrays["joint_names"].values or []
    ) != robot.get("joint_names"):
        errors.append("joint_names: robot specification order mismatch")
    for name in ["joint_names", "visitor_ids", "foot_names"]:
        if name in arrays and arrays[name].values is not None:
            field_value = arrays[name].values
            if len(set(field_value)) != len(field_value) or any(
                not x for x in field_value
            ):
                errors.append(name + ": duplicate/empty identifiers")
    if dims.get("T", 0) < rules["minimum_samples"]:
        errors.append("time_s: at least two samples required")
    if (
        "time_s" in arrays
        and arrays["time_s"].dtype == "float64"
        and arrays["time_s"].shape == (dims.get("T"),)
    ):
        timestamps = arrays["time_s"].values
        if timestamps and abs(timestamps[0]) > rules["time_tolerance_s"]:
            errors.append("time_s: must start at zero")
        if any(y <= x for x, y in zip(timestamps, timestamps[1:])):
            errors.append("time_s: not strictly increasing")
        hz = episode_metadata.get("timing", {}).get("nominal_hz", 0)
        if (
            episode_metadata.get("timing", {}).get("sampling_mode", "uniform")
            == "uniform"
            and hz > 0
            and any(
                abs((y - x) - 1 / hz)
                > max(
                    rules["sampling_absolute_tolerance_s"],
                    rules["sampling_relative_tolerance"] / hz,
                )
                for x, y in zip(timestamps, timestamps[1:])
            )
        ):
            errors.append("time_s: nominal frequency mismatch")
        schedule = episode_metadata.get("skill_schedule", [])
        if timestamps and schedule:
            tol = rules["time_tolerance_s"]
            end = timestamps[-1] + 1 / hz if hz > 0 else timestamps[-1]
            if (
                abs(schedule[0]["start_s"]) > tol
                or abs(schedule[-1]["end_s"] - end) > tol
            ):
                errors.append(
                    "skill_schedule: must cover [0, final sample + nominal dt)"
                )
            for i, field_spec in enumerate(schedule):
                if field_spec["end_s"] <= field_spec["start_s"] or (
                    i and abs(field_spec["start_s"] - schedule[i - 1]["end_s"]) > tol
                ):
                    errors.append(
                        "skill_schedule: invalid, gapped or overlapping interval"
                    )
                    break
    return errors


def validate_annotations(root, reference, core, referenced, paths, contract_path):
    errors = []
    for key, hashkey in [("path", "sha256"), ("schema_path", "schema_sha256")]:
        file_path = resolve_contained_path(root, reference[key])
        referenced.add(file_path)
        if sha256_file(file_path) != reference[hashkey]:
            errors.append("annotations " + key + ": hash mismatch")
    file_path = resolve_contained_path(root, reference["path"])
    if file_path in paths:
        errors.append("annotations: duplicate payload path")
    paths.add(file_path)
    profile_path = resolve_contained_path(root, reference["schema_path"])
    # Accept only the shipped, versioned profile; arbitrary schemas cannot bypass checks.
    shipped = [
        contract_path.parent / name
        for name in ["wave_annotations.json", "wave_fast_annotations.json"]
    ] + list(contract_path.parent.glob("source_*_annotations.json"))
    if not any(
        file_path.is_file() and sha256_file(profile_path) == sha256_file(file_path)
        for file_path in shipped
    ):
        return errors + ["annotations: unrecognized schema"]
    profile = read_json(profile_path)
    arrays = load_npz(file_path)
    specs = profile["arrays"]
    timestamps = core.get("time_s")
    if timestamps is None or len(timestamps.shape) != 1:
        return errors + ["annotations: core time axis unavailable"]
    if set(arrays) - set(specs) or {
        field_name
        for field_name, field_spec in specs.items()
        if not field_spec.get("optional")
    } - set(arrays):
        errors.append("annotations: missing or unknown fields")
    for field_name, field_value in arrays.items():
        if field_name not in specs:
            continue
        spec = specs[field_name]
        shape = tuple(timestamps.shape[0] if x == "T" else x for x in spec["shape"])
        if field_value.shape != shape or field_value.dtype != spec["dtype"]:
            errors.append("annotations " + field_name + ": shape/dtype mismatch")
        if field_value.numeric_errors():
            errors.append("annotations " + field_name + ": nonfinite values")
    return errors


def validate(root, contract_path, registry_path, for_training=False):
    contract = read_json(contract_path)
    schemas = contract["metadata_schemas"]
    errors = []
    warnings = []
    episodes = []
    collection_metadata = read_json(root / "collection.json")
    errors += validate_metadata(
        collection_metadata, schemas["collection"], "collection"
    )
    if errors:
        return {"status": "failed", "errors": errors, "episodes": []}
    reference = collection_metadata["contract"]
    if (reference["id"], reference["version"], reference["sha256"]) != (
        contract["id"],
        contract["version"],
        sha256_file(contract_path),
    ):
        errors.append("contract identity/version/hash mismatch")
    registry_definition = read_json(registry_path)
    registry_reference = collection_metadata["skill_registry"]
    if (
        registry_reference["id"],
        registry_reference["version"],
        registry_reference["sha256"],
    ) != (
        registry_definition.get("registry_id"),
        registry_definition.get("registry_version"),
        sha256_file(registry_path),
    ):
        errors.append("skill registry identity/version/hash mismatch")
    skills = registry_definition.get("skills", [])
    ids = [field_spec.get("skill_id") for field_spec in skills]
    if len(set(ids)) != len(ids) or any(
        not x or not field_spec.get("action_name") or "legacy_intents" in field_spec
        for x, field_spec in zip(ids, skills)
    ):
        errors.append("invalid skill registry entries")
    if not set(collection_metadata["skill_ids"]) <= set(ids) or len(
        set(collection_metadata["skill_ids"])
    ) != len(collection_metadata["skill_ids"]):
        errors.append("collection skill_ids invalid")
    robot_spec_path = resolve_contained_path(
        root, collection_metadata["robot_spec"]["path"]
    )
    robot = read_json(robot_spec_path)
    errors += validate_metadata(robot, schemas["robot"], "robot")
    if sha256_file(robot_spec_path) != collection_metadata["robot_spec"]["sha256"]:
        errors.append("robot specification hash mismatch")
    seen = set()
    paths = set()
    referenced = set()
    for line_no, line in enumerate(
        (root / "manifest.jsonl").read_text().splitlines(), 1
    ):
        if not line.strip():
            continue
        episode_errors = []
        row = {}
        try:
            row = json.loads(line)
            episode_errors += validate_metadata(row, schemas["manifest"], "manifest")
            if episode_errors:
                raise ValueError("; ".join(episode_errors))
            episode_id = row["episode_id"]
            if episode_id in seen:
                episode_errors.append("duplicate episode_id")
            seen.add(episode_id)
            for key, hashkey in [
                ("trajectory_path", "trajectory_sha256"),
                ("metadata_path", "metadata_sha256"),
            ]:
                file_path = resolve_contained_path(root, row[key])
                referenced.add(file_path)
                if file_path in paths:
                    episode_errors.append("duplicate manifest path")
                paths.add(file_path)
                if sha256_file(file_path) != row[hashkey]:
                    episode_errors.append(key + ": hash mismatch")
            episode_metadata = read_json(
                resolve_contained_path(root, row["metadata_path"])
            )
            episode_errors += validate_metadata(
                episode_metadata, schemas["episode"], "episode"
            )
            if validate_metadata(episode_metadata, schemas["episode"]):
                raise ValueError("invalid episode metadata")
            if (
                episode_metadata["episode_id"] != episode_id
                or episode_metadata["collection_id"]
                != collection_metadata["collection_id"]
            ):
                episode_errors.append("episode identity mismatch")
            if any(
                field_spec["skill_id"] not in collection_metadata["skill_ids"]
                for field_spec in episode_metadata["skill_schedule"]
            ):
                episode_errors.append("unregistered or undeclared skill")
            timing = episode_metadata["timing"]
            if collection_metadata["record_type"] == "paired" and (
                timing["alignment"] != "reference_at_t_measured_at_t"
                or not timing.get("alignment_evidence")
            ):
                episode_errors.append(
                    "paired record requires explicit alignment and evidence"
                )
            if (
                collection_metadata["record_type"] != "paired"
                and timing["alignment"] != "single_stream"
            ):
                episode_errors.append(
                    "single-stream record requires single_stream alignment"
                )
            if episode_metadata["validation"]["status"] == "failed":
                episode_errors.append("episode marked failed by prior validation")
            if (
                episode_metadata["validation"]["status"] == "passed"
                and episode_metadata["validation"]["validated_at"] is None
            ):
                episode_errors.append("passed validation requires timestamp")
            if episode_metadata["group_id"] is None:
                if for_training:
                    episode_errors.append(
                        "group_id unresolved: training admission forbidden"
                    )
                else:
                    warnings.append(episode_id + ": group_id unresolved; storage only")
            arrays = load_npz(resolve_contained_path(root, row["trajectory_path"]))
            episode_errors += validate_arrays(
                arrays,
                contract,
                collection_metadata["record_type"],
                robot,
                episode_metadata,
            )
            if "annotations" in episode_metadata:
                episode_errors += validate_annotations(
                    root,
                    episode_metadata["annotations"],
                    arrays,
                    referenced,
                    paths,
                    contract_path,
                )
        except Exception as ex:
            episode_errors.append(str(ex))
        episodes.append(
            {
                "episode_id": row.get("episode_id"),
                "line": line_no,
                "status": "failed" if episode_errors else "passed",
                "errors": episode_errors,
            }
        )
    if not episodes:
        errors.append("empty collection")
    orphan = [
        str(file_path.relative_to(root))
        for file_path in (root / "episodes").rglob("*")
        if file_path.is_file()
        and file_path.suffix in (".npz", ".json")
        and file_path.resolve() not in referenced
    ]
    if orphan:
        errors.append("unindexed episode files: " + str(orphan[:10]))
    return {
        "status": (
            "failed" if errors or any(e["errors"] for e in episodes) else "passed"
        ),
        "errors": errors,
        "warnings": warnings,
        "episode_count": len(episodes),
        "episodes": episodes,
    }


def audit(old, contract_path, registry_path):
    """Legacy format inventory, never renames fields or declares semantic compatibility."""
    collections_out = []
    for manifest in sorted((old / "data/processed").glob("*/*/manifest.jsonl")):
        root = manifest.parent
        native_result = {
            "status": "failed",
            "errors": ["collection.json missing; legacy layout is not v1"],
        }
        if (root / "collection.json").exists():
            try:
                result = validate(root, contract_path, registry_path)
            except Exception as ex:
                result = {"status": "failed", "errors": [str(ex)]}
            native_result = result
            if result["status"] == "passed":
                collections_out.append(
                    {"collection": str(root.relative_to(old)), "native_v1": result}
                )
                continue
        rows = [
            read
            for line in manifest.read_text().splitlines()
            if line.strip()
            for read in [json.loads(line)]
        ]
        variants = collections.Counter()
        numeric_failed = []
        missing_files = []
        hash_failed = []
        missing_group = 0
        missing_skill = 0
        paired_count = 0
        legacy_labels = 0
        for row in rows:
            episode_id = row.get("episode_id", "unknown")
            path = row.get("trajectory_path")
            missing_group += not bool(row.get("group_id"))
            missing_skill += not bool(row.get("skill_id"))
            legacy_labels += bool(row.get("intent") or row.get("intention"))
            try:
                if not path:
                    raise ValueError("no trajectory_path")
                # Historical manifests use collection-relative paths; reject escapes.
                file_path = resolve_contained_path(root, path)
                if not file_path.is_file():
                    missing_files.append(episode_id)
                    continue
                if (
                    not row.get("trajectory_sha256")
                    or sha256_file(file_path) != row["trajectory_sha256"]
                ):
                    hash_failed.append(episode_id)
                arrays = load_npz(file_path)
                variants[",".join(sorted(arrays))] += 1
                paired_count += all(
                    field_name in arrays
                    for field_name in [
                        "observed_joint_pos_rad",
                        "executed_joint_pos_rad",
                        "sonic_reference",
                    ]
                )
                bad = [
                    field_name
                    for field_name, field_value in arrays.items()
                    if field_value.numeric_errors()
                ]
                timestamps = arrays.get("time_s")
                if (
                    not timestamps
                    or timestamps.values is None
                    or len(timestamps.shape) != 1
                    or len(timestamps.values) < 2
                    or any(
                        y <= x for x, y in zip(timestamps.values, timestamps.values[1:])
                    )
                ):
                    bad.append("time_s")
                if bad:
                    numeric_failed.append({"episode_id": episode_id, "fields": bad})
            except Exception as ex:
                numeric_failed.append({"episode_id": episode_id, "error": str(ex)})
        collections_out.append(
            {
                "collection": str(root.relative_to(old)),
                "native_v1": native_result,
                "episode_count": len(rows),
                "candidate": (
                    "requires_source_review"
                    if paired_count
                    or missing_skill
                    or missing_files
                    or hash_failed
                    or numeric_failed
                    else "metadata_and_array_conversion_candidate"
                ),
                "paired_arrays_present": paired_count,
                "missing_group_id": missing_group,
                "missing_skill_id": missing_skill,
                "old_label_rows": legacy_labels,
                "missing_files": missing_files,
                "hash_failures": hash_failed,
                "numeric_failures": numeric_failed,
                "array_schemas": [
                    {"fields": field_name.split(","), "count": field_value}
                    for field_name, field_value in variants.items()
                ],
            }
        )
    return {
        "mode": "read_only_legacy_audit",
        "validator_version": VERSION,
        "contract_sha256": sha256_file(contract_path),
        "source": str(old),
        "collections": collections_out,
        "note": "Conversion candidates are not contract passes. No migration, writes, inferred reference, or inferred grouping performed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=pathlib.Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--registry", type=pathlib.Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    field_value = sub.add_parser("validate")
    field_value.add_argument("collection", type=pathlib.Path)
    field_value.add_argument("--for-training", action="store_true")
    q = sub.add_parser("audit")
    q.add_argument("source", type=pathlib.Path)
    args = parser.parse_args()
    try:
        result = (
            validate(args.collection, args.contract, args.registry, args.for_training)
            if args.mode == "validate"
            else audit(args.source, args.contract, args.registry)
        )
    except Exception as ex:
        result = {"status": "failed", "errors": [str(ex)]}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if result.get("status") == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
