"""Build an immutable three-skill selection from accepted, pre-grouped collections."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from data_collection.scripts.common.paths import DATA_COLLECTION_ROOT
from data_collection.scripts.validation.validate_dataset import sha256_file
from data_collection.scripts.validation.validate_selection import validate


def select(collections, output):
    root = DATA_COLLECTION_ROOT
    original = root / "data/datasets/wave_greet_beckon_recovery_v2"
    spec = json.loads((original / "dataset.json").read_text())
    rows = [json.loads(line) for line in (original / "manifest.jsonl").read_text().splitlines()]
    source = original / "manifest.jsonl"
    spec["source_manifest"] = {
        "uri": source.relative_to(root).as_posix(),
        "sha256": sha256_file(source),
    }
    spec["approach_source_manifests"] = {}
    for path in collections:
        path = path.resolve()
        collection = json.loads((path / "collection.json").read_text())
        relative = path.relative_to(root).as_posix()
        spec["collection_contracts"][relative] = collection["contract"]
        spec["approach_source_manifests"][relative] = sha256_file(path / "manifest.jsonl")
        for line in (path / "manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            meta = json.loads((path / row["metadata_path"]).read_text())
            params = meta["provenance"]["parameters"]
            if collection["record_type"] != "paired" or not params["behavior"]["behavior_passed"]:
                raise ValueError(f"Collection lacks eligible measured pairs: {path}")
            scenario = params["scenario"]
            row.update(
                collection_id=collection["collection_id"],
                skill_ids=["approach_visitor"],
                split=scenario.get("split", "train"),
                group_id=meta["group_id"],
            )
            for key in ("metadata_path", "trajectory_path"):
                row[key] = (path / row[key]).relative_to(root).as_posix()
            rows.append(row)
    if output.exists():
        raise FileExistsError(output)
    spec.update(dataset_id=output.name, episode_count=len(rows))
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        (stage / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (stage / "dataset.json").write_text(json.dumps(spec, indent=2) + "\n")
        report = validate(stage, root, training=True)
        (stage / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        if report["status"] != "passed":
            raise ValueError(report)
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("collections", type=Path, nargs="+")
    args = p.parse_args()
    select(args.collections, args.output)
