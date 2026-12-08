"""Verify native packets against measured episodes and publish the admitted dataset."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from data_collection.scripts.validation.validate_dataset import sha256_file
from data_collection.scripts.validation.validate_selection import validate


def source_recordings(data, parent, expected_digest):
    manifest = parent / "manifest.jsonl"
    if sha256_file(manifest) != expected_digest:
        raise ValueError("Parent selection differs from checkpoint")
    baseline = [json.loads(line) for line in manifest.read_text().splitlines()]
    right = next(r for r in baseline if r["episode_id"] == "pass-right-001")
    sources = [(data / right["metadata_path"], right["collection_id"], "pass_right", False)]
    for path in sorted((data / "data/processed/approach_visitor").glob("native_r1_*")):
        route = "pass_left" if "left" in path.name else "retreat_stop"
        sources.append((next((path / "episodes").glob("*.json")), path.name, route, True))
    return baseline, sources


def verify_recording(data, collection, raw, joint_names, encode, live):
    """Return the source row, aligned physics trace and measured pairing evidence."""
    path = data / "data/processed/approach_visitor" / collection
    row = json.loads((path / "manifest.jsonl").read_text())
    meta = json.loads((path / row["metadata_path"]).read_text())
    with np.load(path / row["trajectory_path"]) as z:
        core = dict(z)
    assert list(core["joint_names"]) == joint_names
    t = core["time_s"]
    x, y = encode(core, meta)
    with np.load(raw / "planner.npz") as z:
        native = dict(z)
    with np.load(raw / "physics.npz") as z:
        phy = dict(z)
    error, nearest = cKDTree(phy["joints"]).query(native["body_q_measured"], k=2)
    idx = nearest[:, 0]
    assert np.all(error[:, 0] < 2e-6) and np.all(error[:, 1] > 2e-6)
    assert np.all(np.diff(native["index"]) == 1) and np.all(np.diff(idx) > 0)
    np.testing.assert_allclose(phy["time_s"][idx] - phy["time_s"][idx[0]], t, rtol=0, atol=1e-10)
    np.testing.assert_allclose(y[:, :29], native["body_q_target"], rtol=0, atol=1e-6)
    d_obs = d_target = 0.0
    if live:
        with np.load(raw / "native_pairs.npz") as z:
            np.testing.assert_equal(z["physics_substep"], idx)
            np.testing.assert_equal(z["native_index"], native["index"])
            np.testing.assert_allclose(z["physics_time_s"], phy["time_s"][idx], rtol=0, atol=1e-10)
            d_obs = float(abs(x - z["observation86"]).max())
            d_target = float(abs(y - z["target32"]).max())
            np.testing.assert_allclose(x, z["observation86"], rtol=0, atol=1e-5)
            np.testing.assert_allclose(y, z["target32"], rtol=0, atol=1e-6)
    original_pairs = None
    if not live:
        original_pairs = dict(
            physics_time_s=phy["time_s"][idx], physics_substep=idx,
            native_index=native["index"], observation86=x, target32=y,
        )
    behavior = meta["provenance"]["parameters"]["behavior"]
    if not behavior["behavior_passed"] or behavior["contact_samples"]:
        raise ValueError(f"Unqualified recording: {collection}")
    evidence = dict(
        frames=len(t), dimensions=list(x.shape), target_dimensions=list(y.shape),
        raw=raw.name, live=live, max_joint_match_rad=float(error[:, 0].max()),
        max_abs_obs_difference=d_obs, max_abs_target_difference=d_target,
        metrics=behavior,
    )
    row.update(
        collection_id=collection,
        group_id=meta["group_id"],
        split="train",
        skill_ids=["approach_visitor"],
    )
    for key in ("trajectory_path", "metadata_path"):
        row[key] = (path / row[key]).relative_to(data).as_posix()
    return row, phy, evidence, original_pairs


def admitted(route, first_step, behavior):
    if route == "pass_left":
        return first_step["passed"]
    if route == "retreat_stop":
        return behavior["checks"]["settled"]
    return True


def publish_selection(data, parent, select, candidates, baseline):
    rows = []
    admitted_routes = set()
    original = next(row for row in baseline if row["episode_id"] == "pass-right-001")
    for route, row, evidence in candidates:
        if not evidence["live"]:
            if row != original:
                raise ValueError("Original right-side demonstration differs from baseline")
            row = original  # Retain the published manifest's field order.
        if admitted(route, evidence["first_step"], evidence["metrics"]):
            rows.append(row)
            admitted_routes.add(route)
    if not {"pass_left", "retreat_stop"}.issubset(admitted_routes):
        raise ValueError("Both left-step and retreat-stop demonstrations are required")
    rows = rows + [row for row in baseline if row["split"] == "val"]
    spec = json.loads((parent / "dataset.json").read_text())
    spec.update(
        dataset_id=select.name,
        episode_count=len(rows),
        collection_contracts={},
        approach_source_manifests={},
    )
    for row in rows:
        path = Path(row["metadata_path"]).parent.parent
        spec["collection_contracts"][str(path)] = json.loads(
            (data / path / "collection.json").read_text()
        )["contract"]
        spec["approach_source_manifests"][str(path)] = sha256_file(data / path / "manifest.jsonl")
    select.mkdir(exist_ok=True)

    def keep_exact(name, content):
        path = select / name
        if path.exists():
            if path.read_bytes() != content.encode():
                raise ValueError(f"Selection differs from the recorded version: {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)

    keep_exact("manifest.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    keep_exact("dataset.json", json.dumps(spec, indent=2) + "\n")
    report = validate(select, data, training=True)
    assert report["status"] == "passed", report
    keep_exact("validation.json", json.dumps(report, indent=2) + "\n")
    return rows, report


if __name__ == "__main__":
    raise SystemExit("For the complete verification run python -m evaluation.scripts.prepare_native_round1")
