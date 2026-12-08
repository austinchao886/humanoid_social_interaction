"""Verify paired native data and derive the one-candidate range-fit selection."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from data_collection.scripts.validation.validate_dataset import (
    DEFAULT_CONTRACT,
    sha256_file,
    validate,
)
from data_collection.scripts.validation.validate_selection import (
    validate as validate_selection,
)


def check_episode(collection, root, encode_episode):
    assert (
        validate(
            collection, DEFAULT_CONTRACT, root / "data/skills.json", for_training=True
        )["status"]
        == "passed"
    )
    row = json.loads((collection / "manifest.jsonl").read_text())
    meta = json.loads((collection / row["metadata_path"]).read_text())
    params = meta["provenance"]["parameters"]
    raw = Path(meta["provenance"]["sources"][0]["uri"]).parent
    for src in meta["provenance"]["sources"]:
        assert sha256_file(Path(src["uri"])) == src["sha256"]
    behavior = json.loads((raw / "range_metrics.json").read_text())
    assert behavior["behavior_passed"]
    first = params["behavior"].get("first_teacher_frame", 0)
    bounds = params["native_index_bounds"]
    with (raw / "controller/motion_name.csv").open() as stream:
        mode = {int(r["index"]): r["motion_name"] for r in csv.DictReader(stream)}
    with np.load(raw / "native_pairs.npz") as native, np.load(
        collection / row["trajectory_path"]
    ) as episode:
        sel = (native["native_index"] >= bounds[0]) & (
            native["native_index"] <= bounds[1]
        )
        ids = native["native_index"][sel]
        np.testing.assert_array_equal(ids, np.arange(bounds[0], bounds[1] + 1))
        assert all(mode[i] == "planner_motion" for i in ids[first:])
        if first:
            assert sum(mode[i] == "streamed" for i in ids[:first]) >= 24
        t = episode["time_s"]
        nt = native["physics_time_s"][sel]
        np.testing.assert_allclose(nt - nt[0], t, rtol=0, atol=1e-8)
        xy = episode["measured_root_position_m"]
        vp = episode["visitor_position_xy_m"][:, 0]
        obs, target = encode_episode(episode, meta)
        # A cropped moving sequence starts with no previous visitor position. All later velocities have measured history.
        begin = 1 if first else 0
        np.testing.assert_allclose(
            obs[begin:], native["observation86"][sel][begin:], rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(target, native["target32"][sel], rtol=0, atol=1e-6)
        gap = np.linalg.norm(vp - xy[:, :2], axis=1)
        with np.load(raw / "physics.npz") as physics:
            torso = physics["torso_yaw"][native["physics_substep"][sel]]
        off = vp - xy[:, :2]
        angle = np.arctan2(off[:, 1], off[:, 0]) - torso
        aligned = np.abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))) <= 15
        earlier = np.column_stack([np.interp(t - 0.4, t, xy[:, i]) for i in range(2)])
        slow = np.linalg.norm(xy[:, :2] - earlier, axis=1) / 0.4 <= 0.06
        # Keep the whole approach and two seconds of the final stationary suffix.
        outside = np.flatnonzero((gap < 0.8) | (gap > 1) | ~aligned | ~slow)
        start = min(len(t) - 1, max(first, int(outside[-1] + 1) if len(outside) else 0))
        end = min(float(t[-1]), float(t[start] + 2.2))
        record = dict(
            collection=collection.name,
            raw=raw.name,
            first_teacher_frame=first,
            frames=len(t),
            max_obs_error=float(
                abs(obs[begin:] - native["observation86"][sel][begin:]).max()
            ),
            max_target_error=float(abs(target - native["target32"][sel]).max()),
            label_end_s=end,
            **behavior,
        )
        if first:
            event = json.loads((raw / "intervention.json").read_text())
            assert (
                1.2 <= event["request_gap_m"] <= 2.4
                and abs(event["pre_speed_m_s"]) <= 0.03500001
            )
            record.update(
                handoff_m=event["request_gap_m"],
                request_s=event["request_s"],
                pre_speed_m_s=event["pre_speed_m_s"],
            )
    for key in ("trajectory_path", "metadata_path"):
        row[key] = str(collection.relative_to(root) / row[key])
    row.update(
        group_id=meta["group_id"],
        collection_id=collection.name,
        skill_ids=["approach_visitor"],
        split="train",
    )
    return row, record


def build_selection(name, routes, test_distances, parent_digest, encode_episode):
    """Select, validate and publish the new Data Collection dataset."""
    if not name.isidentifier():
        raise ValueError("Use a simple new dataset name")
    root = Path("data_collection")
    if (root / "data/datasets" / name).exists():
        raise FileExistsError(name)
    parent = root / "data/datasets/approach_terminal_v1"
    assert (
        sha256_file(parent / "manifest.jsonl")
        == parent_digest
    )
    rows = [json.loads(x) for x in (parent / "manifest.jsonl").read_text().splitlines()]
    spec = json.loads((parent / "dataset.json").read_text())
    records = []
    for route in routes:
        parent_dir = root / "data/processed/approach_visitor"
        options = [parent_dir / route, *sorted(parent_dir.glob(route + "_r[0-9]*"))]
        for p in options:
            if (p / "collection.json").is_file():
                row, rec = check_episode(p, root, encode_episode)
                if rec["min_m"] >= 0.8:
                    break
        else:
            continue
        assert not any(
            abs(rec["initial_m"] - x) < 0.01 for x in test_distances
        )
        records.append(rec)
        rows.append(row)
        spec["collection_contracts"][str(p.relative_to(root))] = json.loads(
            (p / "collection.json").read_text()
        )["contract"]
    full = {x["collection"] for x in records if not x["first_teacher_frame"]}
    if len(full) != 6 or not any(r["first_teacher_frame"] for r in records):
        raise ValueError(
            f"Need near, middle and far full trajectories of both types plus a real stall correction: {full}"
        )
    dest = parent.parent / name
    spec.update(dataset_id=name, episode_count=len(rows))
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        (stage / "dataset.json").write_text(json.dumps(spec, indent=2) + "\n")
        (stage / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        report = validate_selection(stage, root, True)
        if report["status"] != "passed":
            raise ValueError(report)
        stage.rename(dest)
    return records, report
