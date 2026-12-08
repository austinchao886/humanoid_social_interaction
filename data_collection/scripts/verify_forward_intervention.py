"""Verify the native mode boundary and synchronized measurement/target pairs of a forward takeover."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from data_collection.scripts.validation.validate_dataset import (
    DEFAULT_CONTRACT,
    validate,
    sha256_file,
)
from motion_models.scripts.masked_flow import (
    conditioning_at,
    episode_observations,
    pelvis_angles,
    schedule_for,
)


def verify(collection, root, checkpoint):
    assert (
        validate(collection, DEFAULT_CONTRACT, root / "data/skills.json", for_training=True)[
            "status"
        ]
        == "passed"
    )
    row = json.loads((collection / "manifest.jsonl").read_text())
    meta = json.loads((collection / row["metadata_path"]).read_text())
    params = meta["provenance"]["parameters"]
    behavior = params["behavior"]
    assert behavior["behavior_passed"] and behavior["contact_samples"] == 0
    assert params["scenario"]["takeover"]["checkpoint_sha256"] == sha256_file(checkpoint)
    raw = Path(meta["provenance"]["sources"][0]["uri"]).parent
    for source in meta["provenance"]["sources"]:
        assert sha256_file(Path(source["uri"])) == source["sha256"]
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    with np.load(raw / "native_pairs.npz") as pairs, np.load(
        collection / row["trajectory_path"]
    ) as episode:
        t = episode["time_s"]
        bounds = params["native_index_bounds"]
        indices = (pairs["native_index"] >= bounds[0]) & (pairs["native_index"] <= bounds[1])
        ids = pairs["native_index"][indices]
        native_t = pairs["physics_time_s"][indices]
        np.testing.assert_array_equal(np.diff(ids), 1)
        np.testing.assert_allclose(native_t - native_t[0], t, rtol=0, atol=1e-9)
        with (raw / "controller/motion_name.csv").open() as stream:
            modes = {int(r["index"]): r["motion_name"] for r in csv.DictReader(stream)}
        first = behavior["first_teacher_frame"]
        assert all(modes[int(i)] == "planner_motion" for i in ids[first:])
        assert sum(modes[int(i)] == "streamed" for i in ids[:first]) >= 24
        assert episode["joint_names"].tolist() == state["joint_names"]
        robot = np.column_stack(
            (episode["measured_root_position_m"], episode["measured_root_quat_wxyz"])
        )
        velocity = np.column_stack(
            (episode["measured_root_lin_vel_m_s"], episode["measured_root_ang_vel_rad_s"])
        )
        xy = episode["visitor_position_xy_m"][:, 0]
        np.testing.assert_allclose(xy, np.broadcast_to(xy[0], xy.shape), rtol=0, atol=1e-6)
        obs, _ = episode_observations(
            episode["measured_joint_pos_rad"],
            episode["measured_joint_vel_rad_s"],
            robot,
            velocity,
            xy,
            t,
            conditioning_at(t, schedule_for(meta["skill_schedule"])),
            state["mean_x"].numpy(),
            state["masked_policy"]["masks"],
        )
        target = np.column_stack(
            (episode["reference_joint_pos_rad"], pelvis_angles(episode["reference_root_quat_wxyz"]))
        )
        np.testing.assert_allclose(obs, pairs["observation86"][indices], rtol=0, atol=1e-5)
        np.testing.assert_allclose(target, pairs["target32"][indices], rtol=0, atol=1e-6)
        gap = np.linalg.norm(xy - robot[:, :2], axis=1)
        hit = np.flatnonzero((np.arange(len(t)) >= first) & (np.abs(gap - 0.9) <= 0.1))
        assert len(hit)
        record = dict(
            collection=collection.name,
            raw=raw.name,
            frames=len(t),
            first_band_episode_s=float(t[hit[0]]),
            max_joint_match_rad=params["max_joint_match_l2_rad"],
            max_observation_error=float(np.max(np.abs(obs - pairs["observation86"][indices]))),
            max_target_error=float(np.max(np.abs(target - pairs["target32"][indices]))),
            **behavior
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    _, report = verify(
        args.collection.resolve(), Path("data_collection").resolve(), args.checkpoint
    )
    print(json.dumps(report, indent=2))
