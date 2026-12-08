"""Coordinate verification of the native-round recordings and save evaluation evidence."""

from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from data_collection.scripts.verify_native_round1 import publish_selection, source_recordings, verify_recording
from evaluation.scripts.first_step import first_step
from motion_models.scripts.native_round1_fit import approach_mask, paired_targets, write_fit_inputs
from common.scripts.config import read_yaml_config


def main():
    data = Path("data_collection")
    output = Path("evaluation/outputs/approach_native_round1")
    parent = data / "data/datasets/approach_yield_fit_v1"
    selection = data / "data/datasets/approach_native_round1"
    state = torch.load("motion_models/outputs/approach_yield_fit_v1_step2400/fixed_step.pt",
                       map_location="cpu", weights_only=True)
    mask = approach_mask(state)
    encode = partial(paired_targets, state, mask)
    settings = read_yaml_config(Path("evaluation/config/config.yaml"))
    baseline, sources = source_recordings(data, parent, state["masked_policy"]["dataset_sha256"])
    records = {}
    candidates = []
    for meta, name, route, live in sources:
        raw = Path(json.loads(meta.read_text())["provenance"]["sources"][0]["uri"]).parent
        row, physics, evidence, original = verify_recording(data, name, raw, state["joint_names"], encode, live)
        measured_step = first_step(physics, route, settings["first_step"], settings["scene"])
        evidence["first_step"] = measured_step
        records[name] = evidence
        if original is not None:
            np.savez_compressed(output / "right_original_pairs.npz", **original)
        candidates.append((route, row, evidence))
    (output / "alignment.json").write_text(json.dumps(records, indent=2) + "\n")
    rows, report = publish_selection(data, parent, selection, candidates, baseline)
    write_fit_inputs(state, mask, selection, rows, output)
    print(report)


if __name__ == "__main__":
    main()
