"""Coordinate range-fit preparation and record the admission evidence."""

from functools import partial
import json
from pathlib import Path
import sys

import torch

from data_collection.scripts.select_range_fit import build_selection
from data_collection.scripts.validation.validate_dataset import sha256_file
from motion_models.scripts.range_fit_config import new_config_path, paired_targets, write_training_config
from common.scripts.config import read_yaml_config


def prepare(bundle, name):
    config_path = new_config_path(name)
    checkpoint = Path("motion_models/outputs/approach_terminal_v1/final.pt")
    design = json.loads((bundle / "design.json").read_text())
    if sha256_file(checkpoint) != design["checkpoint_sha256"]:
        raise ValueError("Unexpected parent checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    records, report = build_selection(
        name, read_yaml_config(bundle / "routes.yaml"),
        design["test_distances_m"], state["masked_policy"]["dataset_sha256"],
        partial(paired_targets, state),
    )
    write_training_config(config_path, records)
    (bundle / "admission.json").write_text(json.dumps(dict(records=records, validation=report), indent=2) + "\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
