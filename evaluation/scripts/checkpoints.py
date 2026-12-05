"""Identify checkpoints that the masked two-skill runner can load in its SONIC environment."""
import json
import pickle
from pathlib import Path

import mujoco
from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER

from motion_models.scripts.masked_inference import MaskedReferencePolicy


def choices(root):
    scene = root / "execution_backend/sim/scenes/g1_visitor.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    ids = sorted(model.joint(name).id for name in G1_ISAACLab_ORDER)
    names = [model.joint(i).name for i in ids]
    result = []
    for checkpoint in sorted((root / "motion_models/outputs").glob("*/checkpoint.pt")):
        try:
            policy = MaskedReferencePolicy(checkpoint, names, model.jnt_range[ids])
            compatible = all(policy.masks.get(skill) == ["visitor_bearing"] for skill in ("wave_greet", "beckon"))
        except (KeyError, ValueError, RuntimeError, OSError, EOFError, TypeError, IndexError, pickle.UnpicklingError):
            compatible = False
        result.append(dict(path=str(checkpoint.relative_to(root)), compatible=compatible))
    return result


if __name__ == "__main__":
    print(json.dumps(choices(Path.cwd())))
