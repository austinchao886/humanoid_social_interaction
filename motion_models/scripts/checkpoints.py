"""Discover loadable G1 motion policies for the skills required by a caller."""
import argparse
import json
from pathlib import Path
import pickle
from common.scripts.workspace import WORKSPACE_ROOT as ROOT


def _checkpoint_files(root):
    return sorted((root / "motion_models/outputs").glob("*/checkpoint.pt"))


def checkpoint_revision(root=ROOT):
    """Fingerprint the available files so host clients can cache discovery."""
    revision = []
    for path in _checkpoint_files(root):
        stat = path.stat()
        revision.append((path, stat.st_mtime_ns, stat.st_size))
    return tuple(revision)


def list_compatible_checkpoints(required_skills, *, root=ROOT, scene=None):
    """Return workspace-relative paths accepted by the masked G1 inference policy."""
    from execution_backend.sim.scripts.g1_simulation import read_joint_layout
    from motion_models.scripts.masked_flow import LABELS
    from motion_models.scripts.masked_inference import MaskedReferencePolicy, model_skill
    from motion_models.scripts.standing_hands import HAND_SKILLS, INVITE, PRESENT, load_standing_policy

    skills = sorted(set(required_skills))
    if not skills or any(model_skill(skill) not in {*LABELS, *HAND_SKILLS, INVITE, PRESENT} for skill in skills):
        return []

    names, limits = read_joint_layout(root, scene)
    matches = []
    for path in _checkpoint_files(root):
        try:
            if set(skills).intersection((*HAND_SKILLS, INVITE, PRESENT)):
                policy = load_standing_policy(path, names, limits)
            else:
                policy = MaskedReferencePolicy(path, names, limits, first_skill=skills[0])
            if all(skill in policy.masks for skill in skills):
                matches.append(str(path.relative_to(root)))
        except (AttributeError, KeyError, ValueError, RuntimeError, OSError, EOFError,
                TypeError, IndexError, pickle.UnpicklingError):
            continue
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("skills", nargs="+")
    args = parser.parse_args()
    print(json.dumps(list_compatible_checkpoints(args.skills, scene=args.scene)))
