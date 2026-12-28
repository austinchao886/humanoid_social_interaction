"""Fixed-position heading schedules in the G1 world frame."""
import numpy as np


def heading_targets(times, schedule):
    keys = np.asarray(schedule, dtype=float)
    if keys.ndim != 2 or keys.shape[1] != 2 or len(keys) < 2:
        raise ValueError("Expected two or more [seconds, degrees] pairs")
    if not np.isfinite(keys).all() or keys[0, 0] != 0 or np.any(np.diff(keys[:, 0]) <= 0):
        raise ValueError("Heading times must increase from zero with finite angles")
    return np.interp(times, keys[:, 0], keys[:, 1])


def fixed_root_conditions(model, degrees):
    import torch
    from ardy.constraints import Root2DConstraintSet

    count = len(degrees)
    # G1 +X forward maps to ARDY +Z. Both yaw conventions are left-positive.
    angles = torch.as_tensor(np.deg2rad(degrees), dtype=torch.float32, device=model.device)
    root = Root2DConstraintSet(
        model.skeleton, torch.arange(count, device=model.device),
        torch.zeros(count, 2, device=model.device), global_root_heading=angles,
    )
    observed, mask = model.motion_rep.create_conditions_from_constraints(
        [root], count, to_normalize=True, device=model.device
    )
    return observed[None], mask[None]
