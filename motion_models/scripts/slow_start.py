"""Train-only perturbation of early walking histories around the demonstrated initial stance."""

import numpy as np


def slow_start_windows(histories, targets, conditions, times, initial, settings):
    start, stop = settings["interval_s"]
    scales = settings["motion_scales"]
    if not 0 <= start < stop or not scales or any(not 0 < scale < 1 for scale in scales):
        raise ValueError(
            "Expected a positive time interval and scales strictly between zero and one"
        )
    selected = (times >= start) & (times < stop)
    if not np.any(selected):
        raise ValueError("The startup interval contains no training windows")
    robot = slice(0, 67)
    variants = [histories]
    for scale in scales:
        slower = histories[selected].copy()
        slower[..., robot] = initial[robot] + scale * (slower[..., robot] - initial[robot])
        variants.append(slower)
    indices = np.tile(np.flatnonzero(selected), len(scales))
    return (
        np.concatenate(variants),
        np.concatenate((targets, targets[indices])),
        np.concatenate((conditions, conditions[indices])),
    )
