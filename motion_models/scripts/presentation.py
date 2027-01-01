"""Fixed cue schedule and 158-input encoding shared by fitting and online planning."""
import numpy as np

PRESENT = "present_exhibit"
CUES = ((0., "rest"), (1.2, "present"), (4.6, "explain"), (8., "rest"),
        (9.25, "point"), (12.6, "explain"), (14.56, "rest"))
DURATION = 16.


def schedule(elapsed):
    """Return cue index, local phase, total phase and duration for each lookahead."""
    t = np.clip(np.atleast_1d(elapsed), 0., DURATION)
    edges = np.array([start for start, _ in CUES] + [DURATION])
    index = np.searchsorted(edges[1:-1], t, side="right")
    length = np.diff(edges)[index]
    return np.column_stack((index, (t - edges[index]) / length, t / DURATION, length))


def presentation_input(x, mean, scale):
    """Use the standing normalization only for fields shared with the prior."""
    inputs = (x - mean) / scale
    inputs[:, 4:8] = (x[:, 4:8] - [3, .5, .5, 2.4]) * [1, 5, 4, 1]
    # Current and entry states have little variation in the stationary demonstrations.
    inputs[:, 8:156] = .02 * np.clip(inputs[:, 8:156], -6., 6.)
    inputs[:, 156:] = 0.
    return inputs
