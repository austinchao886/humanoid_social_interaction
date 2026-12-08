"""Export measured horizontal distance and signed torso heading error at physics rate."""

import argparse
from pathlib import Path

import numpy as np


def tracking_series(trace):
    visitor = trace["visitor_xy_yaw"][:, :2]
    offset = visitor - trace["qpos"][:, :2]
    distance = np.linalg.norm(offset, axis=1)
    bearing = np.arctan2(offset[:, 1], offset[:, 0])
    error = np.angle(np.exp(1j * (bearing - trace["torso_yaw"])))
    return np.column_stack((trace["time_s"], distance, np.degrees(error), trace["contact"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as trajectory:
        np.savetxt(
            args.csv,
            tracking_series(trajectory),
            delimiter=",",
            comments="",
            header="time_s,distance_m,signed_facing_error_deg,visitor_contact",
        )
