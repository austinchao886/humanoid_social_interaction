"""Compare measured travel along the visitor course at the visitor's motion onset and stop."""

import argparse
import json
from pathlib import Path

import numpy as np


def first_sustained(time, mask, dwell):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if time[end - 1] - time[start] >= dwell - 1e-8:
            return float(time[start])
    return None


def retreat_timing(trace, walk_start, walk_end):
    time = trace["time_s"]
    robot = trace["qpos"][:, :2]
    visitor = trace["visitor_xy_yaw"][:, :2]
    if not walk_start < walk_end:
        raise ValueError("Visitor motion must have positive duration")
    if len(time) < 2 or time[0] > walk_start or time[-1] < walk_end + 1 or np.any(np.diff(time) <= 0):
        raise ValueError("The trace must span visitor motion and stopping")
    course = visitor[-1] - visitor[0]
    if np.linalg.norm(course) < 0.01:
        raise ValueError("Visitor course must be measurable")
    course /= np.linalg.norm(course)
    backward = robot @ course
    backward -= np.interp(walk_start, time, backward)
    visitor_along = visitor @ course
    gap = np.linalg.norm(visitor - robot, axis=1)

    # Centered 0.40 s difference reduces gait oscillation without a filter delay.
    left = np.maximum(time[0], time - 0.20)
    right = np.minimum(time[-1], time + 0.20)

    def speed(position):
        return (np.interp(right, time, position) - np.interp(left, time, position)) / (right - left)

    robot_speed = speed(backward)
    onset = first_sustained(time, (time >= walk_start) & (backward >= 0.03), 0.20)
    last_active = np.flatnonzero((time >= walk_start) & (np.abs(robot_speed) > 0.04))
    quiet = None
    if onset is not None and len(last_active) and last_active[-1] + 1 < len(time):
        candidate = time[last_active[-1] + 1]
        if candidate > onset and time[-1] - candidate >= 0.60:
            quiet = float(candidate)
    middle = (walk_start + walk_end) / 2
    mid, end = np.interp([middle, walk_end], time, backward)
    visitor_mid, visitor_start, visitor_end = np.interp(
        [middle, walk_start, walk_end], time, visitor_along
    )
    summary = dict(
        onset_3cm_s=onset,
        terminal_quiet_s=quiet,
        early_avg_back_m_s=float(mid / (middle - walk_start)),
        late_avg_back_m_s=float((end - mid) / (walk_end - middle)),
        early_visitor_m_s=float((visitor_mid - visitor_start) / (middle - walk_start)),
        late_visitor_m_s=float((visitor_end - visitor_mid) / (walk_end - middle)),
        displacement_at_visitor_stop_m=float(end),
        distance_at_visitor_stop_m=float(np.interp(walk_end, time, gap)),
        final_gap_m=float(gap[-1]),
    )
    series = np.column_stack((time, gap, robot_speed, speed(visitor_along), backward))
    return summary, series


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--walk-start", type=float, required=True)
    parser.add_argument("--walk-end", type=float, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as recording:
        summary, series = retreat_timing(recording, args.walk_start, args.walk_end)
    if args.csv:
        np.savetxt(
            args.csv,
            series,
            delimiter=",",
            comments="",
            header="time_s,gap_m,retreat_m_s,visitor_approach_m_s,retreat_m",
        )
    print(json.dumps(summary, indent=2))
