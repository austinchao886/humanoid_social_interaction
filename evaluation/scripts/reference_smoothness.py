"""Compare angle oscillation in a common contact-free interval at 50 Hz."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt


def band_rms(t, joints, grid):
    if t[0] > grid[0] or t[-1] < grid[-1]:
        raise ValueError("Signal does not cover the requested interval")
    indices = np.flatnonzero((t >= grid[0] - 0.05) & (t <= grid[-1] + 0.05))
    if len(indices) < 2 or np.diff(t[indices]).max() > 0.05:
        raise ValueError("Motion telemetry gap inside analysis interval")
    angles = np.stack(
        [np.interp(grid, t[indices], series[indices]) for series in joints.T], axis=-1
    )
    result = {}
    for name, band in [("gait_band_deg", (1.0, 5.0)), ("fast_band_deg", (6.0, 18.0))]:
        sos = butter(3, band, fs=50.0, btype="bandpass", output="sos")
        oscillation = sosfiltfilt(sos, angles, axis=0)[10:-10]
        result[name] = float(np.degrees(np.sqrt(np.mean(oscillation**2))))
    return result


def measure(bundle, start, end):
    if end - start < 1.4:
        raise ValueError("Need at least 1.4 seconds inside a single comparison phase")
    grid = np.arange(start, end, 0.02)
    if "native_time_s" in bundle:
        t = bundle["native_time_s"]
        if np.any(np.diff(t) <= 0):
            raise ValueError("Native timestamps must increase")
        names = bundle["names"]
        requested = bundle["tick_reference"]
        streams = {
            "policy_or_replay": (np.arange(len(requested)) / 50.0, requested),
            "tracker_reference": (t, bundle["native_reference"]),
            "measured": (t, bundle["native_measured"]),
        }
    else:
        t = bundle["time_s"]
        names = bundle["joint_names"]
        streams = {
            "tracker_reference": (t, bundle["reference_joint_pos_rad"]),
            "measured": (t, bundle["measured_joint_pos_rad"]),
        }
    groups = {
        "legs": [
            i for i, n in enumerate(names) if any(k in n for k in ("hip_", "knee_", "ankle_"))
        ],
        "arms": [
            i for i, n in enumerate(names) if any(k in n for k in ("shoulder_", "elbow_", "wrist_"))
        ],
    }
    report = {}
    for group, indices in groups.items():
        if not indices:
            raise ValueError(f"Missing joints for {group}")
        report[group] = {
            key: band_rms(ts, angles[:, indices], grid) for key, (ts, angles) in streams.items()
        }
        if "revision_ticks" in bundle:
            rt = bundle["revision_ticks"] / 50.0
            use = (rt >= start) & (rt < end)
            if use.any():
                delta = bundle["revision_rad"][use][:, indices]
                report[group]["overlap_revision_rms_deg"] = float(
                    np.degrees(np.sqrt(np.mean(delta**2)))
                )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    args = parser.parse_args()
    with np.load(args.recording) as data:
        print(json.dumps(measure(data, args.start, args.end)))
