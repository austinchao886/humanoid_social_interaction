"""Score actual wrist movement at the four command changes in the greeting sequence."""

import argparse
from pathlib import Path

import numpy as np

from common.scripts.json_files import read_json, write_json
from evaluation.scripts.inspect_trial import wave_scores


def rise_latency(times, height, neutral_height):
    """First 100 ms of continuous wrist rise at least 5 cm above its prior hold."""
    if len(times) < 5:
        return None
    raised = height >= neutral_height + .05
    held = np.convolve(raised.astype(int), np.ones(5, dtype=int), mode="valid")
    starts = np.flatnonzero(held == 5)
    return float(times[starts[0]] - times[0]) if len(starts) else None


def score(out):
    settings = read_json(out / "trial.json")["settings"]
    with np.load(out / "synchronized.npz", allow_pickle=False) as capture, np.load(
            out / "executed_trajectory.npz", allow_pickle=False) as motion:
        t = capture["time_s"]
        active = capture["skill"]
        expected = np.asarray([next(s["skill"] for s in reversed(settings["skills"]) if sec >= s["time_s"])
                               for sec in t])
        if not np.array_equal(active, expected) or not np.array_equal(active, motion["accepted_skill"]):
            raise ValueError("Capture and scheduled/accepted intention differ")
        wrist = motion["right_wrist_xyz_torso_m"]
        height = motion["right_wrist_height_above_shoulder_m"]
        dt = 1 / 50
        speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1) / dt
        switches = []
        for entry in settings["skills"][1:]:
            i = int(round(entry["time_s"] / dt))
            around = speed[i-6:i+5]
            switches.append(dict(to=entry["skill"], time_s=entry["time_s"],
                                 right_wrist_speed_before_m_s=float(speed[i-2]),
                                 right_wrist_speed_after_m_s=float(speed[i]),
                                 peak_right_wrist_speed_within_100ms_m_s=float(around.max()),
                                 max_command_joint_change_rad=float(np.abs(capture["target32"][i, :29] -
                                                                          capture["target32"][i-1, :29]).max())))
        wrist_centers = []
        boundaries = [round(s["time_s"] / dt) for s in settings["skills"]] + [len(t)]
        for start, end in zip(boundaries, boundaries[1:]):
            wrist_centers.append(wrist[max(start, end-25):end].mean(axis=0))
        wave = active == "wave_greet"
        neutral = np.asarray(wrist_centers[0])
        offer = active == "offer_handshake"
        result = dict(wave_rise_latency_s=rise_latency(t[wave], wrist[wave, 2], neutral[2]),
                      reach_dip_below_hold_m=max(0., float(wrist_centers[2][2] - wrist[offer, 2].min())),
                      samples=len(t), duration_s=len(t) * dt, contact_ticks=int(capture["visitor_contact"].sum()),
                      switches=switches, wave=wave_scores(t[wave], wrist[wave, 1], height[wave]),
                      offer_forward_from_neutral_m=float(wrist_centers[2][0] - neutral[0]),
                      retract_backward_m=float(wrist_centers[2][0] - wrist_centers[3][0]),
                      final_wrist_offset_from_initial_neutral_m=float(np.linalg.norm(wrist_centers[-1] - neutral)),
                      per_segment_final_half_second_right_wrist_torso_xyz_m=np.asarray(wrist_centers).tolist())
    write_json(out / "handshake_scores.json", result, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    score(parser.parse_args().trial)
