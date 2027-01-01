"""Score measured handoffs from a model-only standing trial."""

import argparse
from pathlib import Path

import numpy as np

from common.scripts.json_files import read_json, write_json
from evaluation.scripts.inspect_trial import beckon_scores, wave_scores
from evaluation.scripts.scenarios import GESTURES, WAVE_SKILLS
from evaluation.scripts.score_handshake import rise_latency


def score(folder):
    config = read_json(folder / "trial.json")["settings"]
    if not config.get("standing_hand_policy") or "handshake_demo" in config:
        raise ValueError("Expected a model-only standing trial")
    with np.load(folder / "synchronized.npz", allow_pickle=False) as a, np.load(
        folder / "executed_trajectory.npz", allow_pickle=False
    ) as b:
        t = a["time_s"]
        skill = a["skill"]
        expected = [next(s["skill"] for s in reversed(config["skills"]) if sec >= s["time_s"]) for sec in t]
        if not np.array_equal(skill, expected) or not np.array_equal(skill, b["accepted_skill"]):
            raise ValueError("Command timeline and accepted skills differ")
        wrists = np.stack([b[key + "_wrist_xyz_torso_m"] for key in ("right", "left")], axis=1)
        v = np.diff(wrists, axis=0) / 0.02
        target_change = np.max(np.abs(np.diff(a["target32"][:, :29], axis=0)), axis=1)
        measured_change = np.max(np.abs(np.diff(a["response32"][:, :29], axis=0)), axis=1)
        start = np.r_[0, np.flatnonzero(skill[1:] != skill[:-1]) + 1]
        end = np.r_[start[1:], len(t)]
        baseline = slice(max(0, end[0] - 25), end[0]) if skill[0] == "wait_neutral" else slice(0, 1)
        neutral = wrists[baseline].mean(axis=0)
        joint_pos = a["response32"][:, :29]
        neutral_q = joint_pos[baseline].mean(axis=0)
        visitor = b["visitor_xy_yaw"]
        visitor_delta = visitor[:, :2] - b["qpos"][:, :2]
        facing_error = np.arctan2(visitor_delta[:, 1], visitor_delta[:, 0]) - b["torso_yaw"]
        facing_error = np.rad2deg(np.abs(np.arctan2(np.sin(facing_error), np.cos(facing_error))))
        per_segment = []
        torso_yaw = b["torso_yaw"]
        standing_entry = None
        for i, j in zip(start, end):
            tail = wrists[max(i, j - 25) : j]
            center = tail.mean(axis=0)
            segment = dict(
                skill=str(skill[i]),
                duration_s=round((j - i) * 0.02, 3),
                visitor_distance_at_entry_m=float(np.linalg.norm(visitor_delta[i])),
                visitor_world_yaw_at_entry_deg=float(np.rad2deg(visitor[i, 2])),
                torso_facing_error_at_entry_deg=float(facing_error[i]),
                right_forward_m=float(center[0, 0] - neutral[0, 0]),
                right_neutral_error_m=float(np.linalg.norm(center[0] - neutral[0])),
                left_neutral_error_m=float(np.linalg.norm(center[1] - neutral[1])),
                right_hold_spread_m=float(np.max(np.linalg.norm(tail[:, 0] - center[0], axis=1))),
            )
            if skill[i] in ("wait_neutral", "offer_handshake", "retract_hand"):
                if standing_entry is None:
                    standing_entry = i
                delta = torso_yaw[i:j] - torso_yaw[standing_entry]
                drift = np.abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))
                segment.update(
                    standing_entry_s=float(t[standing_entry]),
                    torso_yaw_at_standing_entry_deg=float(np.degrees(torso_yaw[standing_entry])),
                    peak_torso_drift_deg=float(drift.max()),
                    final_half_second_mean_torso_drift_deg=float(drift[-25:].mean()),
                )
            else:
                standing_entry = None
            if i:
                window = slice(max(0, i - 6), min(len(v), i + 10))
                # Include the delayed response during the first 1.3 s after the request.
                response = slice(i - 1, min(i + 64, j - 1))
                segment.update(
                    previous_skill=str(skill[i - 1]),
                    peak_target_step_first_1p3s_rad=float(target_change[response].max()),
                    peak_right_wrist_speed_first_1p3s_m_s=float(np.linalg.norm(v[response, 0], axis=1).max()),
                    switch_s=round(i * 0.02, 3),
                    command_step_at_switch_rad=float(target_change[i - 1]),
                    max_command_step_around_switch_rad=float(target_change[window].max()),
                    max_measured_step_around_switch_rad=float(measured_change[window].max()),
                    max_right_wrist_speed_around_switch_m_s=float(np.linalg.norm(v[window, 0], axis=1).max()),
                    right_wrist_velocity_change_at_switch_m_s=float(
                        np.linalg.norm(v[min(i, len(v) - 1), 0] - v[i - 1, 0])
                    ),
                )
            if i and skill[i] == "offer_handshake" and skill[i - 1] in GESTURES:
                lower_height = min(wrists[i - 1, 0, 2], center[0, 2])
                segment["right_dip_below_entry_and_hold_m"] = max(0.0, float(lower_height - wrists[i:j, 0, 2].min()))
                segment["right_dip_below_offer_m"] = max(0.0, float(center[0, 2] - wrists[i:j, 0, 2].min()))
            if i and skill[i] == "retract_hand":
                segment["right_forward_at_switch_m"] = float(wrists[i - 1, 0, 0] - neutral[0, 0])
                segment["peak_forward_after_switch_m"] = float(wrists[i:j, 0, 0].max() - neutral[0, 0])
                old_center = wrists[max(0, i - 25) : i, 0].mean(axis=0)
                segment["right_retraction_m"] = float(old_center[0] - center[0, 0])
            if skill[i] == "wait_neutral":
                entry_delta = torso_yaw[i:j] - torso_yaw[i]
                segment["peak_neutral_heading_drift_deg"] = float(
                    np.abs(np.degrees(np.arctan2(np.sin(entry_delta), np.cos(entry_delta)))).max()
                )
                difference = joint_pos[max(i, j - 25) : j] - neutral_q
                segment["whole_body_neutral_rms_rad"] = float(np.sqrt(np.mean(difference**2)))
                segment["max_final_mean_joint_offset_rad"] = float(np.abs(difference.mean(axis=0)).max())
            if i and skill[i] == "wait_neutral":
                errors = np.linalg.norm(wrists[i:j] - neutral, axis=2).max(axis=1)
                outside = np.flatnonzero(errors > 0.03)
                settle = 0 if len(outside) == 0 else outside[-1] + 1
                segment["both_wrists_settled_within_3cm_s"] = (
                    float(settle * 0.02) if j - i - settle >= 15 else None
                )
            if skill[i] in WAVE_SKILLS and j - i > 60:
                segment["peak_facing_error_deg"] = float(facing_error[i:j].max())
                segment["mean_facing_error_deg"] = float(facing_error[i:j].mean())
                segment["rise_latency_s"] = rise_latency(t[i:j], wrists[i:j, 0, 2], neutral[0, 2])
                segment["wave"] = wave_scores(
                    t[i:j], wrists[i:j, 0, 1], b["right_wrist_height_above_shoulder_m"][i:j]
                )
            if skill[i] == "beckon" and j - i >= 55:
                first = i + 52
                segment["beckon"] = beckon_scores(t[first:j], wrists[first:j, 1, 0], wrists[first:j, 0, 0])
            per_segment.append(segment)
        result = dict(
            samples=len(t),
            neutral_baseline=(
                "initial_neutral_hold" if skill[0] == "wait_neutral" else "initial_measured_pose"
            ),
            visitor_contact_ticks=int(a["visitor_contact"].sum()),
            both_feet_supported_fraction=float(b["both_feet_supported"].mean()),
            max_pelvis_displacement_m=float(
                np.linalg.norm(b["qpos"][:, :2] - b["qpos"][0, :2], axis=1).max()
            ),
            segments=per_segment,
        )
    write_json(folder / "handshake_scores.json", result, indent=2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", type=Path)
    print(score(p.parse_args().trial))
