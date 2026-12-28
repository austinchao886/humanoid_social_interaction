"""Score measured wrist movement and export synchronized plots for this two-skill trial."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from common.scripts.json_files import read_json, write_json
from evaluation.scripts.approach_scores import approach_scores
from evaluation.scripts.poster_visit import POSTER_SCENES
from evaluation.scripts.scenarios import GESTURES, WAVE_SKILLS
from evaluation.scripts.posture_metrics import posture_examples, switch_latencies


def peaks_in_window(times, signal, separation_s, prominence):
    interval = np.median(np.diff(times))
    peaks, _ = find_peaks(signal, distance=round(separation_s / interval), prominence=prominence)
    return peaks


def wave_scores(times, side, height):
    peaks = peaks_in_window(times, side, .55, .055)
    cycles = [np.ptp(side[a:b + 1]) for a, b in zip(peaks[:-1], peaks[1:])]
    intervals = np.diff(times[peaks])
    return dict(sweep_cm=float(100 * np.ptp(side)), complete_cycles=len(cycles),
                median_cycle_cm=float(100 * np.median(cycles)) if cycles else None,
                period_s=float(np.median(intervals)) if len(intervals) else None,
                peak_times_s=times[peaks].tolist(),
                raised_fraction=float(np.mean(height >= -.10)))


def beckon_scores(times, left_forward, right_forward):
    positions = np.stack([left_forward, right_forward])
    peaks = peaks_in_window(times, -positions.mean(axis=0), 1.05, .047)
    correlation = float(np.corrcoef(positions)[0, 1]) if min(positions.std(axis=1)) > 1e-8 else None
    return dict(
        left_sweep_cm=float(np.ptp(left_forward) * 100),
        right_sweep_cm=float(np.ptp(right_forward) * 100),
        correlation=correlation,
        complete_cycles=max(0, len(peaks) - 1),
        period_s=float(np.median(np.diff(times[peaks]))) if len(peaks) >= 2 else None,
    )


def inspect(folder, posture_reference=None):
    report = read_json(folder / "trial.json")
    schedule = report["settings"]["skills"]
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as data:
        t = data["time_s"]
        right = data["right_wrist_xyz_torso_m"]
        left = data["left_wrist_xyz_torso_m"]
        shoulder = data["right_wrist_height_above_shoulder_m"]
        visitor = data["visitor_xy_yaw"]
        edges = [entry["time_s"] for entry in schedule] + [report["settings"]["duration_s"]]
        scores = []
        for i, entry in enumerate(schedule):
            if entry["skill"] == "approach_visitor":
                start, end = edges[i:i + 2]
                result = approach_scores(folder, data, start, end, report.get("nominal_hz", 50),
                                         scene=report["settings"].get("scene"))
                scores.append(dict(skill=entry["skill"], window_s=[start, end], **result))
                continue
            if entry["skill"] not in GESTURES:
                raise ValueError(f"Unsupported scoring skill: {entry['skill']}")
            start = edges[i] + (5.0 if i == 0 else 1.04)
            area = (t >= start) & (t < edges[i + 1])
            if area.sum() < 2:
                scores.append(dict(skill=entry["skill"], window_s=[edges[i], edges[i + 1]],
                                   status="insufficient_samples"))
                continue
            if entry["skill"] in WAVE_SKILLS:
                result = wave_scores(t[area], right[area, 1], shoulder[area])
            else:
                result = beckon_scores(t[area], left[area, 0], right[area, 0])
            scores.append(dict(skill=entry["skill"], window_s=[start, edges[i + 1]], **result))

        yaw = np.degrees(np.unwrap(visitor[:, 2]))
        first_turn_window = None
        turn_metrics = {}
        settings = report["settings"]
        keyframes = settings["visitor"]["yaw_keyframes_deg"]
        first_wave_turn = (
            settings.get("mode") != "manual" and schedule[0]["skill"] in WAVE_SKILLS
            and "peak_times_s" in scores[0]
            and not report.get("fell", False)
            and any(start < edges[1] and angle != next_angle
                    for (start, angle), (_, next_angle) in zip(keyframes, keyframes[1:]))
        )
        if first_wave_turn:
            first_turn = np.flatnonzero((np.abs(np.diff(yaw)) > .01) & (t[:-1] < edges[1]))
            if not len(first_turn):
                raise ValueError("No measured visitor turn during the first wave")
            first, last = first_turn[0], first_turn[-1] + 1
            turn = (t >= t[first]) & (t <= t[last])
            away = (t >= t[last]) & (t < edges[1])
            wave_peaks = np.asarray(scores[0]["peak_times_s"])
            cross = (wave_peaks[:-1] <= t[last]) & (wave_peaks[1:] >= t[first])
            max_gap = float(np.diff(wave_peaks)[cross].max()) if np.any(cross) else None
            first_turn_window = t[[first, last]].tolist()
            turn_metrics = dict(visitor_turn_s=first_turn_window, yaw_deg=yaw[[first, last]].tolist(),
                                turn=wave_scores(t[turn], right[turn, 1], shoulder[turn]),
                                max_wave_peak_gap_across_turn_s=max_gap,
                                facing_away=wave_scores(t[away], right[away, 1], shoulder[away]))
        gesture_pair = any(a["skill"] != "approach_visitor" and b["skill"] != "approach_visitor"
                          for a, b in zip(schedule, schedule[1:]))
        only_gestures = all(s["skill"] != "approach_visitor" for s in schedule)
        single_visit = settings.get("scene") in POSTER_SCENES and len(schedule) == 1
        if single_visit or not (gesture_pair or only_gestures):
            midpoint = direction = accuracy = None
        elif posture_reference is None:
            midpoint, direction, accuracy = posture_examples()
        else:
            with np.load(posture_reference, allow_pickle=False) as reference:
                midpoint = reference["midpoint"]
                direction = reference["direction"]
                accuracy = json.loads(reference["accuracy"].item())
        events = [dict(time_s=s["time_s"], intent=s["skill"]) for s in schedule]
        timing = switch_latencies(data, midpoint, direction, events)
        result = dict(segments=scores, switches=timing, posture_validation_accuracy=accuracy,
                      **turn_metrics,
                      max_xy_drift_m=float(np.linalg.norm(visitor[:, :2]-visitor[0, :2], axis=1).max()),
                      sim_duration_s=report["settings"]["duration_s"], measured_samples=len(t),
                      root_height_range_m=[float(data["qpos"][:, 2].min()), float(data["qpos"][:, 2].max())])
        if single_visit:
            print("Gesture scores", scores)
        write_json(folder / "wrist_scores.json", result, indent=2)
        with (folder / "wrist_tracks.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", "skill", "visitor_x_m", "visitor_y_m", "visitor_yaw_deg",
                             "left_x_m", "left_y_m", "left_z_m", "right_x_m", "right_y_m", "right_z_m"])
            skills = data["accepted_skill"] if "accepted_skill" in data else data["requested_skill"]
            for i, sec in enumerate(t):
                writer.writerow([sec, skills[i], *visitor[i, :2], yaw[i], *left[i], *right[i]])

        fig, axes = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True, layout="constrained")
        fig.suptitle("G1 measured wrist trajectories  |  MuJoCo + SONIC", fontsize=15)
        axes[0].plot(t, 100 * right[:, 1], color="#007b86", label="Right wrist")
        axes[0].set_ylabel("Sideways (cm)")
        axes[1].plot(t, 100 * left[:, 0], color="#bd5629", label="Left wrist")
        axes[1].plot(t, 100 * right[:, 0], color="#007b86", label="Right wrist", alpha=.87)
        axes[1].set_ylabel("Forward (cm)")
        axes[2].plot(t, yaw, color="#594483", label="Visitor heading")
        axes[2].set_ylabel("World yaw (deg)")
        axes[2].set_xlabel("Time since first skill command (s)")
        for ax in axes:
            if first_turn_window:
                ax.axvspan(*first_turn_window, color="#c6bee5", alpha=.35)
            for sec in edges[1:-1]:
                ax.axvline(sec, ls="--", color="#555555", lw=1)
            ax.grid(alpha=.18)
            ax.legend(loc="upper right", framealpha=.85)
            ax.set_xlim(0, edges[-1])
        for index, entry in enumerate(schedule):
            middle = (edges[index] + edges[index + 1]) / 2
            axes[0].text(middle, 1.04, entry["skill"], transform=axes[0].get_xaxis_transform(),
                         ha="center", fontsize=10)
        if first_turn_window:
            axes[2].annotate("Turning away", xy=(t[first], yaw[first]), xytext=(8, -17),
                             textcoords="offset points", color="#594483")
        fig.savefig(folder / "wrist_tracks.png", dpi=150)
        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--posture-reference", type=Path, help="Reference prepared before this trial")
    args = parser.parse_args()
    inspect(args.trial, args.posture_reference)
