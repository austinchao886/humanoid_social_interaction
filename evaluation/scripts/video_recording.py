"""Read measured poses and command timelines for offline evaluation videos."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from common.scripts.json_files import read_json
from evaluation.scripts.poster_visit import POSTER_SCENES
from execution_backend.sim.scripts.scene_renderer import ReplayScene


VIDEO_FPS = 25
TIME_TOLERANCE_S = 1e-7
ARCHIVED_SKILLS = {
    "wave": "wave_greet",
    "attract_attention_wave_right_hand": "wave_greet",
    "beckon_come_closer_both_hands": "beckon",
}


@dataclass
class Recording:
    scene: ReplayScene
    title: str
    times: np.ndarray
    sample_period: float
    qpos: np.ndarray
    visitor: np.ndarray
    requested: np.ndarray
    accepted: np.ndarray | None
    collision: np.ndarray | None
    manual: bool
    poster: bool = False
    facing_error_deg: np.ndarray | None = None
    arc_start_s: float | None = None
    arc_end_s: float | None = None


def archived_recording(folder, data):
    metrics = read_json(folder / "metrics.json")
    manifest = read_json(folder / "model_manifest.json")
    if not metrics["complete"] or metrics["frames"] != len(data["time_s"]):
        raise ValueError(f"Incomplete benchmark recording: {folder}")
    if manifest["scene"]["type"] != "open_floor":
        raise ValueError("Archived benchmark rendering supports the G1 open-floor scene")

    # The archived run stores the floating base and named actuated joints separately.
    scene = ReplayScene("execution_backend/sim/scenes/g1_visitor.xml")
    times = data["time_s"]
    qpos = scene.joint_trajectory_to_qpos(
        data["root_pose_wxyz_m"], data["joint_names"], data["joint_pos_rad"]
    )
    visitor = np.column_stack((data["visitor_position_m"], data["visitor_yaw_rad"]))

    # The request log and per-tick active intent have different meanings.
    requests = [json.loads(line) for line in (folder / "intent_requests.jsonl").read_text().splitlines() if line.strip()]
    request_times = np.array([row["received_sim_s"] for row in requests])
    if not len(request_times) or request_times[0] > times[0] + TIME_TOLERANCE_S or np.any(np.diff(request_times) < 0):
        raise ValueError(f"Missing initial skill or out-of-order requests: {folder}")
    requested_ids = [row["request"]["intent"] for row in requests]
    skills = np.array([ARCHIVED_SKILLS.get(skill, skill) for skill in requested_ids])
    index = np.searchsorted(request_times, times + TIME_TOLERANCE_S, side="right") - 1
    active = np.array([ARCHIVED_SKILLS.get(skill, skill) for skill in data["intent_id"]])
    title = f"{manifest['policy']} / {manifest['checkpoint_sha256'][:8]}"
    return Recording(scene, title, times, 0.02, qpos, visitor, skills[index], active, data["collision"], False)


def load_recording(folder):
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as data:
        if (folder / "trial.json").is_file():
            trial = read_json(folder / "trial.json")
            settings = trial["settings"]
            scene = ReplayScene(settings["scene"])
            title = ("Stream / SONIC planner / stream" if settings.get("planner_handoff")
                     else "SONIC native planner" if "planner_approach" in settings
                     else "demonstration replay" if settings.get("demonstration_reference")
                     else Path(settings["checkpoint"]).parent.name)
            if "handshake_demo" in settings:
                title = "wave model + handshake demonstration"
            elif trial.get("checkpoint_sha256"):
                title += " / " + trial["checkpoint_sha256"][:8]
            arc = settings.get("visitor", {}).get("approach_arc")
            if arc:
                title = f"Entry {arc['bearing_deg']:+g} deg   /   Sweep {arc['sweep_deg']:+g} deg"
            accepted = data.get("accepted_skill")
            if settings.get("planner_handoff") and trial["source_transitions"]:
                transitions = trial["source_transitions"]
                times = [row["observed_s"] for row in transitions]
                labels = np.array(["unconfirmed", *(row["source"] or "unconfirmed" for row in transitions)])
                accepted = labels[np.searchsorted(times, data["time_s"], side="right")]
            recording = Recording(
                scene, title, data["time_s"], 1 / trial["nominal_hz"], data["qpos"],
                data["visitor_xy_yaw"], data["requested_skill"], accepted,
                data.get("collision"), settings.get("mode") == "manual", settings["scene"] in POSTER_SCENES,
                data["facing_error_deg"] if arc or "tracking_start_s" in settings else None,
                trial.get("tracking_start_s") if arc else None, trial.get("arc_end_s") if arc else None,
            )
            if trial["samples"] != len(recording.times):
                raise ValueError(f"Recorded sample count disagrees with trial.json: {folder}")
        else:
            recording = archived_recording(folder, data)

    count = len(recording.times)
    if not count or recording.times.ndim != 1 or not np.isfinite(recording.times).all():
        raise ValueError(f"Invalid timestamps: {folder}")
    if not np.allclose(np.diff(recording.times), recording.sample_period, rtol=0, atol=TIME_TOLERANCE_S):
        raise ValueError(f"Missing or irregular simulation ticks: {folder}")
    if recording.qpos.shape != (count, recording.scene.pose_size) or recording.visitor.shape != (count, 3):
        raise ValueError(f"Pose samples disagree with timestamps or scene: {folder}")
    for series in (recording.requested, recording.accepted, recording.collision):
        if series is not None and series.shape != (count,):
            raise ValueError(f"Per-tick labels disagree with timestamps: {folder}")
    return recording


def check_alignment(left, right):
    if left.times.shape != right.times.shape or not np.allclose(left.times, right.times, rtol=0, atol=TIME_TOLERANCE_S):
        raise ValueError("Comparison requires the same recorded simulation timestamps")
    mismatches = np.flatnonzero(left.requested != right.requested)
    if mismatches.size:
        index = mismatches[0]
        raise ValueError(
            f"Skill requests differ at {left.times[index]:.2f} s: "
            f"{left.requested[index]} vs {right.requested[index]}"
        )


def video_indices(recording, start_s=None, end_s=None):
    """Use the latest measured pose at each 25 Hz video timestamp in [start, end)."""
    times = recording.times
    stop = float(times[-1] + recording.sample_period)
    start = float(times[0]) if start_s is None else start_s
    end = stop if end_s is None else end_s
    if not (times[0] <= start < end <= stop + TIME_TOLERANCE_S):
        raise ValueError(f"Choose start < end within {times[0]:.3f} to {stop:.3f} seconds")
    count = max(1, math.ceil((end - start) * VIDEO_FPS - TIME_TOLERANCE_S))
    ticks = start + np.arange(count) / VIDEO_FPS
    return np.searchsorted(times, ticks + TIME_TOLERANCE_S, side="right") - 1
