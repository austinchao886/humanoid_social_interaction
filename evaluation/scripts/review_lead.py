"""Render two synchronized perspectives of an executed MuJoCo lead trial."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common.scripts.json_files import read_json, write_json
from execution_backend.sim.scripts.scene_renderer import CameraView, ReplayScene


LABELS = {
    "depart": "Turn to route", "walk": "Lead", "stop": "Stop", "look_back": "Look back",
    "prepare": "Wait", "beckon": "Beckon", "recover": "Wait for visitor",
    "resume": "Turn to route", "arrive": "At exhibit",
    "invite": "Invite to exhibit", "lower": "Lower arms", "settle": "Settle",
    "present": "Present exhibit", "finish": "Return to neutral",
    "wait": "Wait", "greet": "Wave greeting", "call": "Beckon", "rest": "Lower arms",
    "approach": "Approach visitor", "ready": "Stand near visitor", "offer": "Offer handshake",
    "retract": "Retract hand", "goodbye": "Wave goodbye", "end": "Return to neutral",
}
FPS = 25


def frame_indices(times):
    if len(times) < 2 or times[0] != 0 or not np.allclose(np.diff(times), .005):
        raise ValueError("Expected uninterrupted 200 Hz simulation measurements")
    return range(0, len(times), 200 // FPS)


def compose(wide, close, phase, t, duration, gap, *, heading=None, distance=None):
    """RGB frames with the requested phase and a measured gap or torso orientation."""
    title, label, metric = "LEAD TO EXHIBIT", LABELS[phase], f"Aisle gap   {gap:.2f} m"
    if heading is not None:
        title = "EXHIBIT VISIT"
        label = "Turn at station" if phase == "arrive" else label
        metric = f"Torso yaw   {heading:+.0f} deg"
    if distance is not None:
        title = "RECEPTION"
        metric = f"Visitor   {distance:.2f} m"
    width = wide.shape[1] + close.shape[1]
    header = np.full((68, width, 3), (17, 29, 43), dtype=np.uint8)
    for x, label, color in [
        (26, f"G1   /   {title}", (230, 238, 245)),
        (388, label, (83, 226, 189)),
        (923, metric, (194, 217, 234)),
        (1280, f"{t:04.1f}  /  {duration:04.1f} s", (230, 238, 245)),
    ]:
        cv2.putText(header, label, (x, 41), cv2.FONT_HERSHEY_SIMPLEX, .77, color, 2, cv2.LINE_AA)
    header[-4:, :round(width * t / duration)] = (83, 226, 189)
    return np.vstack([header, np.hstack([wide, close])])


def sequence_metrics(times, yaw, wrists, events):
    """Measure the two handoffs on the same clock as the free physics trace."""
    frame_indices(times)
    stamps = {event["phase"]: event["time_s"] for event in events}
    phases = ("lower", "depart", "arrive", "settle", "present", "finish")
    if any(key not in stamps for key in phases):
        return {"completed": False}
    if (any(stamps[a] >= stamps[b] for a, b in zip(phases, phases[1:]))
            or stamps["finish"] > times[-1]):
        raise ValueError("Out-of-order exhibit events")
    degrees = np.degrees(np.unwrap(yaw))
    steps_cm = 100 * np.linalg.norm(wrists[4:] - wrists[:-4], axis=2).max(axis=1)

    def peak(start, stop):
        selected = (times[:-4] >= start) & (times[:-4] < stop)
        return float(steps_cm[selected].max())

    turn, hold, show = (stamps[key] for key in ("arrive", "settle", "present"))
    a, b, c = np.searchsorted(times, [turn, hold, show])
    return dict(completed=True, arrive_s=turn, transfer_s=hold, presentation_s=show,
                turn_deg=float(degrees[b] - degrees[a]),
                transfer_drift_deg=float(degrees[c] - degrees[b]),
                lower_step_cm=peak(stamps["lower"], stamps["depart"]),
                turn_step_cm=peak(turn, hold - .02),
                transfer_step_cm=peak(hold - .02, show + 1.))


def render(folder, output):
    if output.exists():
        raise FileExistsError(output)
    trial = read_json(folder / "trial.json")
    config = trial["settings"]
    scene = ReplayScene(config["scene"])
    sequence = config.get("exhibit_sequence", False)
    with np.load(folder / "executed_trajectory.npz", allow_pickle=False) as data:
        times, poses, visitors, phases = (data[k] for k in ("time_s", "qpos", "visitor_xy_yaw", "phase"))
        if sequence:
            wrists = np.stack([data[side + "_wrist_xyz_torso_m"] for side in ("left", "right")], axis=1)
            metrics = sequence_metrics(times, data["torso_yaw"], wrists, trial["events"])
            write_json(output.with_suffix(".metrics.json"), metrics, indent=2)
            yaw = np.degrees(data["torso_yaw"])
    indices = frame_indices(times)
    wide = CameraView([.52, 1.53, .63], 166, -30, 5.55)
    if sequence:
        wide = CameraView([-1.53, .70, .65], 256, -30, 5.65)
    reception = "reception" in config
    if reception:
        wide = CameraView([-.43, .70, .65], 256, -30, 5.65)
        walk = next((e["time_s"] for e in trial["events"] if e["phase"] == "walk"), times[-1])
    with scene.open_renderer(width=960, height=640) as renderer:
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1504, 708))
        if not writer.isOpened():
            raise RuntimeError("Cannot open lead review video")
        try:
            for i in indices:
                pose, visitor = poses[i], visitors[i]
                renderer.set_pose(pose, visitor)
                # Smooth only the camera. The robot and visitor always use the measured sample.
                center = poses[max(0, i - 40):i + 41, :2].mean(axis=0)
                close = CameraView([*center, .72], 140, -12, 2.25)
                if sequence:
                    close = CameraView([*center, .76], 76, -10, 2.45)
                distance = None
                if reception:
                    # Orbit the tracking view while walking. Keep the wide camera fixed throughout.
                    u = np.clip((times[i] - walk) / 5., 0., 1.)
                    angle = 136 - 60 * u**2 * (3 - 2 * u)
                    close = CameraView([*center, .76], angle, -10, 2.45)
                    distance = np.linalg.norm(visitor[:2] - pose[:2])
                rgb = compose(renderer.render(wide), renderer.render(close)[:, 208:752],
                              phases[i], times[i], times[-1], pose[1] - visitor[1],
                              heading=yaw[i] if sequence else None, distance=distance)
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    render(args.trial, args.video)
