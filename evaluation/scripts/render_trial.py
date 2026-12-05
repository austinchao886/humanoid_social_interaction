"""Render one recorded G1 trial or compare two checkpoints on a shared simulation clock."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from evaluation.scripts.video_recording import ROOT, VIDEO_FPS, check_alignment, load_recording, video_indices
from execution_backend.sim.scripts.visitor import SimVisitor


WIDTH = 640
HEIGHT = 448
FRAME_SIZE = (2 * WIDTH, 590)


def camera(target, azimuth, elevation, distance):
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FREE
    view.lookat[:] = target
    view.azimuth = azimuth
    view.elevation = elevation
    view.distance = distance
    return view


def caption(frame, text, xy, scale=.55, color=(231, 236, 242)):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class TrialView:
    def __init__(self, recording, stack):
        self.recording = recording
        model = recording.model
        model.vis.global_.offwidth = WIDTH
        model.vis.global_.offheight = HEIGHT
        model.site("com_marker").rgba[3] = 0
        self.robot = mujoco.MjData(model)
        self.visitor = SimVisitor(model, self.robot)
        self.renderer = stack.enter_context(mujoco.Renderer(model, height=HEIGHT, width=WIDTH))
        self.front = camera([0., 0., .93], 166, -7, 2.35)
        self.wide = camera([.94, 0., .75], 102, -15, 3.55)

    def update(self, index):
        self.robot.qpos[:] = self.recording.qpos[index]
        x, y, yaw = self.recording.visitor[index]
        self.visitor.set_pose(x_m=x, y_m=y, yaw_rad=yaw)
        mujoco.mj_forward(self.recording.model, self.robot)
        if self.recording.manual:
            delta = np.array([x, y]) - self.robot.qpos[:2]
            self.front.lookat[:2] = self.robot.qpos[:2]
            self.wide.lookat[:2] = self.robot.qpos[:2] + delta / 2
            self.wide.distance = max(3.1, 1.6 + 1.2 * np.linalg.norm(delta))

    def picture(self, camera_view):
        self.renderer.update_scene(self.robot, camera=camera_view)
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)


def draw_heading(panel, visitor, robot_xy):
    x, y, yaw = visitor
    center = (538, 102)
    cv2.circle(panel, center, 37, (42, 39, 32), -1, cv2.LINE_AA)
    end = (round(center[0] + 26 * math.cos(yaw)), round(center[1] - 26 * math.sin(yaw)))
    cv2.arrowedLine(panel, center, end, (79, 208, 254), 3, cv2.LINE_AA, tipLength=.33)
    bearing = math.atan2(robot_xy[1] - y, robot_xy[0] - x)
    label = (round(center[0] + 45 * math.cos(bearing)) - 9, round(center[1] - 45 * math.sin(bearing)) + 4)
    caption(panel, "G1", label, .48)


def draw_panel(panel, view, index, *, title, world=False, comparison=False):
    recording = view.recording
    x, y, yaw = recording.visitor[index]
    panel[50:50 + HEIGHT] = view.picture(view.wide if world else view.front)
    caption(panel, title, (22, 33), .72)
    if world:
        draw_heading(panel, recording.visitor[index], view.robot.qpos[:2])
        caption(panel, f"Visitor yaw {np.degrees(yaw):.0f} deg   |   x {x:.1f}   y {y:.1f} m", (22, 540), .67)
        return

    if comparison:
        # Use the same front view for both robots and show the visitor in an inset.
        panel[58:170, 472:632] = cv2.resize(view.picture(view.wide), (160, 112), interpolation=cv2.INTER_AREA)
    command = recording.requested[index]
    caption(panel, f"Command: {command}     {recording.times[index]:05.2f} s", (22, 540), .75, (213, 224, 96))
    detail = recording.title
    if recording.accepted is not None:
        detail = f"Active: {recording.accepted[index]}    |    {detail}"
    caption(panel, detail, (22, 577), .50)
    if recording.collision is not None and recording.collision[index]:
        caption(panel, "CONTACT", (18, 85), .75, (70, 75, 255))


def render(folder, output, *, start_s=None, end_s=None, compare=None, label=None, compare_label=None):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output file")
    recordings = [load_recording(folder)]
    if compare is not None:
        recordings.append(load_recording(compare))
        check_alignment(*recordings)
    elif compare_label is not None:
        raise ValueError("--compare-label requires --compare")
    indices = video_indices(recordings[0], start_s, end_s)

    with ExitStack() as stack:
        views = [TrialView(recording, stack) for recording in recordings]
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, FRAME_SIZE)
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video output: {output}")
        stack.callback(writer.release)
        for index in indices:
            frame = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (32, 25, 22), np.uint8)
            for view in views:
                view.update(index)
            if compare is None:
                draw_panel(frame[:, :WIDTH], views[0], index, title=label or "G1   /   measured motion")
                draw_panel(frame[:, WIDTH:], views[0], index, title="Visitor   /   world view", world=True)
            else:
                draw_panel(frame[:, :WIDTH], views[0], index, title=label or recordings[0].title, comparison=True)
                draw_panel(frame[:, WIDTH:], views[1], index, title=compare_label or recordings[1].title, comparison=True)
            writer.write(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Completed trial directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-s", type=float, help="First simulation time to show (inclusive)")
    parser.add_argument("--end-s", type=float, help="Stop at this simulation time (exclusive)")
    parser.add_argument("--compare", type=Path, help="Second trial with matching timestamps and skill commands")
    parser.add_argument("--label", help="Title for the first checkpoint")
    parser.add_argument("--compare-label", help="Title for the second checkpoint")
    args = parser.parse_args()
    try:
        render(args.trial, args.output, start_s=args.start_s, end_s=args.end_s,
               compare=args.compare, label=args.label, compare_label=args.compare_label)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
