"""Render a continuous, time-aligned video from measured MuJoCo poses and accepted commands."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motion_pipeline.evaluation.interactive.environments.view import actor_geometry, setup

WIDTH, HEIGHT = 768, 448
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


class Panel:
    def __init__(self, directory, title, stack):
        self.title = title
        self.data = stack.enter_context(np.load(directory / "executed_trajectory.npz", allow_pickle=False))
        self.meta, self.model, self.robot, self.camera = setup(directory)
        self.renderer = stack.enter_context(mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH))
        self.events = json.loads((directory / "intent_timeline.json").read_text())
        if not json.loads((directory / "metrics.json").read_text())["complete"]:
            raise ValueError(f"Incomplete run: {directory}")
        self.title_font = ImageFont.truetype(FONT, 21)
        self.label_font = ImageFont.truetype(FONT, 16)

    def image(self, tick):
        d = self.data
        t = float(d["time_s"][tick])
        self.robot.qpos[:7] = d["root_pose_wxyz_m"][tick]
        self.robot.qpos[self.meta["qpos_indices"]] = d["joint_pos_rad"][tick]
        mujoco.mj_forward(self.model, self.robot)
        self.camera.lookat[:] = [0.78, 0., 0.76]
        self.camera.azimuth = 100
        self.camera.elevation = -16
        self.camera.distance = 3.7
        self.renderer.update_scene(self.robot, camera=self.camera)
        xy = d["visitor_position_m"][tick]
        yaw = float(d["visitor_yaw_rad"][tick])
        actor_geometry(self.renderer.scene, xy, yaw, np.linalg.norm(d["visitor_velocity_m_s"][tick]) > 0.05,
                       t, self.meta["scene_description"])
        frame = Image.new("RGB", (WIDTH, HEIGHT + 76), (18, 24, 34))
        frame.paste(Image.fromarray(self.renderer.render()), (0, 0))
        self.camera.lookat[:] = [0., 0., 1.05]
        self.camera.azimuth = 16
        self.camera.elevation = -6
        self.camera.distance = 1.45
        self.renderer.update_scene(self.robot, camera=self.camera)
        detail = Image.fromarray(self.renderer.render()).resize((240, 140), Image.Resampling.LANCZOS)
        frame.paste(detail, (8, 8))
        draw = ImageDraw.Draw(frame)
        draw.rectangle([7, 7, 248, 148], outline=(202, 213, 226))
        # A top-down arrow makes the virtual visitor's facing readable from either camera angle.
        cx, cy = WIDTH - 38, 40
        draw.ellipse([cx-25, cy-25, cx+25, cy+25], fill=(24, 32, 43), outline=(145, 163, 177))
        end_x, end_y = cx + 18 * np.cos(yaw), cy - 18 * np.sin(yaw)
        draw.line((cx, cy, end_x, end_y), fill=(108, 226, 217), width=3)
        triangle = [(end_x, end_y)]
        for side in (-1, 1):
            triangle.append((end_x - 7*np.cos(yaw) + side*4*np.sin(yaw), end_y + 7*np.sin(yaw) + side*4*np.cos(yaw)))
        draw.polygon(triangle, fill=(108, 226, 217))
        if self.data["collision"][tick]:
            draw.rounded_rectangle([WIDTH//2-60, 9, WIDTH//2+60, 38], radius=5, fill=(142, 43, 45))
            draw.text((WIDTH//2-42, 13), "CONTACT", font=self.label_font, fill="white")
        event = next(e for e in reversed(self.events) if e["time_s"] <= t + 1e-6)
        skill = "wave_greet" if "wave" in event["intent"] else "beckon"
        draw.text((13, HEIGHT + 6), self.title, font=self.title_font, fill="white")
        draw.text((WIDTH - 180, HEIGHT + 9), f"SIM   {t:05.2f} s", font=self.label_font, fill=(199, 214, 234))
        draw.text((13, HEIGHT + 40), f"{skill}  |  command at {event['time_s']:.1f} s", font=self.label_font, fill=(118, 224, 219))
        draw.text((WIDTH - 304, HEIGHT + 40), f"Visitor ({xy[0]:+.1f}, {xy[1]:+.1f}) m   yaw {np.degrees(yaw):+.0f}°",
                  font=self.label_font, fill="white")
        return frame


def render(args):
    with ExitStack() as stack:
        panels = [Panel(args.trial, args.label, stack)]
        if args.compare:
            panels.append(Panel(args.compare, args.compare_label, stack))
        times = panels[0].data["time_s"]
        for panel in panels[1:]:
            if not np.array_equal(times, panel.data["time_s"]):
                raise ValueError("Comparison requires the identical time base")
        fps = 25
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH * len(panels), HEIGHT + 76))
        if not writer.isOpened():
            raise RuntimeError("Could not open the video encoder")
        stack.callback(writer.release)
        first = np.searchsorted(times, args.start_s)
        end = len(times) if args.end_s is None else np.searchsorted(times, args.end_s)
        if not 0 <= first < end <= len(times):
            raise ValueError("Invalid requested video time interval")
        for tick in range(first, end, 2):
            images = [np.asarray(panel.image(tick)) for panel in panels]
            writer.write(cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start-s", type=float, default=0.)
    p.add_argument("--end-s", type=float)
    p.add_argument("--label", default="Masked G1 policy")
    p.add_argument("--compare", type=Path)
    p.add_argument("--compare-label", default="Masked G1 policy")
    render(p.parse_args())
