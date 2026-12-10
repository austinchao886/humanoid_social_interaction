"""Prepare independently restartable MuJoCo captures using the existing evaluation runner."""

import argparse
import json
import random
from pathlib import Path
import subprocess

import yaml

from common.scripts.json_files import write_json
from common.scripts.workspace import WORKSPACE_ROOT


def standing_phases(number, raised):
    # Vary each switch independently, in native 0.2 s publication intervals.
    rng = random.Random(12630 + number)
    phases = [
        ("wait_neutral", rng.randrange(12, 18)),
        ("wave_greet", rng.randrange(10, 22)),
        ("offer_handshake", rng.randrange(10, 27)),
        ("retract_hand", rng.randrange(3, 12)),
        ("wait_neutral", 9),
    ]
    # Test neutral while the arm is rising, falling, holding, or only partly retracted.
    extra = number % 5
    if raised:
        phases += [("wave_greet", rng.randrange(8, 25)), ("offer_handshake", rng.randrange(3, 19))]
    elif extra == 0:
        phases += [("wave_greet", rng.randrange(5, 16))]
    elif extra == 1:
        phases += [("beckon", rng.randrange(5, 15))]
    elif extra == 2:
        phases += [("offer_handshake", rng.randrange(2, 6))]
    elif extra == 3:
        phases += [("offer_handshake", rng.randrange(16, 23))]
    else:
        phases += [("offer_handshake", 16), ("retract_hand", rng.randrange(2, 5))]
    phases.append(("wait_neutral", 12))
    return phases


def gesture_switch_phases(number):
    rng = random.Random(15001 + number)
    gestures = ["beckon", "wave_greet", "beckon"]
    if (number // 6) % 2:
        gestures = ["wave_greet", "beckon", "beckon"]
    phases = [("wait_neutral", rng.randrange(13, 19))]
    for i, gesture in enumerate(gestures):
        phases.append((gesture, rng.randrange(15, 31)))
        # Occasionally interrupt an offer while the arm is still extending.
        short = i == 0 and number % 3 == 0
        phases.append(("offer_handshake", rng.randrange(3, 7) if short else rng.randrange(10, 23)))
    phases.extend([("retract_hand", rng.randrange(6, 11)), ("wait_neutral", 13)])
    return phases


def schedule(number, raised=False, gesture_switches=False):
    phases = gesture_switch_phases(number) if gesture_switches else standing_phases(number, raised)
    ticks = 0
    entries = []
    for skill, blocks in phases:
        entries.append(dict(time_s=ticks / 5, skill=skill))
        ticks += blocks
    return entries, ticks / 5


def capture(path, raised=False, gesture_switches=False):
    path = path.resolve().relative_to(WORKSPACE_ROOT)
    source = json.loads((path / "source.json").read_text())
    trajectory = path / "right_arm.csv"
    if raised or gesture_switches:
        variant = "gesture_switches" if gesture_switches else "raised"
        path = path / variant
        path.mkdir(exist_ok=True)
        source["episode_id"] = source["group"] + "_" + variant
        source["teacher_entry"] = "raised_after_gesture" if gesture_switches else "raised_after_wave"
        start, end = source["offer_source_s"]
        # Enter the measured reach with the arm elevated; retain its approach to hold.
        source["offer_source_s"] = [start + 0.68 * (end - start), end]
        write_json(path / "source.json", source, indent=2)
    result = path / "run.json"
    if result.exists():
        previous = json.loads(result.read_text())["output"]
        if (WORKSPACE_ROOT / previous / "synchronized.npz").is_file():
            return
    number = int(source["group"].split("_")[1]) // 2
    times, duration = schedule(number + (334 if raised else 0), raised, gesture_switches)
    demo = {k: source[k] for k in ("offer_source_s", "retract_source_s", "sha256")}
    demo.update(trajectory=str(trajectory), blend_s=1.0, continuous_teacher=True)
    settings = dict(
        checkpoint="motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt",
        scene="execution_backend/sim/scenes/g1_visitor.xml",
        duration_s=duration,
        skills=times,
        visitor=dict(position_xy_m=source["visitor_xy"], yaw_keyframes_deg=[[0, 180]]),
        handshake_demo=demo,
        capture_only=True,
        source_group=source["group"],
    )
    settings_path = path / "settings.yaml"
    settings_path.write_text(yaml.safe_dump(settings))
    log = path / "capture.log"
    with log.open("w") as stream:
        subprocess.run(
            ["bash", "evaluation/run_files/evaluate.sh", "--config", str(settings_path)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    folders = [
        Path(line.removeprefix("Trial output: ")).relative_to(Path.cwd())
        for line in log.read_text().splitlines()
        if line.startswith("Trial output: ")
    ]
    if len(folders) != 1 or not (folders[0] / "synchronized.npz").is_file():
        raise ValueError(f"Missing synchronized capture for {path}")
    write_json(result, {"output": str(folders[0])}, atomic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--raised", action="store_true")
    variants.add_argument("--gesture-switches", action="store_true")
    args = parser.parse_args()
    capture(args.source_dir, args.raised, args.gesture_switches)
