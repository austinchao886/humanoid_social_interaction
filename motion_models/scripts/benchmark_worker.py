"""Run a policy in closed loop using the official SONIC ZMQ command interface in an isolated simulation."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml
import zmq

from motion_pipeline.evaluation.interactive.config import ConfigLoader
from motion_pipeline.evaluation.interactive.io import read, write

OUT = Path("/motion_eval_run")
LEGACY = Path("/workspace/motion_pipeline/evaluation")
BOOT = Path("/motion_exchange/motions/greet26-v1-front")
DEPLOY = Path("/sonic/gear_sonic_deploy")


def scenario(case):
    wave = {"time_s": 0, "intent": "wave"}
    if case == "turn_in_place":
        actions = [{"type": "wait", "duration_s": 5}, {"type": "turn_to", "yaw_deg": 90},
                   {"type": "wait", "duration_s": 2}, {"type": "turn_to", "yaw_deg": 0},
                   {"type": "wait", "duration_s": 6}, {"type": "turn_to", "yaw_deg": 180},
                   {"type": "wait", "duration_s": 3}, {"type": "turn_to", "yaw_deg": 0},
                   {"type": "wait", "duration_s": 15}]
        return [2., 0.], actions, [wave, {"time_s": 12, "intent": "beckon"}, {"time_s": 24, "intent": "wave"}], 36
    if case == "front":
        return [2., 0.], [{"type": "wait", "duration_s": 36}], [
            wave, {"time_s": 12, "intent": "beckon"}, {"time_s": 24, "intent": "wave"}], 36
    if case == "wide_clearance":
        # Keep a two-metre buffer when crossing to the far side; wide uses a direct chord.
        points = [[.9, 1.85], [1.8, 1.15], [2., 0.], [1.8, -1.15], [.9, -1.85], [-.35, -1.95]]
        route = [{"type": "move_to", "position_m": point, "speed_m_s": .75} for point in points]
        back = [{"type": "move_to", "position_m": point, "speed_m_s": .75}
                for point in list(reversed(points[:-1])) + [[-.35, 1.95]]]
        actions = [{"type": "wait", "duration_s": 6}] + route + [{"type": "wait", "duration_s": 3}] + back
        return [-.35, 1.95], actions, [wave, {"time_s": 12, "intent": "beckon"}, {"time_s": 24, "intent": "wave"}], 36
    if case in ("combined", "wide"):
        left, right = ([1.65, 1.0], [1.65, -1.0]) if case == "combined" else ([-0.3, 1.7], [0.5, -1.7])
        actions = [
            {"type": "wait", "duration_s": 5},
            {"type": "turn_to", "yaw_deg": 90, "speed_deg_s": 90},
            {"type": "wait", "duration_s": 2},
            {"type": "turn_to", "yaw_deg": 0, "speed_deg_s": 90},
            {"type": "wait", "duration_s": 3},
            {"type": "move_to", "position_m": right, "speed_m_s": 0.42},
            {"type": "wait", "duration_s": 6},
            {"type": "move_to", "position_m": left, "speed_m_s": 0.42},
            {"type": "wait", "duration_s": 8},
        ]
        return left, actions, [wave, {"time_s": 12, "intent": "beckon"}, {"time_s": 24, "intent": "wave"}], 36
    position = [1.7, 0.85 if case.endswith("left") else -0.85]
    return position, [{"type": "wait", "duration_s": 16}], [
        {"time_s": 0, "intent": case.split("_")[0]}], 16


def configure(args):
    position, actions, commands, duration = scenario(args.case)
    script = OUT / "visitor.yaml"
    script.write_text(yaml.safe_dump({"actions": actions}))
    preset = LEGACY / "configs/mlp100-initial-pose-manual.yaml"
    checkpoint = str(args.checkpoint or "/motion_eval_assets/checkpoint.pt")
    config = ConfigLoader("/workspace").load(preset, {
        "policy": {"checkpoint": checkpoint},
        "scene": {"type": "open_floor", "camera": "close"},
        "visitor": {"controller": "scripted", "initial_position_m": position, "script": str(script)},
        "brain": {"type": "scripted", "schedule": commands},
        "runner": {"initialize_scripted_intent": True, "duration_s": duration},
        "ui": {"enabled": False},
    })
    config["run_id"] = os.environ["MOTION_EVAL_RUN"]
    config["policy"]["model"] = args.policy
    if args.policy != "legacy":
        config["policy"]["adapter"] = "masked_benchmark"
        config["_resolved"]["checkpoint_container"] = checkpoint
    write(OUT / "resolved_config.json", config)
    write(OUT / "model_manifest.json", {
        "policy": args.policy, "checkpoint_sha256": config["_resolved"]["checkpoint_sha256"],
        "model_assets": [{"path": checkpoint}], "execution": {},
    })
    (OUT / "controls").mkdir()
    (OUT / "controller").mkdir()
    reference = OUT / "reference"
    reference.mkdir()
    (reference / "stand").symlink_to(BOOT, target_is_directory=True)


def physics():
    import torch
    from visitor_native_capture import sim
    from motion_pipeline.evaluation.interactive.policies.registry import ADAPTERS
    torch.manual_seed(26)
    config = read(OUT / "resolved_config.json")
    if config["policy"]["model"] != "legacy":
        from motion_models.scripts.trial_policy import BenchmarkPolicy
        ADAPTERS["masked_benchmark"] = BenchmarkPolicy
    sim(OUT, "greet26-v1-front")


def control_message(start, stop, planner):
    fields = [{"name": name, "dtype": "u8", "shape": [1]} for name in ("start", "stop", "planner")]
    header = json.dumps({"v": 1, "endian": "le", "count": 1, "fields": fields}).encode()
    return b"command" + header.ljust(1280, b"\x00") + bytes((start, stop, planner))


def stop_process(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def execute(args):
    configure(args)
    with ExitStack() as stack:
        log = stack.enter_context((OUT / "physics.log").open("w"))
        sim = subprocess.Popen([sys.executable, "-u", "-m", __spec__.name, "--physics"], stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop_process, sim)
        deadline = time.monotonic() + 90
        while not read(OUT / "stream.json") or not read(OUT / "status.json"):
            if sim.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("MuJoCo did not become ready: " + (OUT / "physics.log").read_text()[-1700:])
            time.sleep(0.1)
        stream = read(OUT / "stream.json")
        sid = stream["session_id"]
        context = zmq.Context.instance()
        publisher = context.socket(zmq.PUB)
        subscriber = context.socket(zmq.SUB)
        for sock in (publisher, subscriber):
            sock.setsockopt(zmq.LINGER, 0)
            stack.callback(sock.close)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        subscriber.setsockopt(zmq.SUBSCRIBE, b"pose")
        subscriber.connect("tcp://127.0.0.1:" + str(stream["port"]))
        release = DEPLOY / "policy/release"
        command = [str(DEPLOY / "target/release/g1_deploy_onnx_ref"), "lo", str(release / "model_decoder.onnx"), str(OUT / "reference"),
                   "--obs-config", str(release / "observation_config.yaml"), "--encoder-file", str(release / "model_encoder.onnx"),
                   "--planner-file", str(DEPLOY / "planner/target_vel/V2/planner_sonic.onnx"),
                   "--input-type", "zmq_manager", "--output-type", "zmq", "--zmq-host", "127.0.0.1", "--zmq-port", str(port),
                   "--disable-crc-check", "--enable-csv-logs", "--logs-dir", str(OUT / "controller")]
        tracker_log = OUT / "sonic.log"
        log_handle = stack.enter_context(tracker_log.open("w"))
        native = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log_handle, stderr=subprocess.STDOUT)
        stack.callback(stop_process, native)
        stage = "init"
        clock = time.monotonic()
        deadline = clock + 150
        next_poll = clock
        sent = 0
        stable_since = None
        with tracker_log.open(errors="replace") as logs:
            while time.monotonic() < deadline:
                if subscriber.poll(3):
                    publisher.send(subscriber.recv())
                    sent += 1
                now = time.monotonic()
                if now < next_poll:
                    continue
                next_poll = now + 0.04
                output = logs.read()
                finished = read(OUT / "simulation-ended.json")
                if finished:
                    publisher.send(control_message(False, True, False))
                    sim.wait(timeout=100)
                    result = read(OUT / "run-complete.json")
                    write(OUT / "transport.json", {"pose_packets_forwarded": sent, "simulation": finished, "stage": stage})
                    if finished.get("native_state") != "COMPLETED" or not result or stage != "active" or not sent:
                        raise RuntimeError(f"Closed loop ended at {stage}: {finished}")
                    manifest = read(OUT / "model_manifest.json")
                    models = {
                        "legacy": ["MLP100 whole-body flow", "neutral warmup"],
                        "main": ["committed ten-frame MLP", "shared benchmark warmup", "hold beyond model horizon"],
                        "candidate": ["masked whole-body flow", "learned phase-conditioned arm decoder", "rate-limited visitor bearing correction"],
                    }
                    manifest["model_assets"][0]["contains"] = models[args.policy]
                    manifest["transport"] = "native SONIC ZMQ manager and loopback DDS"
                    write(OUT / "model_manifest.json", manifest)
                    print("Recorded", result, "with", sent, "policy packets", flush=True)
                    return
                if native.poll() is not None or sim.poll() is not None:
                    raise RuntimeError(f"Process exited in {stage}. SONIC: {tracker_log.read_text(errors='replace')[-1200:]}")
                if stage == "init" and "Init Done" in output:
                    stage = "starting"
                if stage == "starting":
                    publisher.send(control_message(True, False, True))
                    if "transitioning to CONTROL" in output:
                        write(OUT / "command.json", {"session_id": sid, "state": "RELEASE", "expected_reference_root_height_m": 0.76})
                        stage = "standing"
                if stage == "standing":
                    state = read(OUT / "status.json")
                    stable = (state.get("support_released") and state.get("left_foot_contact") and state.get("right_foot_contact")
                              and state.get("root_tilt_rad", 9) < 0.22 and abs(state["root_linear_velocity_m_s"][2]) < 0.15)
                    if not stable:
                        stable_since = None
                    elif stable_since is None:
                        stable_since = state["simulation_time_s"]
                    elif state["simulation_time_s"] - stable_since >= 0.5:
                        stage = "stream"
                if stage == "stream":
                    publisher.send(control_message(False, False, False))
                    if "ZMQ streaming enabled" in output:
                        write(OUT / "play-marker.json", {"session_id": sid})
                        stage = "tracking"
                if stage == "tracking" and "motion name: streamed" in output:
                    stage = "active"
        raise TimeoutError(f"Simulation timeout in {stage}. Last status: {read(OUT / 'status.json')}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--physics"]:
        physics()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("policy")
        parser.add_argument("case")
        parser.add_argument("--checkpoint", type=Path)
        execute(parser.parse_args())
