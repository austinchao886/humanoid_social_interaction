"""Drive native SONIC through its ZMQ manager in a private simulation container."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message

from robot_control.sonic.scripts.launch import build_controller_command, build_controller_environment


@contextmanager
def native_tracker(configuration, output, stream):
    if {path.name for path in Path("/sys/class/net").iterdir()} != {"lo"}:
        raise RuntimeError("Launch this trial with evaluate.sh in its isolated Docker network")
    planner = configuration["paths"]["executable"].parents[2] / "planner/target_vel/V2/planner_sonic.onnx"
    command = build_controller_command(configuration, str(output / "controller"), simulation_planner=planner)
    env = {**os.environ, **build_controller_environment(configuration)}
    with (output / "sonic.log").open("w") as log:
        child = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield child
        finally:
            if child.poll() is None:
                stream.send(build_command_message(False, True, False))
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            child.stdin.close()


def wait_for_mode(child, log, text, advance, *, send_command=None, timeout=30):
    deadline = time.monotonic() + timeout
    next_command = 0
    recent = ""
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"SONIC exited while waiting for {text}. See sonic.log")
        recent = (recent + log.read())[-16384:]
        if text in recent:
            print(text, flush=True)
            return
        if send_command is not None and time.monotonic() >= next_command:
            send_command()
            next_command = time.monotonic() + 0.08
        advance()
    raise TimeoutError(f"SONIC did not report {text}. See sonic.log")


def start_stream(child, log, stream, physics):
    hold = lambda: physics.step(hold=True)
    wait_for_mode(child, log, "Init Done", hold, timeout=105)
    wait_for_mode(child, log, "transitioning to CONTROL", hold,
                  send_command=lambda: stream.send(build_command_message(True, False, True)))
    physics.advance_for(3.5, hold=True)
    physics.wait_for_standing()
    wait_for_mode(child, log, "ZMQ streaming enabled", physics.step,
                  send_command=lambda: stream.send(build_command_message(False, False, False)))
