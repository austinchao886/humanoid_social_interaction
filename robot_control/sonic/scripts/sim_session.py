"""Manage a native SONIC tracker in an isolated simulation container."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import subprocess
import time

import zmq
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, build_planner_message

from robot_control.sonic.scripts.launch import build_controller_command, build_controller_environment
from robot_control.sonic.scripts.reference_stream import send_reference


class SonicSimSession:
    def __init__(self, child, stream, log):
        self._child = child
        self._stream = stream
        self._log = log
        self._pending_text = ""

    def check_running(self):
        code = self._child.poll()
        if code is not None:
            raise RuntimeError(f"SONIC exited with status {code}. See sonic.log")

    def wait_initialized(self, advance):
        self._wait_for_mode("Init Done", advance, timeout=105)

    def enter_control(self, advance):
        command = build_command_message(True, False, True)
        self._wait_for_mode("transitioning to CONTROL", advance, command)

    def enable_streaming(self, advance):
        command = build_command_message(False, False, False)
        self._wait_for_mode("ZMQ streaming enabled", advance, command)

    def request_planner(self):
        """Switch the running sim tracker back to its native planner without pausing physics."""
        self._stream.send(build_command_message(False, False, True))

    def send_planner_command(self, mode, movement, facing, speed):
        """Send one navigation command to the native planner in simulation."""
        self._stream.send(build_planner_message(mode, movement, facing, speed))

    def send_reference(self, window):
        send_reference(self._stream, **window)

    def _wait_for_mode(self, text, advance, command=None, timeout=30):
        deadline = time.monotonic() + timeout
        next_send = 0
        while time.monotonic() < deadline:
            self.check_running()
            self._pending_text += self._log.read()
            before, found, after = self._pending_text.partition(text)
            if found:
                self._pending_text = after
                print(text, flush=True)
                return
            self._pending_text = before[-len(text):]
            if command is not None and time.monotonic() >= next_send:
                self._stream.send(command)
                next_send = time.monotonic() + 0.08
            advance()
        raise TimeoutError(f"SONIC did not report {text}. See sonic.log")


def _stop_tracker(child, stream):
    try:
        if child.poll() is None:
            try:
                stream.send(build_command_message(False, True, False))
                child.wait(timeout=4)
            except (zmq.ZMQError, subprocess.TimeoutExpired):
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    finally:
        child.stdin.close()


@contextmanager
def open_sim_session(configuration, output, *, planner_only=False, keep_cached_heading=False):
    """Bind before launch; startup subscriptions are established by the native manager."""
    if {path.name for path in Path("/sys/class/net").iterdir()} != {"lo"}:
        raise RuntimeError("The SONIC sim session requires an isolated loopback network")
    planner = configuration["paths"]["executable"].parents[2] / "planner/target_vel/V2/planner_sonic.onnx"
    command = build_controller_command(configuration, str(output / "controller"), simulation_planner=planner)
    environment = {**os.environ, **build_controller_environment(configuration)}
    environment["SONIC_SIM_KEEP_CACHED_HEADING"] = "1" if keep_cached_heading else "0"
    endpoint = configuration["sonic"]["reference_stream"]
    log_path = output / "sonic.log"
    with ExitStack() as stack:
        stream = zmq.Context.instance().socket(zmq.PUB)
        stack.callback(stream.close, 0)
        stream.bind(f"tcp://{endpoint['host']}:{endpoint['port']}")
        writer = stack.enter_context(log_path.open("w"))
        reader = stack.enter_context(log_path.open(errors="replace"))
        child = subprocess.Popen(command, env=environment, stdin=subprocess.PIPE,
                                 stdout=writer, stderr=subprocess.STDOUT)
        stack.callback(_stop_tracker, child, stream)
        yield SonicSimSession(child, stream, reader)
    if planner_only:
        if "planner_motion" not in (output / "controller/motion_name.csv").read_text():
            raise RuntimeError("SONIC did not record native planner motion")
    elif "motion name: streamed" not in log_path.read_text(errors="replace"):
        raise RuntimeError("SONIC did not confirm streamed motion")
