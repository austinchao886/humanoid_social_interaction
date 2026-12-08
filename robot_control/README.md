# Robot Control — manual SONIC launcher

This module integrates the existing GEAR SONIC controller; it does not implement
another whole-body policy or replace native SONIC keyboard handling.

## Ownership

- `sonic/config/config.yaml`: executable, encoder/decoder, observation config, bootstrap
  reference path, ZMQ reference endpoint and controller logging.
- `execution_backend/sim/config/config.yaml`: shared simulation DDS domain/interface/topics,
  and loopback DDS XML used by both the simulator and controller.
- `docker/config/config.yaml`: workspace Docker profile, shared container, and mounts.
  Use [the Docker entry](../docker/README.md) to open a shell.
- `sonic/scripts/config.py`: read-only settings/path checks.
- `sonic/scripts/launch.py`: SONIC command construction and explicit interactive launch.
- `execution_backend/sim/scripts/runtime.py`: shared Docker inspection/creation/reuse; Robot Control delegates runtime management to it.
- `run_files/run.sh`: source-safe wrapper. Sourcing starts nothing.

Operators use `run_files/run.sh` for an interactive SONIC session. Sim Evaluation uses [open_sim_session()](sonic/scripts/sim_session.py) to coordinate tracker readiness and reference streaming with the trial. See the [public interface index](../ARCHITECTURE.md#public-interface-index).

## Check now

The launcher uses PyYAML to read the module settings and Docker profile.
For a fresh Python environment, run `python3 -m pip install -r robot_control/requirements.txt` from the workspace root.

From humanoid_motion_ws:

```sh
bash robot_control/run_files/run.sh check
```

On the host, this checks configuration files and inspects Docker image/container metadata. Inside the configured SONIC container, it checks the mounted paths and configuration directly. It does not
create/start a container, run the SONIC binary, publish DDS, or start simulation.
Exit 0 means launch configuration is complete, 1 means errors, 2 means prerequisites
remain pending. It does **not** certify shared libraries, a running simulator,
fresh LowState, model behavior or control readiness.

The default `bootstrap_motion_root` points to the official SONIC
`gear_sonic_deploy/reference/example` directory in the submodule. At startup
SONIC loads the clips and pauses the selected clip at frame zero. Its INIT
routine uses LowState and the controller's built-in default joint angles.

## Initialize SONIC in simulation

Start the G1 simulator in terminal A, then use terminal B:

```sh
bash robot_control/run_files/run.sh start
```

For an initialization-only test, wait for `Init Done` and leave the controller
at `WAIT_FOR_CONTROL`. To use a different reference directory, pass a
workspace-relative path with `--bootstrap-motion-root`.

This requires a terminal and a valid bootstrap reference. It reuses the owned
`sonic_tracker` container, or creates it from the pinned existing SONIC image
without building/pulling images. An existing conflicting container is rejected;
unrelated containers are never restarted. Container network is `none`; only loopback
simulation is supported in this first version. No real-robot interface is accepted.

New mounts expose the workspace at /workspace/humanoid_motion_ws and the shared
vendor checkout at /workspace/vendor/GR00T-WholeBodyControl. The latter also satisfies
the copied binary's existing RUNPATH. Model/runtime dependencies are not rebuilt.

From a host terminal, the launcher uses `docker exec -it`. From a container shell
opened with `. ./run_files/run_sonic.sh`, the same `check` and `start` commands run directly
using the mounted files, native executable and DDS settings. Host checks also inspect
Docker metadata.

1. Start the [G1 simulator](../execution_backend/sim/README.md) in the same container and verify LowState and the torso IMU.
2. Wait for native `Init Done`.
3. Press `]` and wait for native CONTROL transition.
4. Press Enter to enable streaming after reference input/Sim Backend are ready.
5. Use native `O` to stop. The wrapper does not send keys or claim graceful stop
   when a process was killed externally.

SONIC may publish initialization LowCmd while starting; opening the process is not
an inert environment check. `start` does not prove simulator readiness, select a
reference trajectory or automate support-release/standing gates. The G1 simulator and its DDS state streams are available. End-to-end tracking
still needs an active reference source.

Logs are stored only on explicit start, under robot_control/runtime/<session>/.
A launch.json records the actual controller command and process environment.
No independent controller state machine is introduced.

## Sending a G1 joint reference

`sonic/scripts/reference_stream.py` owns the SONIC joint-order mapping and v1
wire encoding. In the source process, open `open_reference_stream()` once and
call `send_reference(socket, joint_names=..., joint_pos_rad=..., joint_vel_rad_s=...,
root_quat_wxyz=..., first_frame=...)` for each frame or consecutive 50 Hz
window. Use world-frame pelvis orientation in wxyz order. Advance the frame
index across the session. The official PICO publisher has its own pose format.

## Native planner commands in simulation

The isolated Data Collection [approach workflow](../data_collection/README.md#collect-an-approach_visitor-demonstration)
opens `open_sim_session(configuration, output, planner_only=True)`. After SONIC reports
CONTROL and the G1 stands freely, call `send_planner_command(mode, movement, facing, speed)`
at 50 Hz. Movement and facing are world-frame unit directions. The collector uses native
idle (0) and slow walk (1), with nonnegative speed in m/s. It verifies the active motion
in the native index log before accepting target telemetry.

## Offline launcher tests

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s robot_control/tests -q
```

Tests use fake Docker responses/commands and temporary files. Neither the controller
nor simulation nor a real container is started by tests.

Inside an isolated simulation, `SonicSimSession.request_planner()` requests native
planner control on the current physics timeline. Data Collection verifies the
effective transfer using consecutive native motion labels in its
[correction workflow](../data_collection/README.md#collect-a-correction-from-a-stalled-model).
