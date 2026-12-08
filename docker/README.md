# SONIC container shell

On the robot workstation, open a Bash terminal and run:

```bash
humanoid_docker
. ./run_files/run_sonic.sh
```

Repeat in another terminal to open a second shell in the same `sonic_tracker`
container. Both terminals start in `/workspace/humanoid_motion_ws`. Type `exit`
to return to the host. The container stays available for the next session.

The container mounts the workstation's X11 socket directory and desktop
authority file read-only. Its display is configured under `sonic.x11` in
`config/config.yaml`. Inside the container, `python3 -m execution_backend.sim.scripts.simulator`
opens MuJoCo on that desktop, including when viewed through AnyDesk.
Commands that need SONIC's Python call `use_sonic_python()` from [common](../common/README.md),
which restarts them with the `sonic.virtual_env` interpreter configured here.

The `humanoid_docker` shortcut changes to this directory. In a new checkout you
can also enter the workspace's `docker/` directory directly.

`config/config.yaml` holds the image, container name, mount paths, working
directory, network and GPU settings for the `sonic` profile. The entry script
uses the existing local image and reuses the matching workspace container.
Opening a shell selects the image’s existing Python environment from `virtual_env`
and starts Bash. Each terminal inherits the Sim Backend's DDS settings. The entrypoint registers the
host UID and primary GID in the container on first use. The interactive shell runs
as that user with a container-local home directory. Re-enter to refresh an existing
shell's environment after this change.

From either container shell, run `bash robot_control/run_files/run.sh check` to inspect
the controller configuration. Once the Sim Backend is publishing LowState, use the other terminal for the native SONIC workflow
described in [Robot Control](../robot_control/README.md).
