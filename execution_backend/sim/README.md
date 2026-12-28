# G1 simulation

Open two shells in the shared [SONIC container](../../docker/README.md).
The two commands below use the SONIC Python environment named by `virtual_env`
in `docker/config/config.yaml`, including from a plain Bash or byobu/tmux shell.
From the workspace root in terminal A, start MuJoCo on the Linux desktop:

```bash
python3 -m execution_backend.sim.scripts.simulator
```

The viewer opens on the display configured for `sonic_tracker`. To run a
headless simulation, add `--headless`.

From terminal B, verify that DDS delivers measured joint positions and velocities,
advancing simulation ticks, and a separate torso IMU stream:

```bash
python3 -m execution_backend.sim.scripts.check_state
```

The check exits after receiving at least ten samples per stream, or returns a
failure after an eight-second sampling window. Press Ctrl-C in terminal A to
stop the simulation.

## Playing an official motion on the workstation desktop

In both terminals, run `humanoid_docker` and then `. ./run_files/run_sonic.sh` to enter
`sonic_tracker`. Start the simulator in terminal A as above. In terminal B,
start SONIC with `bash robot_control/run_files/run.sh start`.

1. After `Init Done`, press `]` in terminal B and wait for `transitioning to CONTROL state`.
2. Click the MuJoCo window and press the top-row `9` once to release the support.
3. Once the feet settle, return to terminal B and press `T` to play. Use `N` or
   `P` to select a clip and `R` to reset to its first frame. Enter switches to live ZMQ input.
4. Press `O` in terminal B to stop SONIC, then Ctrl-C in terminal A to stop MuJoCo.

## Selecting a scene

Edit `scene` in `config/config.yaml` and restart terminal A's simulator. The path
is relative to the workspace root. The default is SONIC's flat-ground G1 scene
with 29 body joints and seven joints per hand. Other scenes must include a G1
model compatible with the same SONIC bridge. Keep the included robot XML and its
mesh paths resolvable from the new scene. Both commands accept
`--config path/to/config.yaml` to select a separate backend settings file.

The simulator uses SONIC's G1 settings, physics loop, elastic support and Unitree
bridge. The stock bridge publishes `rt/lowstate` and `rt/secondary_imu` and listens
on `rt/lowcmd`. The backend config sets the DDS domain and loopback interface.
The standalone state test runs without the controller. For an initialization-only
LowCmd test, start [Robot Control](../../robot_control/README.md) in a second terminal.

## Simulated visitor

For a standalone simulator, select the visitor scene in `execution_backend/sim/config/config.yaml` when a
trial needs a visitor on the flat G1 floor:

```yaml
scene: execution_backend/sim/scenes/g1_visitor.xml
```

The visitor body has the same contact capsule as the previous evaluation scene.
The gold marker shows its forward direction. The backend uses world coordinates
(+X forward, +Y left), metres for position, and radians for yaw. Zero yaw faces
+X. An in-place turn changes the yaw while keeping the current x and y.

Scripted and Web trials select their own scene through Evaluation settings. The runner calls `prepare_sim_config()` to write the effective settings into the trial directory. See the [public interface index](../../ARCHITECTURE.md#public-interface-index) for state reads, control ticks and rendering through `G1Simulation` and `ReplayScene`.

The following Backend-internal example accesses MuJoCo directly from the physics
thread between steps. `read_pose()` reads the visitor body's world transform.
The standalone simulator command above opens the same scene when selected.

```python
import math

from execution_backend.sim.scripts.simulator import create_simulator
from execution_backend.sim.scripts.visitor import SimVisitor

simulator = create_simulator(gui=False)
try:
    physics = simulator.sim_env
    visitor = SimVisitor(physics.mj_model, physics.mj_data)
    before = visitor.read_pose()
    visitor.set_pose(x_m=before.x_m, y_m=before.y_m, yaw_rad=before.yaw_rad + math.pi)
    physics.sim_step()
    after = visitor.read_pose()
finally:
    simulator.close()
```

## Poster visit scene

The [ten-skill reception scene](scenes/g1_reception.xml) places the stand at (−4, 0) m
behind G1. Its target is on the +X face at (−3.975, 0, 1.4) m. The presentation spot
at (−2.5, 0) m faces −X. The stand retains the 0.5 m exclusion margin. From the workspace
root on the simulation host, run
`bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/wave.yaml`.
Check the [visitor stops and safety trace](../../evaluation/experiments/reception_v1/README.md).

The optional [poster scene](scenes/g1_poster.xml) includes the original G1 and visitor.
World +X is forward and +Y is left. A translucent 10 × 10 m square centered on the origin
marks the review area on the existing floor. It has no perimeter walls. The physical
stand has a 0.4 × 1.2 m base centered at (4, 0) m. The red rectangle adds a provisional
0.5 m margin on every side. The green spot at (2.5, 0) m faces +X. The yellow poster
target is at (3.975, 0, 1.4) m. Only the base, post and poster add collision geometry.

From the workspace root on the simulation host, run
`bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_visit_v1/planner.yaml`.
Check the overhead view for the field and markers and compare the coordinates in
`visit_metrics.json` with the [experiment](../../evaluation/experiments/poster_visit_v1/README.md).

The [left](scenes/g1_poster_left.xml) and [right](scenes/g1_poster_right.xml) invitation
variants rotate the stand, exclusion zone and presentation pose by ±90° around the origin.
From the workspace root on the simulation host run
`bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/invite_left.yaml`.
Check for target (0, 3.975, 1.4) m and presentation heading +90° in `visit_metrics.json`.

### Kinematic snapshots

After each `renderer.set_pose(qpos, visitor_xy_yaw_rad)`, call
`position, rotation = renderer.body_pose("torso_link")` to read independent
copies of the world position in meters and the 3×3 local-to-world rotation.
No simulation step occurs. See [the offline replay](../../evaluation/experiments/ardy_turn_wave_v1/README.md).
