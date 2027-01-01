# Humanoid Motion Workspace architecture

**Draft for review.** The Foundation baseline implements G1 wave and beckon in simulation. The diagrams show data flow. The links identify the files that own each interface.

## Runtime data flow

```text
Training
  Data Collection ── dataset manifest + episodes ──► Motion Models training ──► checkpoint

Motion reference sources
  Motion Models inference ─┐
  Data Collection replay ──┼── timed motion reference ──► Robot Control (GEAR SONIC)
  Teleoperation (planned) ─┘                                    ▲           │
                                                                │           ▼
                                                        measured state   LowCmd
                                                                │           │
                                                                └─ Execution Backend
                                                                        │
                                                 observation fields ────┘
                                                         ▼
                                                   Motion Models
```

Every module may also import the shared helpers in [common/](common/README.md), which depends on no module.

Evaluation selects the scene, checkpoint and skill schedule, coordinates the control loop and records what G1 actually did. In the current scripted loop, Evaluation passes Backend measurements to the policy in Python. The native SONIC controller receives robot state through the simulator's DDS bridge.

For the [standing greeting experiment](evaluation/experiments/standing_hand_skills_v1/README.md), Evaluation records the synchronized teacher reference and measured state. Data Collection publishes a grouped, paired Dataset Contract selection. Motion Models trains a [standing hand policy](motion_models/scripts/standing_hands.py) that implements the same warmup, step and trajectory-window interface. Evaluation supplies skill changes and measurements and scores the resulting motion.

For the [exhibit invitation preview](evaluation/experiments/invite_exhibit_demo_v1/README.md), Data Collection composes a named reference from measured turn steps and an exhibit-directed arm pose. Evaluation streams that reference through Robot Control and records the free MuJoCo response using the same scripted loop.

For the [learned exhibit invitation](evaluation/experiments/invite_direction_policy_v1/README.md), Evaluation provides the measured root pose and the scene exhibit position to the standing policy. Motion Models encodes the unit direction in the entry pelvis frame and generates the same named trajectory windows as the other skills. Evaluation scores the free MuJoCo motion against the exhibit and foot contacts.

For [stationary presentation](evaluation/experiments/present_exhibit_v1/README.md), Evaluation
reads the poster site in world coordinates. Motion Models fixes the exhibit direction at
entry and schedules the gesture phases. The scene determines the initial stance. Evaluation
records foot contacts and scores both wrists against the initial neutral hold.

For the [near-visitor simulation probe](evaluation/experiments/torso30_teacher_v1/README.md), Evaluation restores the archived learner stance and measures the free simulation. Data Collection supplies the [native Teacher navigation command](data_collection/scripts/near_visitor_teacher.py), which Evaluation passes to the existing Robot Control planner interface.

For the [static planner approach](evaluation/experiments/planner_approach_v1/README.md), Evaluation places the visitor relative to the measured standing pelvis, computes radial braking from Backend feedback and sends navigation commands directly to Robot Control. The [moving visitor trial](evaluation/experiments/planner_follow_v1/README.md) keeps that command path active through stops. Evaluation estimates velocity from measured visitor positions and updates movement and facing in the planner entry frame. Neither trial needs a Motion Reference. The [round-trip handoff trial](evaluation/experiments/planner_handoff_v1/README.md) reuses that approach between two Motion Models streaming phases in one simulation session. Evaluation joins native motion-name logs to Backend measurements using controller debug packet indices and receipt times.

## Six modules and their interfaces

| Module | Responsibility and outputs | Interfaces and dependencies |
|---|---|---|
| **Data Collection** | Owns the skill registry, raw recordings, processed collections, dataset selections and quality validation. One episode is one recording. A collection groups episodes. A dataset selects episodes and assigns splits. Replay turns a selected measured or reference trajectory into a timed reference. | Training reads the [Dataset Contract v1](data_collection/contracts/dataset/1.0.0/contract.json) and its artifacts. [Replay](data_collection/scripts/replay.py) uses Robot Control's reference publisher. The [approach collector](data_collection/scripts/collect_approach.py) sends navigation commands through Robot Control and pairs planner targets with Backend measurements. [User entry points](data_collection/README.md). |
| **Motion Models** | Owns training, checkpoint compatibility, observation history, tensor construction, inference and model-specific reference generation. The current checkpoint contains the whole-body flow model and IntentArm. | [MaskedReferencePolicy](motion_models/scripts/masked_inference.py) provides `warmup_ticks`, `warmup()` and `step()`. Its returned reference provides `trajectory_window(joint_names)`. [Checkpoint discovery](motion_models/scripts/checkpoints.py) accepts required skills and consults the Backend's G1 joint layout. Training consumes Data Collection artifacts. |
| **Teleoperation** | Planned owner of live PICO input, online retargeting and generation of a G1 whole-body reference. Offline retargeting of recorded data belongs to Data Collection. | Proposed output is the same timed reference accepted by Robot Control. This directory is currently a placeholder; the Foundation exposes no PICO entry point here. |
| **Robot Control** | Owns whole-body tracking, the SONIC process lifecycle, tracker readiness and conversion from named references into SONIC's wire format. Native SONIC combines the reference with current robot state and publishes control commands. | [open_sim_session()](robot_control/sonic/scripts/sim_session.py) provides readiness, control, streaming and `send_reference(window)`. The simulation planner mode exposes `send_planner_command(mode, movement, facing, speed)` to Data Collection. [Reference transport](robot_control/sonic/scripts/reference_stream.py) owns ZMQ encoding. The controller uses Backend DDS settings and the shared SONIC dependency. [Interactive launcher](robot_control/README.md). |
| **Execution Backend** | Owns the simulation scene, G1 state, visitor pose, physics stepping, sensor-related information and rendering measured poses. A future Real backend would own hardware setup, command transport and sensor-to-state estimation. | [prepare_sim_config() and create_simulator()](execution_backend/sim/scripts/simulator.py), [G1Simulation.read_state() and advance_control_tick()](execution_backend/sim/scripts/g1_simulation.py), [visitor pose](execution_backend/sim/scripts/visitor.py) and [ReplayScene.open_renderer()](execution_backend/sim/scripts/scene_renderer.py). Sim uses vendor assets and the SDK bridge. Real is planned. |
| **Evaluation** | Owns scenarios, experiment sequencing, the Web console, evidence, metrics and presentation. It chooses cameras and composes panels, captions and videos. | [Trial runner](evaluation/scripts/run_trial.py) calls Backend, Motion Models and Robot Control. The approach pilot and [yielding routes](data_collection/docs/approach_yield.md) share the Data Collection visitor geometry and physical scoring functions; its optional paired-reference diagnostic reads a validated episode. [Posture metrics](evaluation/scripts/posture_metrics.py) read Data Collection examples through its measured-episode reader and select arm joints by name. The [Web console](evaluation/scripts/web_console.py) uses the model catalog. Future Brain integration can supply intent to a trial; Brain decision logic remains outside Evaluation. |

## Public interface index

This index records interfaces a caller in another module can rely on. Module READMEs describe operator commands and their execution environments. Internal helpers and protocol encoding details are documented alongside their implementations.

| Provider | Consumer | Interface and purpose |
|---|---|---|
| Data Collection | Motion Models, Evaluation | The [dataset contract](data_collection/contracts/dataset/1.0.0/contract.json), selection manifests and episode metadata connect a skill schedule to measured observations and reference targets. A [learner-to-planner correction](data_collection/README.md#collect-a-correction-from-a-stalled-model) runs the model and native tracker in one simulation. Data Collection loads no models: [collect()](data_collection/scripts/collect_approach.py) takes `start_learner` and `observation_stream` hooks, and Evaluation's [collect_with_model](evaluation/scripts/collect_with_model.py) supplies them from Motion Models. The confirmed first teacher frame limits which reference targets enter training. Evaluation scores foot placement and pelvis travel independently of full-route success. |
| Data Collection | Evaluation | [single_skill_measured_episodes()](data_collection/scripts/dataset_episodes.py) yields the unmixed, non-recovery measured episodes of a dataset selection with their split, skill, timestamps, joint names and measured joint positions. Callers select joints by name. |
| Motion Models | Evaluation | [ARDY demonstration export](motion_models/README.md#ardy-demonstration-export) converts 25 Hz clips into the existing 50 Hz DemonstrationReference format. [Experiment R](evaluation/experiments/ardy_sonic_tracking_v1/README.md) uses resample() to verify inputs and compares recorded physics traces. |
| Motion Models | Evaluation | [G1 trajectories](motion_models/README.md#offline-ardy-inference) carry sample times, floating-base poses and named joints in motion.npz. [Causal generation](motion_models/README.md#causal-visitor-generation) adds updates.json for timing and bearing checks, including optional [predicted headings](motion_models/README.md#velocity-prediction). [Kinematic replay](evaluation/scripts/kinematic_replay.py) reads motion.npz and optional sampled visitor XY in constraints.json without loading ARDY. |
| Motion Models | Evaluation | [list_compatible_checkpoints() and checkpoint_revision()](motion_models/scripts/checkpoints.py) discover eligible policies and invalidate the Web console cache. |
| Motion Models | Evaluation | [load_standing_policy()](motion_models/scripts/standing_hands.py) accepts standing checkpoints through version 4. Give `step()` the world `exhibit_xy` for invitation or presentation. Presentation uses the existing time and trajectory window contract. |
| Motion Models | Evaluation | [MaskedReferencePolicy](motion_models/scripts/masked_inference.py) exposes `warmup_ticks`, `warmup()`, `step()` and `active_skill`. `step()` accepts the observation timestamp for estimating visitor velocity. Each trained checkpoint records the [per-skill observation masks](motion_models/README.md#configure-the-86-slot-observation) for its 86-slot whole-body input. The paired-start evaluation can reuse a valid cached plan for one publication using `allow_replan=False`, while still observing measured state. Evaluation may apply the opt-in [approach feedback processor](motion_models/scripts/approach_feedback.py) to this reference using the same live state. The returned reference exposes `trajectory_window()` and `start_frame` for transmission and recording. |
| Execution Backend | Evaluation | [prepare_sim_config() and create_simulator()](execution_backend/sim/scripts/simulator.py) prepare a shared trial configuration and create the simulation. [G1Simulation](execution_backend/sim/scripts/g1_simulation.py) exposes joint names and limits, startup stepping and standing checks, `read_state()` and `advance_control_tick()`. Evaluation sets the visitor through [set_pose()](execution_backend/sim/scripts/visitor.py). |
| Execution Backend | Motion Models | [read_joint_layout()](execution_backend/sim/scripts/g1_simulation.py) supplies the ordered G1 joints and limits for checkpoint compatibility checks and mask diagnostics. |
| Execution Backend | Evaluation | [ReplayScene and CameraView](execution_backend/sim/scripts/scene_renderer.py) support pose-size validation, named-joint reconstruction and rendering. Open a renderer, call `set_pose()` once per snapshot, then `body_pose(name)` for world position and rotation snapshots and `render()` for each view. |
| Robot Control | Evaluation | [load_configuration()](robot_control/sonic/scripts/config.py) prepares SONIC settings. [open_sim_session()](robot_control/sonic/scripts/sim_session.py) owns controller lifetime and exposes `wait_initialized()`, `enter_control()`, `enable_streaming()`, `check_running()` and session `send_reference(window)`. Evaluation's native planner route uses the same session's `send_planner_command(mode, movement, facing, speed)`. |
| Robot Control | Data Collection replay | The [reference stream](robot_control/sonic/scripts/reference_stream.py) exposes `open_reference_stream()` and publisher `send_reference(socket, ...)` for an already-running tracker. Replay and Evaluation use its `CONTROL_HZ` timing constant. |

Evaluation's current callers are operators and its own Web console. See the [Evaluation README](evaluation/README.md) for entry points. Teleoperation's planned output is described above.

## What crosses the boundaries

| Interface | Meaning in the Foundation |
|---|---|
| Dataset | File-based, versioned data contract. Measured joint motion and pre-SONIC reference motion have distinct meanings. A consumer selects the fields and record types required by its task. |
| Motion reference | A timed, named joint trajectory. The current policy's window carries `joint_names`, `joint_pos_rad`, `joint_vel_rad_s`, `root_quat_wxyz` and `first_frame`. The root quaternion describes the target orientation. Robot Control handles tracker-specific ordering and transport. |
| Current robot state and control command | State is measured feedback. LowCmd is the controller's requested actuation. The Backend applies the command and publishes feedback. Recorded command targets and measured joint positions remain separately identifiable. |
| Observation-related information | Backend exposes reusable measurements such as joint positions, velocities, root pose and visitor pose. Motion Models selects fields and constructs its history and tensors. The current Sim runner passes fields in process; future Real sensing may publish corresponding topics. |
| Status | Each module reports its own state. For example, Robot Control reports tracker readiness and Evaluation records trial phase. Consumers collect the status they need. |

## Supporting directories

| Location | Purpose |
|---|---|
| [docker/](docker/README.md) | Shared runtime infrastructure. `config/config.yaml` describes the SONIC image, interpreter, mounts, GPU, network and display. `run_files/run_sonic.sh` opens the workspace shell using runtime management in Execution Backend. Module launchers own the actual training, control and evaluation tasks. DDS settings live in Backend; tracker settings live in Robot Control. |
| [third_party/](third_party/README.md) | Git submodules pinned by the workspace. `GR00T-WholeBodyControl/` provides SONIC, MuJoCo assets and the SDK bridge. `ardy/` provides the official ARDY interactive demo launched by Motion Models. The [dependency register](third_party/README.md) documents origin, local changes, provisioning and maintenance rules. First-party adapters belong in the owning module. Model weights, built binaries and local Docker images require separate provisioning. |
| [common/](common/README.md) | Shared helpers without module knowledge: `WORKSPACE_ROOT`, `read_yaml_config()`, `read_json()`/`write_json()` and `use_sonic_python()`. Every module may import `common`; `common` imports no workspace module. Module-specific knowledge stays with its owner and is reached through the interfaces above. |
| [automation/](automation/README.md) | Development tooling, not a robot module. A Slack bot passes the owner's tasks to a sandboxed Codex developer, runs the container tests, opens pull requests and asks Claude Code to review them. It imports only `common`, runs workspace commands as subprocesses, and no workspace module imports it. |
| Module-local directories | `scripts/` holds implementation, `run_files/` shell entry points, `tests/` tests, and `config/` user-editable defaults. Data Collection also preserves original recipes in `configs/`. `motion_models/outputs/` holds training artifacts; `evaluation/outputs/` holds trial evidence. |
| Local editor files | `.vscode/` and `vscode_ext.sh` are workstation preferences ignored by Git. |

## Current integration details

The boundaries above describe ownership. Some current launch paths still know about another component's setup. The trial runner supplies PyTorch seed/thread settings and a bootstrap directory. The Web console invokes checkpoint discovery in a Docker process. The training launcher reads MLP100 initialization weights from `motion_models/priors/`, and scripted evaluation reads a standing clip from `evaluation/assets/standing/`. Both are provisioned outside Git. These are dependencies to account for when reproducing the Foundation on another machine.

In the scripted [handshake sequence](evaluation/experiments/handshake_sequence_v1/README.md), Evaluation schedules a Motion Models wave and a measured right-arm reference on one timeline. Both sources use Robot Control's existing named trajectory window and Execution Backend's measured G1 state. Evaluation records the masked observation, the target indexed from the latest publication, and consecutive measured poses for handoff inspection.
