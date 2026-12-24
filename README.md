# Humanoid Motion Workspace

Train and evaluate a Unitree G1 in MuJoCo using the GEAR SONIC whole-body controller. The current model supports `wave_greet` and `beckon`. It can switch gestures while a simulated visitor moves or turns. Teleoperation and real-robot execution are planned.

## Run a simulation

From the workspace root on the Linux workstation, list the scenarios. After setting up the [Evaluation prerequisites](evaluation/README.md#before-running-a-trial), run one.

```bash
bash evaluation/run_files/evaluate.sh --list-scenarios
bash evaluation/run_files/evaluate.sh --scenario turn_in_place
```

The runner prints a trial directory under `evaluation/outputs/` containing the measured trajectory, wrist scores and video. To select a checkpoint and control the visitor yourself, [open the Web console](evaluation/README.md#open-the-web-console).

## Find your starting point

| Task | Guide |
|---|---|
| Validate a dataset or replay a recorded episode | [Data Collection](data_collection/README.md) |
| Train a checkpoint or run offline inference | [Motion Models](motion_models/README.md) |
| Start MuJoCo or operate SONIC manually | [Sim Backend](execution_backend/sim/README.md) · [Robot Control](robot_control/README.md) |
| Understand the six modules, their APIs and data flow | [Architecture](ARCHITECTURE.md) |
| Reuse a shared helper (workspace root, YAML, JSON, SONIC interpreter) | [Common](common/README.md) |
| See the current goal, state and next steps | [Status](STATUS.md) |
| Find out why something was decided, or what was tried | [Decisions](DECISIONS.md) |
| Make a change and prepare it for review | [Agent workflow](AGENTS.md) |
