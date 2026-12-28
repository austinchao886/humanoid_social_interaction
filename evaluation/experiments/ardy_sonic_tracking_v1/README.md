# Experiment R — tracking Q25 with SONIC in MuJoCo

Code 706350e on main 1bd1354. The [original Q25](../ardy_partial_velocity_v1/README.md)
is a 10 s seed 42 crossing (25% velocity prediction, ARDY e706e27).
The original motion.npz SHA-256 is
`3229a6b79539af44fdd0cb914c6f605aad581a9c0a36db6fcfb3d50e8111eeb2`.
The three trials consumed the same 50 Hz reference
`990647a0e8f52ff1b900ce4cf582011129aee11be57d3c100cbcb0a29700e817`.
Each launched a fresh native SONIC simulation, vendor b8e92fed, on GPU 0.
The container could not resolve the host worktree Git path for revision
discovery. Revisions were verified on the host. All trials reached CONTROL
and produced complete traces in isolated loopback DDS domain 73.

## Findings

All three completed without triggering the simulator instability guard or
touching the visitor. The arm rose for 41–42% of each trial. Lateral hand
movement decreased below the 5.5 cm activity threshold in all three runs.
The nominal motion already contained only one detected cycle. These trials
test tracking of one saved clip, with no live ARDY inference or hardware.

| Measure | Q25 | R1 | R2 | R3 |
|---|---:|---:|---:|---:|
| Torso to visitor MAE (deg) | 7.25 | 8.95 | 9.48 | 9.23 |
| Final torso heading (deg) | −44.88 | −51.73 | −52.32 | −53.03 |
| Mean absolute roll (deg) | 4.44 | 3.72 | 3.83 | 3.83 |
| Max raised wrist excursion in 1 s (cm) | 8.40 | 4.45 | 4.04 | 3.78 |
| Wrist activity | 24% | 0% | 0% | 0% |
| Joint RMSE (deg) | — | 6.47 | 6.29 | 6.43 |
| Right wrist 3D RMSE (cm) | — | 5.92 | 5.71 | 6.30 |
| Best joint alignment offset (ms) | — | 100 | 100 | 120 |
| Initial distance from origin (cm) | — | 5.32 | 5.79 | 10.82 |
| Peak displacement from trial start (cm) | — | 4.02 | 3.39 | 2.86 |

![Five seconds into the trial](check.jpg)
![World heading, positive to the left](heading.png)
![Right wrist trajectories](wrist.png)

## Measurement conventions

- [Scores](scores.json) exclude the 150 control ticks of warmup. The 50 Hz
  joint and pelvis comparison uses every fourth pre-step pose in the 200 Hz
  footfall trace. The 25 Hz video and social metrics use every eighth pose.
  All timestamps refer to simulation time. No series is shifted or recentered.
- Pelvis orientation uses the relative quaternion angle. Arm and waist joints
  form the upper group. The best joint alignment minimizes RMSE over ±500 ms
  on a shared interior interval. It cannot establish transport latency.
- The plot shows the nominal bearing from the origin. Torso MAE uses the
  bearing from each actual pelvis. Right wrist XYZ is torso-relative. Height
  is world Z relative to the right shoulder. Activity requires a 5.5 cm
  lateral range among samples at least shoulder height minus 10 cm within
  a centered second. Zero activity allows smaller visible gestures.
- Both feet had geometric floor contacts throughout the scored traces.
  Contact speed estimates slip from the horizontal displacement of a local
  contact point on consecutive frames with the same contacting foot geom.
  This measures neither contact force nor load distribution. Pelvis XY is
  unconstrained by the transport. Warmup leaves a variable initial offset.

## Reproduction

From the Linux host workspace root with the pinned vendor, standing clip,
ARDY Python environment and configured simulation images. Use a fresh output
directory and supply the archived Q25 folder including constraints.json.
Preserve existing outputs by using a new worktree for a repeat.

```bash
e=evaluation/outputs/ardy_sonic_tracking_v1
mkdir -p "$e"
cp -r "${Q25_SOURCE:?Set Q25_SOURCE to the archived Q25 motion folder}" "$e/Q25"
~/.local/share/humanoid_motion_ws/ardy/bin/python -m motion_models.scripts.ardy_reference \
  "$e/Q25/motion.npz" "$e/reference.npz" --skill wave_greet
for trial in R1 R2 R3; do
  EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh \
    --config evaluation/experiments/ardy_sonic_tracking_v1/R.yaml | tee "$e/$trial.log"
done
```

Set R1, R2 and R3 to the three printed trial directories, in order.

```bash
bash evaluation/run_files/evaluate_ardy_sonic.sh "$e/Q25" "$e/reference.npz" "$e/report" \
  "${R1:?}" "${R2:?}" "${R3:?}"
```

Each preview.mp4 shows the front and overhead views at matching timestamps.
The presentation montage arranges Q25 and the three recorded trials left to right.
