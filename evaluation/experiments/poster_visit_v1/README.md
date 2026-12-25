# Poster visit baseline

This first [ten-skill](../../TEN_SKILLS_V1.md) infrastructure check uses the implementation
in this change based on `347159f14f6068e76bb24cf22d026f43cee21896`. It introduces no policy
or controller changes. The [scene](../../../execution_backend/sim/scenes/g1_poster.xml)
uses provisional layout dimensions. Skill acceptance thresholds remain open.

## Reproduce

From the workspace root on the provisioned Linux simulation host, repeat each command three
times. Use the [standard images, vendor assets and standing clip](../../README.md#before-running-a-trial).
The single gesture uses the default checkpoint, with the same read-only main checkout fallback
as the planner handoff. No gesture-switch dataset is required for a single poster gesture.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_visit_v1/wave.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_visit_v1/planner.yaml
```

- [Wave](wave.yaml) starts like `wave_left`. Hold (1.7, 0.85) to 5 s, translate to
  (1.7, 0) by 8 s, turn from 180° to 0° by 10 s while stationary, resume at 11 s and
  hold (1.7, −0.85) from 14 to 16 s. Check the measured 1.70 m path and 180° turn.
  Inspect `wrist_scores.json` for cycles after 5 s and continuity through the turn.
  This front crossing does not repeat the historical close rear crossing.
- [Planner](planner.yaml) changes only the scene in the [static approach](../planner_approach_v1/README.md).
  Confirm a stationary visitor initially 2 m ahead, then check `planner_metrics.json` for
  the original terminal hold, distance and failure reasons. This trial does not test following.

## Read the evidence

Each invocation creates a fresh directory in `evaluation/outputs/`. Keep `scenario.yaml`,
`backend.yaml`, `trial.json`, the trajectory and the following evidence together.

- `ground_truth.csv` records the initial pose and physics steps after startup. XY offsets
  are world-axis displacements from the pelvis. Distances are horizontal. Facing error is
  visitor bearing minus measured torso yaw, wrapped to ±180°. Target bearing uses the same
  convention. These are diagnostics across the whole trial, including motion onset.
- `visit_metrics.json` includes scene coordinates, travel, facing, minimum clearances,
  peak absolute joint and 3D pelvis changes per physics step with their times,
  fall status from the existing simulator instability check and first event times.
  `safety_passed` requires no fall, visitor or stand contact, non-foot floor contact or
  zone entry. Signed clearance uses the pelvis and visitor center, with the boundary
  counted as entry. This point check can miss limb overlap with the buffer. Physical stand
  contacts are checked separately. Read safety alongside the original skill metrics.
- `wave_beckon.mp4` or `planner_approach.mp4` pairs a third-person tracking view with
  the whole field from above. Review motion continuity and compare the visitor timeline
  with the CSV. A video frame can miss a brief physics contact.

## Results

On 2026-12-25 all six trials completed and passed the common safety checks. The
200 Hz traces contain 3,201 samples per wave and 2,401 per approach, including time zero.
All measured pelvis-to-visitor distances matched the saved poses at their corresponding
physics steps. Each evidence directory contains a losslessly compressed ground-truth CSV,
the measured trajectory, resolved settings and scores. All six H.264 files decoded.
Frames sampled every three seconds showed both camera views. The close camera can crop the
visitor during the wave. Use the overhead panel for the full route. Peak step sizes below
are diagnostics over 5 ms, with no smoothness threshold applied.

| Evidence | Trial ID | Replay | Minimum pelvis clearance (m) | Peak joint step (rad) | Peak pelvis step (mm) |
|---|---|---|---:|---:|---:|
| [wave_1](evidence/wave_1/) | `scripted_20261225T215124765525Z` | [Video](evidence/wave_1/wave_beckon.mp4) | 3.233 | 0.0307 | 1.18 |
| [wave_2](evidence/wave_2/) | `scripted_20261225T215242402563Z` | [Video](evidence/wave_2/wave_beckon.mp4) | 3.241 | 0.0314 | 0.97 |
| [wave_3](evidence/wave_3/) | `scripted_20261225T215357767516Z` | [Video](evidence/wave_3/wave_beckon.mp4) | 3.218 | 0.0241 | 1.22 |
| [planner_1](evidence/planner_1/) | `planner_approach_20261225T215512465692Z` | [Video](evidence/planner_1/planner_approach.mp4) | 2.160 | 0.0364 | 6.20 |
| [planner_2](evidence/planner_2/) | `planner_approach_20261225T215616426209Z` | [Video](evidence/planner_2/planner_approach.mp4) | 2.182 | 0.0396 | 6.07 |
| [planner_3](evidence/planner_3/) | `planner_approach_20261225T215719916131Z` | [Video](evidence/planner_3/planner_approach.mp4) | 2.181 | 0.0379 | 6.41 |

### Wave

The same `masked_wave_beckon_v1` checkpoint (SHA-256
`15f345503c75213cd2cca09f8dc5446b896741e5e5edbd2413dfa2f6dcd6d1be`) produced
11 full cycles in each 5–16 s scoring window. The wrist remained raised by the existing
criterion throughout each window. All three visitor traces matched the 50 Hz interpolated
commands held through each four-step interval, including the pause, 180° turn and restart.
The largest facing errors occurred in the first 45 ms. All three also exceeded the draft
15° target after 5 s. No overall wave acceptance is inferred.

| Run | Sweep (cm) | Longest peak gap across turn (s) | Mean absolute facing (°) | Peak absolute facing (°) | Peak from 5 s (°) |
|---|---:|---:|---:|---:|---:|
| 1 | 26.60 | 0.88 | 8.46 | 24.91 | 19.46 |
| 2 | 26.03 | 0.90 | 8.14 | 25.56 | 18.82 |
| 3 | 25.97 | 0.90 | 8.44 | 24.94 | 20.12 |

### Planner

Two of three passed the original requirement of at least two continuous terminal seconds
at 0.85–0.95 m with both feet supported and planar pelvis speed ≤ 0.05 m/s. Run 1
entered the band but spent the entire last two seconds above it (0.9519–0.9573 m).
All three finished within the broader draft range. The earlier open-floor result was
[3/3](../planner_approach_v1/README.md). These separate batches cannot establish a
scene effect.

| Run | First idle (s) | Minimum (m) | Final (m) | Final facing (°) | Terminal hold (s) | Result |
|---|---:|---:|---:|---:|---:|---|
| 1 | 3.24 | 0.9225 | 0.9573 | −7.20 | 0 | did_not_settle |
| 2 | 2.70 | 0.9106 | 0.9357 | −5.35 | 8.275 | Pass |
| 3 | 3.94 | 0.9059 | 0.9107 | −4.49 | 6.880 | Pass |

Each command exited zero and also logged a Git worktree lookup error. The base revision
above was verified from the host. The runs used the uncommitted implementation in this PR.
