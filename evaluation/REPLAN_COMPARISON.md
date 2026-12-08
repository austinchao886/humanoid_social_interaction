# Fixed-checkpoint replan comparison

The previous 2,400-step checkpoint is frozen at SHA-256 `9ab0c09ec0e389bc493b322a00180582afdb9ab02f7bcac262ec6d80fef2280a`. The [preceding experiment](../motion_models/APPROACH_LEFT_BRAKE_RESULTS.md) describes its training. This experiment changes the inference period only after the defined branch. The observation mask, weights, 50 Hz policy clock, visitor trajectory and 5 Hz publication cadence stay fixed. A skipped inference sends the remaining cached trajectory.

## Paired design

We recorded two independent live learner prefixes per route. Each includes the streaming warmup and every 200 Hz MuJoCo integration state through the decision. The branch is at 4.60 s for yielding and 2.60 s for retreat. The last common plan was generated 0.20 s earlier. Fork fingerprints include the complete MuJoCo integration state, measured model inputs, observation history and the existing plan and rates. The native tracker receives the measured prefix in a separate isolated process for every branch. Controller buffers and DDS timing are process-local.

Each prefix supplies one primary 0.2 s rollout, one 0.4 s rollout and an additional 0.2 s repeat. The two 0.2 s branches produce bit-identical first plans in all six pairs. Their physical outcomes quantify run-to-run variability. The two prefix groups use different branch order. The six donor runs are excluded from the primary rates. The Native Teacher trajectories are the original independent physical demonstrations on the same visitor schedule.

## Autonomous outcomes

| Route | First step, 0.2 s | First step, 0.4 s | First step, 0.2 s repeat | Full route, 0.2 s / 0.4 s / repeat |
|---|---:|---:|---:|---:|
| Yield left | 0/2 | 0/2 | 0/2 | 0 of 2 / 0 of 2 / 0 of 2 |
| Retreat and stop | 0/2 | 1/2 | 1/2 | 0 of 2 / 0 of 2 / 1 of 2 |
| Yield right | 0/2 | 0/2 | 0/2 | 0 of 2 / 0 of 2 / 0 of 2 |

The standard initial-stance, contact, pelvis and directed foot-landing checks apply. Initial left/right pelvis thresholds are 0.10 m by 6.12/6.60 s and the foot must land at least 0.03 m along the requested direction. The additional late-step measure searches through the first longitudinal pass or visitor contact. Its time resolution is 0.035 s.

| Route | Start | Period | First-step pelvis / landing (cm) | Qualifying step before encounter (s) | First visitor contact (s) | Full-route failed checks |
|---|---:|---|---:|---:|---:|---|
| Yield left | 1 | 0.2 s | 0.0 / -4.6 | — | 6.97 | no_contact, comfortable, facing, sidestepped, lane_clear, walked_past |
| Yield left | 1 | 0.4 s | 7.2 / 6.0 | 6.28 | — | facing |
| Yield left | 1 | 0.2 s repeat | 0.0 / -8.9 | 6.80 | — | comfortable, facing |
| Yield left | 2 | 0.2 s | 0.0 / 0.0 | — | 7.67 | no_contact, comfortable, facing, sidestepped, lane_clear |
| Yield left | 2 | 0.4 s | 6.5 / 8.5 | 6.31 | — | comfortable, facing |
| Yield left | 2 | 0.2 s repeat | 3.3 / 10.3 | 6.39 | — | comfortable, facing, sidestepped, lane_clear |
| Retreat and stop | 1 | 0.2 s | 5.3 / 0.0 | — | — | comfortable, tracked, settled |
| Retreat and stop | 1 | 0.4 s | 4.9 / 0.0 | — | — | facing, tracked, settled, radial_response |
| Retreat and stop | 1 | 0.2 s repeat | 7.5 / 5.2 | — | — | all passed |
| Retreat and stop | 2 | 0.2 s | 4.3 / 0.0 | — | — | tracked, settled, radial_response |
| Retreat and stop | 2 | 0.4 s | 6.3 / 4.9 | — | — | facing, tracked, settled, radial_response |
| Retreat and stop | 2 | 0.2 s repeat | 5.1 / 0.0 | — | — | comfortable, tracked, settled, radial_response |
| Yield right | 1 | 0.2 s | 4.3 / 7.7 | — | 11.01 | no_contact, comfortable, facing, sidestepped, lane_clear |
| Yield right | 1 | 0.4 s | 3.1 / 0.0 | — | 6.87 | no_contact, comfortable, facing, sidestepped, lane_clear, walked_past |
| Yield right | 1 | 0.2 s repeat | 3.9 / 2.2 | — | 6.51 | no_contact, comfortable, sidestepped, lane_clear |
| Yield right | 2 | 0.2 s | 7.3 / 1.1 | — | 7.21 | no_contact, comfortable, facing, sidestepped, lane_clear |
| Yield right | 2 | 0.4 s | 12.8 / 1.3 | 9.03 | 10.06 | no_contact, comfortable, facing, sidestepped, lane_clear, walked_past |
| Yield right | 2 | 0.2 s repeat | 8.0 / 0.0 | — | 7.39 | no_contact, comfortable, facing, sidestepped, lane_clear |

![Measured lateral displacement](replan_yielding.png)

## First decision and controller variability

The foot column measures the change in the signed separation of the ankle centers predicted by forward kinematics over the first 0.20 s. It isolates the commanded joint and root-orientation geometry. A physical foot landing additionally requires contact and base dynamics. The native command differences below compare the latest 29 joint command angles against the primary 0.2 s run at release.

| Left start | Requested foot separation change, 0.2 / 0.4 s (cm) | Native command RMS difference, repeat / 0.4 s (degrees) |
|---|---:|---:|
| 1 | 1.1 / 8.7 | 1.37 / 1.64 |
| 2 | 0.5 / -5.8 | 4.85 / 2.31 |

## Retreat timing against the native demonstration

Visitor motion starts at 2.50 s and ends at 8.00 s. The gap is the measured XY pelvis-to-visitor distance. Backward speed is signed along the visitor’s course, positive as the robot backs away. The onset measure requires staying at least 3 cm behind the starting pelvis position for 0.20 s. Early and late speeds are net displacement divided by time over 2.50–5.25 and 5.25–8.00 s. Quiet time is the start of the final continuous interval with absolute course speed ≤0.04 m/s for ≥0.60 s after onset. The plotted speed uses a centered 0.40 s difference. A movement onset or quiet interval can be absent.

| Source | 3 cm onset (s) | Early / late backward speed (m/s) | Terminal quiet (s) | Gap at 8 s / final (m) |
|---|---:|---:|---:|---:|
| Native Teacher | 3.24 | 0.115 / 0.099 | 10.02 | 1.085 / 0.924 |
| 0.2 s, start 1 | 2.81 | 0.069 / -0.001 | 13.04 | 0.732 / 0.749 |
| 0.4 s, start 1 | 2.83 | 0.232 / 0.064 | 5.90 | 1.488 / 1.478 |
| 0.2 s repeat, start 1 | 2.91 | 0.067 / 0.018 | 10.16 | 0.793 / 0.872 |
| 0.2 s, start 2 | 2.88 | 0.216 / 0.056 | 8.66 | 1.390 / 1.429 |
| 0.4 s, start 2 | 2.87 | 0.049 / 0.221 | 9.05 | 1.328 / 1.671 |
| 0.2 s repeat, start 2 | 2.88 | 0.015 / 0.084 | 10.18 | 0.860 / 1.535 |

![Retreat speed and distance](replan_retreat.png)

## Interpretation

The 0.4 s branches stepped left independently at 6.28 and 6.31 s, just beyond the 6.12 s deadline. Both cleared the corridor without contact. Both failed the facing check, and the second reached 0.747 m at its closest point. The primary 0.2 s branches both contacted the visitor. The 0.2 s repeats also made late steps, at 6.80 and 6.39 s. Thus the longer period showed potential for left yielding in these two starts, but its isolated effect is uncertain. Every primary and repeat right-yield run contacted the visitor.

All four primary retreats reached the sustained 3 cm onset earlier than the native teacher. Speed modulation and the final distance varied. For example, the first 0.2 s run made effectively no further backward progress during the second half of visitor movement. The first 0.4 s run retreated faster than the teacher early and became quiet along the visitor course before the visitor stopped. The second 0.4 s run accelerated late and ended 1.671 m away. Lateral deviation also contributed to gap errors in both 0.4 s runs.

Keep the current default interval. The two same-period branches had identical first reference plans but different physical outcomes and different native commands at release. First isolate the native controller and DDS timing contribution with the same recorded references and measured history. Use that variability as the baseline for a left-only timing experiment before expanding demonstration coverage.

## Reproduction

Use the [evaluation instructions](README.md#compare-replan-intervals-from-a-measured-start). The experiment host holds 24 native trials and two H.264 comparisons. Under `evaluation/outputs/replan_comparison_v1/`, `summary.json` identifies each trajectory, `pair_checks.json` verifies common fork fingerprints and first-plan equality, and the per-trial CSVs contain time, measured gap, directed pelvis and ankle positions, visitor contact and retreat speed. `pair_1.mp4` and `pair_2.mp4` show both complete sets of primary trials.
