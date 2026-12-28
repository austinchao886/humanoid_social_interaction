# Following a moving visitor with the native SONIC planner

G1 faced the visitor within 15° throughout all 12 reception trials. It resumed following after stops
and stepped back when the visitor approached. **Distance still leaves the 0.80–1.00 m band briefly.**
All 12 completed the full safety checks with no fall, visitor contact, stand contact or non-foot
floor contact. None passed the strict continuous-distance check. This is simulation evidence only.

## Evidence on the simulation server

The archive is at `~/Documents/humanoid_experiment_evidence/planner_follow_v1/`.
Paths below are relative to that directory. To verify all archived files on the server, run
`cd ~/Documents/humanoid_experiment_evidence/planner_follow_v1 && sha256sum -c SHA256SUMS`.
The archive includes the original trial settings, 200 Hz ground truth, planner commands,
plots and recorded media. The trial links in the table below open the text metrics in Git.

## What to watch

- Distant start, run 2 (`evidence/visit_2/planner_approach.mp4`) · See 9 s for a visitor moving
  toward G1, 16 s for moving away, 23 s for a restart and 29–43 s for lateral tracking.
  At **26.00 s** the visitor stops with 0.963 m separation. At **26.14 s** the controller requests
  reverse motion at 0.897 m. The pelvis keeps moving forward until **26.77 s** (0.722 m).
  Separation returns to the band at 27.225 s and reaches 0.902 m at 28 s. Command direction
  alone does not tell us when the body actually brakes.
- Near start, run 2 (`evidence/near_2/planner_approach.mp4`) · G1 starts within range.
  Watch the first restart at 10 s, backing away from the visitor at 17 s and both lateral
  directions from 24 s. The only miss is during the first departure at 4.25–4.49 s.
- Lower cap, distant run 1 (`evidence/visit_limited_1/planner_approach.mp4`) · A left-to-right
  reversal at 32 s still leads to 0.726 m at 32.67 s.

## Results

The command cap is a requested speed. Pelvis speed varies within a step. Each row pools three
independent starts per path. The two settings differ only in the cap. A comparison of six runs
per setting favors keeping 0.26 m/s for the next review. The lower cap did little to improve the
closest pass and increased the largest lag. Three repeats per path cannot establish a reliable
difference between settings.

| Cap | Start | Tracking samples | Both in range | Mean absolute distance error | Tracking distance range | Peak facing error |
|---|---|---:|---:|---:|---:|---:|
| 0.26 m/s | Distant | 20,403 | 94.01% | 4.02 cm | 0.722–1.024 m | 11.75° |
| 0.26 m/s | Near | 21,603 | 98.93% | 3.13 cm | 0.7997–1.030 m | 10.37° |
| 0.22 m/s | Distant | 20,403 | 93.28% | 4.36 cm | 0.726–1.096 m | 12.05° |
| 0.22 m/s | Near | 21,603 | 97.83% | 3.21 cm | 0.774–1.018 m | 9.04° |

At 0.26 m/s, 40,552 of 42,006 tracking samples (96.54%) met both criteria. Mean separation was
0.895 m and mean absolute distance error was 3.56 cm. At 0.22 m/s the corresponding results
were 40,167 of 42,006 (95.62%), 0.900 m and 3.77 cm. The 0.26 m/s runs finished at 0.874–0.912 m.

The server plots are `visit.png` and `near.png` for 0.26 m/s, and
`visit_limited.png` and `near_limited.png` for 0.22 m/s.

### Individual runs

The corresponding server folders under `evidence/<trial>/` hold the raw measurements.
The six 0.26 m/s trials include `executed_trajectory.npz` and `planner_approach.mp4`.
The lower-cap archive includes the reversal video above. Peak facing error includes initial acquisition.
The distance range, mean absolute error (MAE), joint coverage and longest continuous miss use
the tracking window. Excursions are counted even when a rounded distance reads 0.800 m.

| Trial | Start (m) | First hit (s) | Range (m) | MAE (cm) | Peak (°) | Both | Longest miss (s) | End (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [near 1](evidence/near_1/) | 0.884 | 0.000 | 0.7997–0.9920 | 2.61 | 9.36 | 99.89% | 0.040 | 0.874 |
| [near 2](evidence/near_2/) | 0.864 | 0.000 | 0.8020–1.0091 | 2.99 | 10.37 | 99.32% | 0.245 | 0.874 |
| [near 3](evidence/near_3/) | 0.867 | 0.000 | 0.8037–1.0302 | 3.78 | 9.83 | 97.58% | 0.870 | 0.912 |
| [near_limited 1](evidence/near_limited_1/) | 0.899 | 0.000 | 0.8019–1.0114 | 2.82 | 7.22 | 99.22% | 0.280 | 0.867 |
| [near_limited 2](evidence/near_limited_2/) | 0.890 | 0.000 | 0.8092–1.0094 | 3.18 | 9.04 | 99.38% | 0.225 | 0.914 |
| [near_limited 3](evidence/near_limited_3/) | 0.884 | 0.000 | 0.7737–1.0178 | 3.63 | 8.54 | 94.90% | 0.985 | 0.905 |
| [visit 1](evidence/visit_1/) | 1.954 | 5.060 | 0.7668–1.0161 | 3.68 | 9.95 | 95.94% | 0.525 | 0.891 |
| [visit 2](evidence/visit_2/) | 1.968 | 4.675 | 0.7217–1.0038 | 3.95 | 11.75 | 93.25% | 0.905 | 0.891 |
| [visit 3](evidence/visit_3/) | 1.958 | 3.390 | 0.7857–1.0244 | 4.43 | 10.18 | 92.82% | 0.670 | 0.885 |
| [visit_limited 1](evidence/visit_limited_1/) | 1.962 | 4.475 | 0.7264–1.0249 | 4.87 | 9.67 | 91.44% | 0.860 | 0.906 |
| [visit_limited 2](evidence/visit_limited_2/) | 1.973 | 4.640 | 0.7778–1.0445 | 3.54 | 12.05 | 95.71% | 0.580 | 0.863 |
| [visit_limited 3](evidence/visit_limited_3/) | 1.945 | 4.135 | 0.8002–1.0962 | 4.66 | 10.62 | 92.69% | 1.485 | 0.896 |

<details>
<summary>Host runs under evaluation/outputs/</summary>

| Evidence | Directory |
|---|---|
| near_1 | `planner_approach_20261228T205759428109Z` |
| near_2 | `planner_approach_20261228T205848340070Z` |
| near_3 | `planner_approach_20261228T205849253427Z` |
| visit_1 | `planner_approach_20261228T205759005564Z` |
| visit_2 | `planner_approach_20261228T205759943205Z` |
| visit_3 | `planner_approach_20261228T205848798230Z` |
| near_limited_1 | `planner_approach_20261228T210158132466Z` |
| near_limited_2 | `planner_approach_20261228T210233765831Z` |
| near_limited_3 | `planner_approach_20261228T210234689573Z` |
| visit_limited_1 | `planner_approach_20261228T210157700867Z` |
| visit_limited_2 | `planner_approach_20261228T210158628864Z` |
| visit_limited_3 | `planner_approach_20261228T210234280817Z` |

</details>

## Reproduce

From the workspace root on the [provisioned Linux simulation host](../../README.md#before-running-a-trial),
use source `8e65154a546cf2b1c9ee67c17e544d921fe4af4c`. The first comparison used `2df7e24f2075b8d377491c8dc4a9288b5b8483c1`.
The second commit adds only two YAML files. The final source manifest also covers the expanded
offline tests added with this report. Check it on the PR branch. These simulations used the
`greet26-v1-front` bootstrap, the workspace's `social-motion/sonic:196f27c-workspace-v3` image,
SONIC `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`, isolated loopback DDS and the
[reception scene](../reception_v1/README.md). No learned approach checkpoint is needed.

```bash
sha256sum -c evaluation/experiments/planner_follow_v1/source.sha256
bash automation/run_files/run_tests.sh
for config in visit near visit_limited near_limited
do
    for repeat in 1 2 3
    do
        bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/planner_follow_v1/${config}.yaml"
    done
done
```

Each command creates a new `evaluation/outputs/planner_approach_<timestamp>/` directory. Some
runs overlapped on the host's two RTX 3090s, with independent containers. Wall-clock scheduling
and free settling vary. The worktree's Git metadata was outside the container mount so the launcher
printed a Git diagnostic. File digests on the host matched the branch, the native logs recorded
`planner_motion`, and all twelve simulations reached their specified durations. A successful command
means the run and video finished. Check `planner_metrics.json` for behavioral acceptance.

## Method

[VisitorFollower](../../scripts/visitor_following.py) receives the measured pelvis position and velocity,
torso yaw and visitor position at 50 Hz. It estimates visitor velocity from consecutive samples,
smooths step oscillation, predicts relative separation 0.33 s ahead and adds the visitor's radial
speed to the distance correction. It can back away with the torso facing forward. Small differences
between the start and stop thresholds reduce repeated stepping. It holds the command for up to
0.18 s between updates unless it has to stop, resume or reverse. Facing uses the visitor bearing,
its rate of change and the measured torso error. Commands use SONIC's planner entry frame.
Only the simulator reads the visitor trajectory. The controller has no future path or stop times.

- **Distant start** · [visit](visit.yaml) and [visit_limited](visit_limited.yaml).
  The visitor starts at world X = 2 m. G1 has 9 s to approach. The visitor comes closer
  at 0.125 m/s from 9–13 s, backs away at 0.15 m/s during 16–20 and 23–26 s, then moves
  left, right and left at 0.16 m/s during 29–32, 32–38 and 40–43 s. Gaps are stops.
- **Near start** · [near](near.yaml) and [near_limited](near_limited.yaml).
  The visitor starts at X = 0.93 m and backs away at 0.10 m/s during 3–7 and 10–14 s,
  comes closer at 0.10 m/s during 17–21 s, then moves right and left at 0.14 m/s during
  24–27 and 27–33 s. Scoring starts at 0 s and includes the final three seconds at rest.
- **Scoring** · At 200 Hz, a hit requires both horizontal pelvis-to-visitor distance in
  [0.80, 1.00] m and absolute torso yaw error to the visitor bearing ≤ 15°. Coverage counts
  all samples from the fixed start through the last sample, including stops, reversals and
  restarts. No reset occurs at a change of direction. A strict pass requires every tracking
  sample and the full run's safety checks to pass. First hit includes the initial approach.
  The earlier [static test](../planner_approach_v1/README.md) retains its distinct terminal hold criteria.
- **Checks** · Recomputing distance and wrapped yaw error from measured XY and torso yaw in
  `ground_truth.csv.gz` reproduced the scores. The timestamps, poses, collision flags, command
  counts and speed limits were checked against the recorded trajectory, scenario and 50 Hz commands.
  Plots zoom in on the tracking band. The recordings include the entire approach.

These trials cover slow, scripted translations on a clear floor with an initially frontal, simulated
visitor. The visitor's yaw is fixed. The results do not establish tracking at typical walking speeds,
with noisy perception, at other starting bearings, through a policy handoff or on hardware.
