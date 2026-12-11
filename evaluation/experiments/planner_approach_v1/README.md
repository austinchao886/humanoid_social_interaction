# Static visitor approach with the native SONIC planner

This experiment tests a fresh standing start at 2.00 m and a full walk and stop at 0.90 m. The [near-visitor Teacher probe](../torso30_teacher_v1/README.md) instead starts 0.95 m away from a restored learner stance. It informs the planner heading-frame conversion, not the acceptance result.

## Reproduce

From the workspace root on the Linux simulation host, use the provisioned G1 scene assets, the default `greet26-v1-front` standing clip, the [pinned SONIC image](../../../docker/config/config.yaml) and the local H.264 image listed in the [Evaluation README](../../README.md). Run the command three times with the same [config](config.yaml) and standing clip. Each invocation creates a fresh controller and MuJoCo process in a network-isolated container. No checkpoint, motion model, dataset, manual mode or hardware is used.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_approach_v1/config.yaml
```

The implementation is in the same change as this experiment, based on `40411a16e8b86907fbc5b649ed2447c53e463612`. Run the offline checks at the workspace root with `python3 -m unittest evaluation.tests.test_planner_approach`.

## Procedure and scoring

After the common standing startup, place a fixed visitor exactly 2.00 m forward of the measured pelvis in the horizontal plane. Do not hold or restore physics during the trial. At 50 Hz send native walk commands toward the visitor, slowing as predicted remaining range falls. The prediction subtracts projected closing speed times a braking horizon. Once the prediction reaches the stop buffer, latch native idle for the rest of the trial without corrective steps. The commanded facing is held in the start frame. Neither visitor yaw nor final G1 yaw is scored.

At every physics step, record the horizontal pelvis-to-visitor distance, pelvic planar speed and foot support. A successful run has no visitor contact, non-foot floor contact or fall. After the first idle command the final continuous interval must be at least 2 s with distance in 0.85–0.95 m inclusive, both feet supported and pelvic planar speed at or below 0.05 m/s. A brief crossing does not count. The minimum distance is taken across the entire run. A failed hold is classified as overshot if the trace went inside 0.85 m, did not reach if it never entered the band, or did not settle otherwise. Collision and fall are reported separately.

## Evidence

Each run prints its output directory and metrics. Keep the three directories under `evaluation/outputs/` separate.

| Artifact | Evidence |
| --- | --- |
| `scenario.yaml`, `backend.yaml`, `bootstrap_source.txt` | Resolved settings and standing clip source |
| `planner_commands.csv` | Timestamped navigation mode, movement, facing and requested speed |
| `executed_trajectory.npz` | Physics-rate poses, velocities, fixed visitor pose, support and contacts |
| `distance.csv`, `distance.png` | Distance trace, with the acceptance band and stop/settle times shown in the plot |
| `planner_metrics.json` | Pass/fail, failure categories, first idle time, settled interval and minimum distance |
| `planner_approach.mp4` | Video rendered from measured poses |

### Initial calibration

All three 12 s runs started at 2.000 m, recorded no collision or fall, and failed to reach the band. The initial configuration used a 0.45 s prediction horizon. The pelvis was still 1.127–1.151 m from the visitor at idle, with instantaneous closing speeds around 0.51–0.54 m/s. The pelvis moved another 0.076–0.171 m toward the visitor by the final sample. The shorter 0.25 s horizon in the current configuration delays idle while retaining measured-speed braking. No other navigation parameter or acceptance check changed.

| Run output under `evaluation/outputs/` | First idle (s) | Gap at idle (m) | Minimum (m) | Final (m) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `planner_approach_20261211T014350524940Z` | 2.24 | 1.151 | 0.957 | 0.980 | Did not reach |
| `planner_approach_20261211T014452048939Z` | 2.30 | 1.141 | 0.974 | 0.999 | Did not reach |
| `planner_approach_20261211T014553775657Z` | 2.30 | 1.127 | 0.995 | 1.051 | Did not reach |

### Acceptance at the 0.25 s horizon

All three independent 12 s MuJoCo runs passed. Each started at 2.000 m to displayed precision and recorded no collision or fall. The source was this task worktree before commit, based on the commit above, with SONIC gitlink `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`, image `social-motion/sonic:196f27c-workspace-v3` and loopback-only simulation DDS. All repeats used the same clip and startup procedure. Free settling does not yield bit-identical measured states. At the first navigation command, pelvis height was 0.783–0.785 m and world X was 0.024–0.061 m. The visitor was placed from each measured start, then stayed fixed.

| Repeat | First idle (s) | Gap at idle (m) | Minimum (m) | Final (m) | Terminal settled interval (s) | Duration (s) | Evidence |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 1 | 2.96 | 1.004 | 0.928 | 0.947 | 9.950–12.000 | 2.050 | [Metrics](evidence/run_1/planner_metrics.json), [curve](evidence/run_1/distance.png), [video](evidence/run_1/planner_approach.mp4), [raw](evidence/run_1/) |
| 2 | 2.58 | 0.984 | 0.861 | 0.874 | 3.585–12.000 | 8.415 | [Metrics](evidence/run_2/planner_metrics.json), [curve](evidence/run_2/distance.png), [video](evidence/run_2/planner_approach.mp4), [raw](evidence/run_2/) |
| 3 | 3.12 | 0.987 | 0.885 | 0.915 | 4.235–12.000 | 7.765 | [Metrics](evidence/run_3/planner_metrics.json), [curve](evidence/run_3/distance.png), [video](evidence/run_3/planner_approach.mp4), [raw](evidence/run_3/) |

The host directories were `planner_approach_20261211T014744415377Z`, `planner_approach_20261211T014846882916Z`, and `planner_approach_20261211T014948926762Z`, respectively. The archived copies include all 600 planner commands and 2,401 physics-rate samples per run. Recomputing distance from recorded XY positions and re-scoring the raw samples reproduced the report. The native controller recorded planner motion on all three runs. All three normal entry invocations exited successfully and wrote H.264 MP4s.

This is evidence for one stationary frontal setup. Repeat 1 had only 0.05 s of margin over the required hold and finished 3 mm inside the far edge. Repeat 2 came within 11 mm of the near edge. No moving visitor, heading performance, or hardware behavior was tested.
