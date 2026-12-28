# Experiment O — current-position tracking

[Experiment L](../ardy_dynamic_visitor_v1/README.md) supplies the full crossing.
[O](O.yaml) samples the same simulated visitor every 12 frames (480 ms),
holds the observed bearing for a 52-frame ARDY window and keeps only the
first 12 frames (10 at the end). It conditions the next step on up to 52
previously committed frames. The world XY root target stays zero.
The simulator knows the visitor track. Only the current XY sample reaches
the planner at each step. The replay target follows the actual visitor
between updates. [Commands and timing](updates.json) record the held bearings.

Both cases use ARDY e706e27 G1 Horizon52, 25 Hz, 250 frames, seed 42 set once
per case, the same right-hand prompt, CFG [2,2] and 10 denoising steps.
Replanning changes the random draws and conditioning history. This single
paired scenario cannot isolate the effect of lookahead alone.

## Result

| Measure | L | O |
|---|---:|---:|
| Torso absolute bearing error, mean / p95 (deg) | 2.92 / 6.56 | 11.78 / 21.10 |
| Mean absolute roll / pitch (deg) | 2.05 / 6.32 | 2.85 / 4.68 |
| Right wrist activity | 49.2% | 23.2% |
| Complete cycles | 4 | 0 |
| Peak joint speed (rad/s) | 5.71 | 15.83 |
| RMS joint jerk (rad/s³) | 244.3 | 595.3 |

![Heading and absolute bearing error](heading.png)

![L left and O right at 1, 5 and 9.12 seconds](frames.jpg)

At 5 s the visitor is ahead. L faces 3.0° left and O faces 15.2° left.
O ends at −36.55° for a −45° target. Its best offline alignment hits
the +0.8 s search limit, so the lag is poorly resolved. This statistic
does not measure system latency. O's peak speed occurs at the right wrist
roll entering frame 228, a replan boundary. Joint speed and jerk use raw
first and third differences over all 29 joints at 40 ms intervals.
Roll and pitch use world-frame torso ZYX angles. See [scores](comparison.json)
and [activity definitions](../ardy_dynamic_visitor_v1/README.md).

On RTX 3090, all 21 steps fit their respective 480 or 400 ms budgets.
Synchronized constraint creation through qpos conversion averaged 116.5 ms
(p95 124.1 ms, max 199.9 ms). Model loading, prompt encoding, observation,
rendering and transmission are excluded. The simulation clock pauses for
inference. There is no live scheduling, physics stepping or SONIC controller.

## Reproduce

Use code at 4fd5908 on a Linux GPU host with cached ARDY weights and the
replay image. From the workspace root, choose a fresh run name.
The measured pair is run01. Its L trajectory matches the original L exactly.
A second inference at 4fd5908 (run02) reproduced every array in both motion files.

```bash
p=ardy_online_visitor_v1
run=run03
m=motion_models/outputs/$p/$run
e=evaluation/outputs/$p/$run
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true \
  bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/$p/O.yaml evaluation/experiments/ardy_dynamic_visitor_v1/L.yaml \
  --output "$m"
for c in O L; do
  bash evaluation/run_files/kinematic_replay.sh --trajectory "$m/$c/motion.npz" --output "$e/$c"
done
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion "$m" --replay "$e"
```

The two preview.mp4 files share timestamps. The presentation montage places L
on the left. The plot uses target_deg and torso_deg from kinematics.npz above
and the absolute error from the generated pelvis to visitor XY below.
