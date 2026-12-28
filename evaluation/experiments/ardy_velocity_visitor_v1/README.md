# Experiment P — velocity prediction

At f5f64af, run01 regenerated [L](../ardy_dynamic_visitor_v1/L.yaml),
[O](../ardy_online_visitor_v1/O.yaml) and [P](P.yaml) on an RTX 3090.
All motion arrays for L and O exactly matched the previous paired run.
P adds only predict_velocity to O. The shared prompt is “A person continuously
waves their right hand to others.” All use ARDY e706e27, G1 Horizon52, seed 42,
10 denoising steps, CFG [2,2] and 250 frames at 25 Hz.

Every 12 frames, O holds the measured bearing. P estimates constant XY velocity
from the two most recent observations and projects frames 0 through 51 relative
to the update. The first update assumes zero velocity. Both commit at most
12 frames and keep up to 52 committed history frames. P has no access to
the visitor's stop time. At 9.12 s its last forecast point is −54.12°.
At 9.60 s both recent samples are stationary and the full forecast is −45°.

## Results

| Measure | [L](L.json) | [O](O.json) | [P](P.json) |
|---|---:|---:|---:|
| Pelvis MAE (deg) | 1.00 | 11.39 | 1.27 |
| Torso MAE / p95 (deg) | 2.92 / 6.56 | 11.78 / 21.10 | 8.80 / 26.79 |
| Mean absolute roll (deg) | 2.05 | 2.85 | 6.38 |
| Right wrist activity | 49.2% | 23.2% | 9.6% |
| Complete cycles | 4 | 0 | 1 |
| Joint jerk RMS (rad/s³) | 244.3 | 595.3 | 495.6 |
| Mean / p95 compute (ms) | — | 124 / 144 | 135 / 181 |

![L, O and P at 5 seconds](check.jpg)
![Torso yaw and absolute tracking error](heading.png)
![P pelvis and torso yaw](pelvis.png)

P tracks the visitor closely at the pelvis. The torso turns farther right
starting around 4 s. At the final frame the target is −45°, the pelvis
−49.26° and torso −71.59°. Improved root tracking alone did not restore
L's gesture quality. One seed and crossing do not establish generality.

Pelvis MAE uses the target from the fixed origin. Torso MAE uses the bearing
from the generated pelvis. [Comparison](comparison.json) uses the
[O metrics](../ardy_online_visitor_v1/README.md). Both online cases met
21/21 compute budgets. Timing excludes setup, encoding, rendering and I/O.
P ran first, so cold-start costs can differ. This is a simulated clock with
kinematic replay only. No SONIC controller or physical stepping was used.

## Reproduce

From the Linux host workspace root with cached weights and the replay image,
choose a fresh run name. Each preview.mp4 shares the same timestamps.

```bash
p=ardy_velocity_visitor_v1
run=run02
m=motion_models/outputs/$p/$run
e=evaluation/outputs/$p/$run
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true \
  bash motion_models/run_files/ardy_inference.sh --config \
  evaluation/experiments/$p/P.yaml evaluation/experiments/ardy_online_visitor_v1/O.yaml \
  evaluation/experiments/ardy_dynamic_visitor_v1/L.yaml --output "$m"
for c in L O P; do
  bash evaluation/run_files/kinematic_replay.sh --trajectory "$m/$c/motion.npz" --output "$e/$c"
done
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion "$m" --replay "$e" --include-prediction
```
