# Partial velocity forecasts for ARDY

Run01 at fcae08e compares [O](../ardy_online_visitor_v1/O.yaml), [Q25](Q25.yaml),
[Q50](Q50.yaml), [Q75](Q75.yaml) and [P](../ardy_velocity_visitor_v1/P.yaml).
All use the same 10 s left-to-right crossing, right-hand prompt, seed 42,
ARDY e706e27 G1 Horizon52, 25 Hz, 10 denoising steps and guidance [2, 2].
The three Q settings scale the XY velocity inferred from consecutive observations
before computing predicted bearings. The first window assumes zero velocity.
Every case commits up to 12 frames per update, keeping up to 52 history frames.
O and P reproduced every original trajectory array exactly.

## Results

| Scale | Pelvis MAE | Torso MAE / p95 | Final torso | Mean absolute roll | Right wrist activity | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| O 0% | 11.39° | 11.78° / 21.10° | −36.55° | 2.85° | 23.2% | 0 |
| Q25 | 8.91° | 7.25° / 14.58° | −44.88° | 4.44° | 24.0% | 1 |
| Q50 | 5.79° | 4.38° / 8.28° | −52.05° | 5.42° | 18.8% | 1 |
| Q75 | 2.62° | 5.03° / 14.80° | −58.29° | 5.82° | 8.4% | 1 |
| P 100% | 1.27° | 8.80° / 26.79° | −71.59° | 6.38° | 9.6% | 1 |

![Heading over time](heading.png)
![Synchronized views at 5 seconds](check.jpg)

Q50 minimized mean and p95 torso error. Q25 finished closest to the −45°
target and preserved activity near O. Mean absolute roll increased with scale.
O had the lowest roll and was the owner's visual preference over P.
No tested setting produced continuous wave cycles. This single seed and path
do not establish naturalness or robustness across scenarios.

[Full scores](comparison.json) use [the same metrics as P](../ardy_velocity_visitor_v1/README.md).
All 105 updates fit their simulated compute budgets on an RTX 3090.
O ran first, so timing includes different startup costs. The simulated clock
excludes model loading, text encoding, live I/O and rendering. No physics
stepping or SONIC controller.

## Reproduce

Run from the Linux host workspace root with cached weights and replay image.
Use a fresh run directory. The comparison checks identical visitor samples,
replan frames and the forecast bearings for each prediction scale.

```bash
p=ardy_partial_velocity_v1
m=motion_models/outputs/$p/run02
e=evaluation/outputs/$p/run02
d=evaluation/experiments/$p
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_online_visitor_v1/O.yaml "$d"/Q{25,50,75}.yaml \
  evaluation/experiments/ardy_velocity_visitor_v1/P.yaml --output "$m"
for c in O Q25 Q50 Q75 P; do
  bash evaluation/run_files/kinematic_replay.sh --trajectory "$m/$c/motion.npz" --output "$e/$c"
done
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion "$m" --replay "$e" --partial
```

The five preview.mp4 files use matching timestamps. The heading plot uses
target_deg, pelvis_deg and torso_deg in each kinematics.npz.
