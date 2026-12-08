# Everyday approach readiness

The fixed approach checkpoint passed 0 of 12 simulated everyday encounters. A stationary visitor directly ahead at 2 m was the simplest failure. G1 finished at 1.989 m and 1.976 m. In all four mutual-approach trials the visitor closed 0.533 m, while G1's own net radial movement during the visitor's approach was away. None of the eight far-start trials entered the 0.80–1.00 m band at any time. No run contacted the visitor. These results do not support proceeding to skill switching on the assumption that autonomous approach is working.

| Scenario | Start | Final separation, repeats 1 / 2 | Facing P95, repeats 1 / 2 | Scored time in distance band |
|---|---|---:|---:|---:|
| G1 approaches a stationary visitor | 2.0 m, 0° | 1.989 / 1.976 m | 11.3 / 44.8° | 0 / 0% |
| G1 approaches an offset stationary visitor | 1.8 m, −43° | 1.903 / 1.731 m | 44.6 / 34.2° | 0 / 0% |
| Both approach, visitor then stops | 2.0 m, 0° | 2.144 / 1.965 m | 66.2 / 88.3° | 0 / 0% |
| Both approach from an offset, visitor then stops | 1.8 m, −43° | 1.602 / 1.907 m | 72.9 / 54.7° | 0 / 0% |
| Hold an initial comfortable distance | 0.9 m, +14° | 0.890 / 1.057 m | 30.2 / 39.8° | 100 / 56% |
| Follow a visitor walking away | 0.9 m, +14° | 1.409 / 1.449 m | 64.4 / 50.7° | 9 / 5% |

During the 5 s cooperative approach the signed robot contribution to closing distance was −0.568 / −0.357 m head-on and −0.215 / −0.420 m on the oblique route. Negative values mean increasing separation through the robot's own movement. The follow visitor traveled 0.369 m. In one near hold, distance tracked successfully throughout the scored interval and the run failed only on facing.

![Measured separation over time](distance.png)

![Measured facing error over time](facing.png)

## Conditions and scoring

Two fresh native simulations were run per case through the normal evaluation entry point. All used checkpoint `motion_models/outputs/approach_native_round1/final.pt`, SHA-256 `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`, and the [PR #15 cached-heading runtime](https://github.com/austinchao886/humanoid_social_interaction/blob/5e66b59b284baab9ff29124c91cfac11c22326de/evaluation/experiments/approach_cached_heading_v1/README.md). The native executable SHA-256 was `09534d02d8b8bc62cd1831cd86b64652fb0ab6fa43136fdc00d925fbf6221a09`. Each trial used direct model pelvis yaw, a 0.4 s decision period, 0.2 s publication and preserved cached heading. The native receiver processed all expected windows, preserved each cached suffix and recorded zero skill-phase heading resets. The experiment used the existing model weights and collected no training data.

The near cases use workspace pilot family g; the oblique far cases use family h. Frontal cases set the initial range and bearing to 2 m and 0°. For mutual approach the visitor begins moving immediately, ramps up to 0.13 m/s, decelerates, stops at 5 s and stays still for the rest of the trial. There is more than 1.25 m of space to the original G1 position even at the visitor's endpoint. The input changes the visitor geometry and timing, leaving the checkpoint, robot observation and native control settings fixed. This small suite does not measure a population success rate.

The workspace pilot thresholds include tracking within 0.80–1.00 m at least 75% of scored time, staying in band for the final 2 s, keeping at least 0.75 m throughout, and facing P95 ≤15°. The original turn, response and contact checks also apply. Tracking is scored from 7 s on far starts and 3 s on near starts, preserving the original pilot's settling allowance for each distance. For mutual approach, the default pilot response rewards retreat. This assessment replaces that check with at least 0.12 m of net robot-side closing while the visitor is approaching. It measures each body's displacement projected onto the midpoint line of sight in 0.1 s bins, including visitor speed above 0.02 m/s for the incoming interval. This criterion distinguishes the two movers. All raw workspace checks remain available in the [full per-run results](summary.json). The four mutual runs also failed the distance criteria independently of this response check.

## Reproduction

Follow the PR #15 recipe above to provision the isolated native executable, evaluation runtime, checkpoint and standing clip. The workspace source includes `evaluation/scripts/{run_daily_approach,assess_daily_approach}.py` and the evaluation change from the original [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/abe5cc0/evaluation/experiments/approach_daily_v1/runtime.patch), which admits these ordinary pilot geometries through the existing direct-yaw evaluation option. Configure `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP` as in PR #15. From the Linux runtime root run:

```sh
out=evaluation/outputs/approach_daily_replay
for case in static_front static_oblique mutual_front mutual_oblique near_hold follow; do
  for repeat in 1 2; do
    python3 -B -m evaluation.scripts.run_daily_approach "$out" "$case" "$repeat" || exit 1
  done
done
```

In the pinned SONIC Python environment, run `python -m evaluation.scripts.assess_daily_approach "$out"` from the same runtime root. The canonical host archive is `evaluation/outputs/approach_daily_v1/`; the summary records each trial directory with its native log, raw MuJoCo trajectory and H.264 replay. The bundle contains the exact scenario inputs, 200 Hz traces, native packet audits and both figures. Verification includes 20 evaluation tests, 3 Motion Model tests, all 12 end-to-end rollouts and eight signed radial-motion checks across two bearings.
