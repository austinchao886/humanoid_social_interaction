# Can G1 wave throughout a 45° right turn?

**Run 01 reached the approximate heading but did not sustain a wave.**
The right wrist rose briefly and returned to the side. This single seed
does not isolate the effect of the root constraint.

## Reproduce

Implementation d6d703b, upstream ARDY e706e27, G1 Horizon52, seed 42.
Use the host setup in [Motion Models](../../../motion_models/README.md#offline-ardy-inference).
Run from the workspace root. The offline flags require cached weights.
Choose new output names if run01 already exists.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true \
  bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_turn_wave_v1/experiment.yaml \
  --output motion_models/outputs/ardy_turn_wave_v1/run01

bash evaluation/run_files/kinematic_replay.sh \
  --trajectory motion_models/outputs/ardy_turn_wave_v1/run01/motion.npz \
  --output evaluation/outputs/ardy_turn_wave_v1/run01
```

The [settings](experiment.yaml) request a 6 s clip (150 frames at 25 Hz),
holding XY at the origin and rotating from 0° to −45° over 1.5 s, then
holding. Text asks only for repeated right-hand waving. Evaluate decoded
poses without SONIC, physics stepping, or joint clamping.

## Evidence

[Raw scores](metrics.json) and selected frames from preview.mp4 at 0, 0.72,
1.52 and 3.80 seconds. Left is a fixed oblique view, right is overhead.

![G1 briefly raises the right arm and then lowers it during the turn](check.jpg)

| Body | Initial yaw | Final yaw | Change | Final error vs −45° |
| --- | ---: | ---: | ---: | ---: |
| Pelvis | −6.87° | −42.54° | −35.68° | 2.46° |
| Torso | +0.67° | −41.71° | −42.38° | 3.29° |

Maximum pelvis XY displacement from the first frame was 5.17 mm.
The wrist was at least shoulder height minus 10 cm from 0.32 to 0.88 s
(15 frames). The existing wave scorer detected one lateral peak at 0.72 s
in torso coordinates and zero complete peak-to-peak cycles both during
the commanded turn (through the first sample at 1.52 s) and overall.
The 13.62 cm range is a single excursion. A repetition frequency cannot
be inferred. The replay also saves kinematics.npz for further analysis.
No conclusions about balance, foot contact or physical tracking follow.
