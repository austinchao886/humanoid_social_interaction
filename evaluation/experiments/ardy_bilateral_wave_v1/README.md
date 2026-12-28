# Matched right and left hand greetings

Commit 7075d41. G–J use the saved C–F configurations with only “right hand”
changed to “left hand”. Same seed 42, G1 Horizon52, 25 Hz, 6 s, 10 denoising
steps, guidance [2, 2] and 1.5 s turns. The scored arm reached within 10 cm
of shoulder height or higher in every case. The opposite wrist never did.
Replaying C–F reproduced all prior score fields exactly.

| Target | Right / left case | Raised seconds R / L | Final torso yaw R / L | Complete cycles R / L |
|---|---|---|---|---|
| Right 45° | C / G | 2.36 / 3.28 | −42.21 / −47.16 | 1 / 0 |
| Right 90° | D / H | 2.88 / 3.24 | −88.87 / −94.43 | 0 / 0 |
| Left 45° | E / I | 3.80 / 1.84 | 45.33 / 44.18 | 0 / 1 |
| Left 90° | F / J | 5.56 / 2.24 | 95.68 / 90.63 | 0 / 0 |

![Matched poses at 0.76, 1.60 and 3.72 seconds](check.jpg)

Each case has a JSON score file. Shorter same-side holds occurred in all
four pairs. Wrist peaks measure repetition, not the quality of a greeting.
This is a one-seed kinematic comparison without physical tracking.

## Reproduction
Use the Linux host at the workspace root with cached weights and unused output
names. The original left-hand run used run03, with bilateral replay under run01.
Preserve the prior C–F motions for an exact paired replay.

```bash
d=evaluation/experiments/ardy_bilateral_wave_v1
m=motion_models/outputs/ardy_wave_controls_v1
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config "$d"/{G,H,I,J}.yaml --output "$m/run04"
for c in C D E F G H I J; do
  case "$c" in C) run=run01;; D|E|F) run=run02;; *) run=run04;; esac
  bash evaluation/run_files/kinematic_replay.sh --trajectory "$m/$run/$c/motion.npz" \
    --output evaluation/outputs/ardy_bilateral_wave_v1/run02/$c
done
```
