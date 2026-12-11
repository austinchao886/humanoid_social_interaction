# Direction-conditioned exhibit invitation

The candidate passed 8 of 8 unseen-geometry trials and 2 of 2 calibration trials. The preset sweep contains one seven-second run per geometry and turn side. The far-left case was also repeated twice because its first pointing result was close to the 15° limit. It passed 3 of 3 times across these trials.

[Watch unseen angles, both turn directions (14 s)](unseen_angles.mp4) · [Compare radii and the far-left repeats (21 s)](matched_radii.mp4) · [Full measured scores and trial IDs](scores.json) · [Training and hashes](training.json).

## Training

Implementation revision `d2f3323`. The fixed candidate is `motion_models/outputs/invite_direction_v1/checkpoint.pt` (SHA-256 `d2f6108325eb345a82be051747c53e7ed63d940355d89e8d13d75edb91d1ca1a`). The prior is `standing_visitor_mask_v3` (SHA-256 `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367`). An independent second run of the public training command reproduced the candidate file byte for byte. Both started from the same v3 weights, seed 26, learning rate 0.0007 and inherited normalization statistics. Every serialized field outside the 158-input decoder matched the prior.

The [28 admitted paired episodes](../invite_semicircle_v1/README.md) span 4 original turn groups, seven station angles in 15° increments, left/right turns, one exhibit radius of 1.16 m and height of 0.89 m. We selected the training duration using 22 development clips and 6 clips from the unseen source group `fork-45`. At 5,500 updates, the held-group mean absolute reference error over the 32 output channels was 0.0187 rad (1.07°). The final fit reused all 28 invitations. The original standing train split provided target rehearsal and v3 decoder distillation for offer, retract and neutral throughout. The held-group development score describes model selection before the final fit.

The invitation decoder receives an entry-frame unit direction. It infers turn side from this direction and selects right on an exact rear tie. Both historical styles at the ambiguous rear are represented during training by their demonstrated side. Robot state, previous reference and elapsed time remain available. Both visitor XY slots are zero. A test uses a rotated entry pelvis, varies visitor location and exhibit radius, inspects the actual 158-input tensor, and verifies that the invitation retains learned pelvis and waist rotations. [Input layout](../../../motion_models/README.md#fit-an-exhibit-direction-invitation).

## Closed-loop MuJoCo and SONIC

G1 starts standing and facing a visitor 0.90 m ahead. The scene provides the exhibit location. The checkpoint generates windows from live robot measurements. After warm-up every scored control tick ran the invitation decoder. Every score and video is based on the simulated motion. Station is the absolute exhibit-centered angle of G1's nominal start. The signed torso turn target is half the nominal bearing to the exhibit. At station 22.5° the target is 78.75°, at 52.5° it is 63.75°. The scorer uses the same signed torso, pointing, foot-contact and hold gates as the collection.

| Station (°) | Turn | Radius (m) | Entry pelvis bearing (°) | Target turn (°) | Measured torso turn (°) | Forearm error (°) | Rear step (cm) | Result |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 45 | left | 1.16 | +135.60 | +67.50 | +67.51 | 6.56 | 17.6 | pass |
| 45 | right | 1.16 | -138.53 | -67.50 | -71.81 | 4.20 | 16.7 | pass |
| 22.5 | left | 1.16 | +156.82 | +78.75 | +80.97 | 10.84 | 17.0 | pass |
| 22.5 | right | 1.16 | -159.76 | -78.75 | -82.68 | 8.94 | 16.6 | pass |
| 52.5 | left | 1.16 | +126.79 | +63.75 | +59.45 | 8.09 | 17.4 | pass |
| 52.5 | right | 1.16 | -130.79 | -63.75 | -65.48 | 5.83 | 17.1 | pass |
| 22.5 | left | 0.85 | +156.17 | +78.75 | +81.46 | 5.87 | 17.6 | pass |
| 22.5 | right | 0.85 | -160.84 | -78.75 | -83.36 | 7.50 | 15.7 | pass |
| 22.5 | left | 1.60 | +157.13 | +78.75 | +81.07 | 14.99 | 16.8 | pass |
| 22.5 | right | 1.60 | -159.77 | -78.75 | -82.74 | 11.73 | 16.6 | pass |

At the matched 22.5° stations, startup motion changed the actual latched pelvis bearing by 0.96° on the left and 1.08° on the right across the three radii. The target direction in the nominal geometry is identical in each radius set. Radius is absent from the learned input. The pointing metric measures the 3D angle from the actual elbow to the exhibit center, so it also reflects elbow displacement relative to that center.

Far-left 1.60 m forearm errors in acquisition order were 14.988° (pass), 14.489° (pass), 14.590° (pass). Across the ten preset trials, the minimum pelvis height was 0.759 m and there were 0 visitor-contact samples. [Scores](scores.json) include all ten final-configuration trials, both far-left repeats, and the six preliminary calibration/angle runs with an explicit side token. The final trials derive the token from the exhibit direction in Motion Models. All six preliminary side tokens agreed with the scene direction.

The evidence covers interpolation from a settled visitor-facing stance, one exhibit height, and the listed radii. Handoff directly from walking, a moving exhibit, and real hardware remain untested.

## Existing skills

Both checkpoints ran the same 34 s [visitor-side schedule](../standing_heading_hold/left.yaml) through neutral, wave, offer, retract, neutral, beckon and neutral. Contacts are measured at the control rate. Each checkpoint ran this schedule once. The scores include individual transition and hand-kinematic measurements.

| Checkpoint | Forward offer (cm) | Retraction (cm) | Both wrists settle after beckon (s) | Final torso drift after beckon (°) | Visitor-contact samples |
|:---|---:|---:|---:|---:|---:|
| [v3](reg_prior.json) | 20.35 | 22.14 | unsettled | 3.54 | 0 |
| [Invitation candidate](reg_candidate.json) | 20.83 | 21.06 | 1.06 | 2.56 | 0 |

Original held-out rehearsal mean absolute joint error (rad) for v3 → candidate was 0.00389 → 0.00459 on offer, 0.00282 → 0.00308 on retract, and 0.00192 → 0.00190 on neutral. The gesture weights are identical. The shared standing decoder was fine-tuned.

## Reproduction

Install the source collections, prior checkpoint, configured SONIC image/vendor and standing bootstrap as described in the [training](../../../motion_models/README.md#fit-an-exhibit-direction-invitation) and [evaluation](../../README.md#evaluate-a-learned-exhibit-invitation) instructions. Run the following command from the provisioned host checkout.

```bash
bash motion_models/run_files/train_standing_hands.sh invite_direction_v1 --invite
```

From the same workspace root in the pinned SONIC Python environment generate the geometry.

```bash
python -m evaluation.scripts.invite_direction_trials
```

Launch the trials from the host workspace root.

```bash
for config in evaluation/outputs/invite_direction_cases/*.yaml; do
    bash evaluation/run_files/evaluate.sh --config "$config" || exit 1
done
bash evaluation/run_files/evaluate.sh --config evaluation/outputs/invite_direction_cases/left_225_160.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/outputs/invite_direction_cases/left_225_160.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/left.yaml \
    --checkpoint motion_models/outputs/invite_direction_v1/checkpoint.pt
```

The pinned runtime passed all 21 Motion Models tests, 42 Evaluation tests and 3 module-boundary tests.
