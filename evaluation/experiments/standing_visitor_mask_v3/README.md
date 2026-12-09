# Standing gestures with visitor XY masked

G1 completed all nine standing offers and retractions in front of the visitor. Return to neutral still depends on the preceding movement. The most pronounced miss followed a beckon with the visitor behind G1.

[Watch the three distances side by side (33 s)](distance_heading.mp4) · [Watch the neutral handoffs and matched v2 comparisons](neutral_handoffs.mp4). Both videos use measured MuJoCo poses at original speed. The neutral video shows per-frame errors for both wrists.

## Standing handshake

Each distance had one continuous trial with three offers. The visitor stayed on the forward axis and rotated between offers. Heading order was counterbalanced across distances. A world yaw of 180° faces G1, 90° faces sideways and 0° faces away. The distance is horizontal pelvis-to-visitor distance. The facing error is the absolute angle between torso heading and visitor bearing at the offer command.

| Target (m) | Visitor yaw | Entry (m) | Facing error | Forward reach (cm) | Hold spread (mm) | Retraction (cm) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8 | 180° | 0.800 | 1.04° | 21.09 | 0.25 | 22.14 |
| 0.8 | 90° | 0.799 | 1.49° | 21.14 | 0.25 | 22.49 |
| 0.8 | 0° | 0.799 | 2.16° | 21.16 | 0.29 | 22.50 |
| 1.2 | 90° | 1.199 | 0.97° | 21.06 | 0.25 | 22.39 |
| 1.2 | 0° | 1.198 | 1.70° | 21.12 | 0.37 | 22.37 |
| 1.2 | 180° | 1.198 | 1.70° | 21.12 | 0.49 | 22.19 |
| 1.6 | 0° | 1.600 | 1.21° | 21.11 | 0.23 | 22.48 |
| 1.6 | 180° | 1.600 | 2.28° | 21.15 | 0.42 | 22.43 |
| 1.6 | 90° | 1.599 | 2.44° | 21.18 | 0.53 | 22.17 |

Forward reach is the right wrist’s mean forward offset in the final 0.5 s from its initial neutral position, in the torso frame. Hold spread is the largest wrist displacement from that mean. All nine offers met the existing 15 cm reach and 2 cm hold-spread criteria. All nine post-retraction neutral segments settled within 3 cm on both wrists. Each distance/heading combination occurred once.

## Returning to neutral

The baseline is the final 0.5 s of the initial standing hold in each trial. Settling requires both wrists to enter a 3 cm radius, remain there through the end of the command and provide at least 0.30 s of observations. Endpoint errors below use the final 0.5 s mean. The measured joint step is the largest absolute displacement on any joint between two 20 ms samples around the switch (−0.12 to +0.20 s, including ongoing gesture motion). It describes the handoff alongside the footage and settling metric.

| Entry into neutral | Time in trial | v2 right wrist error (cm) | v3 right / left error (cm) | v3 settle (s) | v3 measured joint step (rad / 20 ms) |
|---|---:|---:|---:|---:|---:|
| Wave after beckon | 19.92 s | 13.89 | 7.07 / 0.80 | Outside criterion | 0.063 |
| Beckon after wave | 20.08 s | 4.95 | 4.71 / 0.91 | Outside criterion | 0.045 |
| Short wave, visitor in front | 4.68 s | 0.06 | 0.17 / 0.10 | 0.86 | 0.035 |
| Beckon from neutral, visitor in front | 19.54 s | 1.20 | 0.93 / 0.34 | 1.00 | 0.040 |
| Interrupted offer, visitor in front | 4.16 s | — | 0.27 / 0.19 | 0.76 | 0.018 |
| Wave with visitor moving to the side | 12.92 s | — | 14.76 / 0.62 | Outside criterion | 0.052 |
| Beckon with visitor moving behind G1 | 22.46 s | — | 38.53 / 1.28 | Outside criterion | 0.105 |
| Retraction interrupted after 0.72 s | 9.82 s | — | 0.57 / 0.17 | 0.64 | 0.040 |

The rear-visitor sequence is a failure case. G1 lost simultaneous two-foot support on 82 of 1,350 samples (26 during beckon and 56 during the following neutral command), with up to 28.5 cm of horizontal pelvis displacement. All other trials retained simultaneous two-foot support throughout. No trial recorded visitor contact. Masking removes the decoder’s direct visitor input. Gestures before a switch can still depend on the visitor, and the standing decoder receives the resulting measured posture and velocity. The trials do not isolate the cause of each endpoint error.

## Reproduction and evidence

From the provisioned workspace root on the simulation host, use the [training command](../../../motion_models/README.md#standing-handshake-candidate) followed by the [eight evaluation runs](../../README.md#evaluate-visitor-independent-standing-skills). The source revision for fitting and scoring is `ad3a337ca0c0bc6d64941a5eacd5745492e16992`. For the matched v2 comparisons, use the listed v3 schedules and override the checkpoint with `--checkpoint motion_models/outputs/standing_gesture_switches_v2/checkpoint.pt`.

The candidate reuses the same 52/10/10 episode split, gesture weights, CPU trainer, seed 26 and 1,800-update budget as v2. Validation selected update 1600. The two visitor slots in the 158-dimensional decoder input are zeroed before normalization for all three standing skills. The optimizer refits the shared standing decoder. All checkpoint content outside the standing decoder, including gesture and IntentArm tensors, matched v2. See the [training report](training.json) and [model settings](../../../motion_models/config/standing_visitor_mask_v3.yaml).

Checkpoint SHA-256 is `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367`. The binary follows the existing out-of-Git provisioning workflow at `motion_models/outputs/standing_visitor_mask_v3/checkpoint.pt`. Each row below links per-segment scores. The trial folders on the experiment host include the original video, command timeline, measured trajectory and synchronized references.

| Trial settings | Raw trial ID | Measured results |
|---|---|---|
| [handshake_80cm](handshake_80cm.yaml) | `scripted_20261209T232748991450Z` | [v3 scores](scores/handshake_80cm.json) |
| [handshake_120cm](handshake_120cm.yaml) | `scripted_20261209T232748993027Z` | [v3 scores](scores/handshake_120cm.json) |
| [handshake_160cm](handshake_160cm.yaml) | `scripted_20261209T232926852832Z` | [v3 scores](scores/handshake_160cm.json) |
| [chain_beckon_first](chain_beckon_first.yaml) | `scripted_20261209T233104985451Z` | [v3 scores](scores/chain_beckon_first.json) · [v2 comparison](scores/v2_chain_beckon_first.json) |
| [chain_wave_first](chain_wave_first.yaml) | `scripted_20261209T232926821867Z` | [v3 scores](scores/chain_wave_first.json) · [v2 comparison](scores/v2_chain_wave_first.json) |
| [neutral_front](neutral_front.yaml) | `scripted_20261209T233231641303Z` | [v3 scores](scores/neutral_front.json) · [v2 comparison](scores/v2_neutral_front.json) |
| [neutral_moving](neutral_moving.yaml) | `scripted_20261209T233053304142Z` | [v3 scores](scores/neutral_moving.json) |
| [early_retract](../standing_hand_skills_v1/early.yaml) | `scripted_20261209T233222743823Z` | [v3 scores](scores/early_retract.json) |

The three suites passed in the provisioned SONIC image (15 Motion Models, 54 Data Collection and 34 Evaluation tests).
