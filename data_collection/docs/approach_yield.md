# Approach visitor in an occupied walking lane

## Setup

The open-floor MuJoCo trial starts with the visitor 0.94 m in front of the measured G1 pelvis. At 2.5 s the visitor begins walking at 0.085 m/s. The retreat trial stops the visitor at 8 s after 0.408 m. The two pass trials accelerate to 0.26 m/s and mirror the straight course by ±9°. G1 observations and checkpoint inference use their existing interfaces. Only the demonstration controller receives the new response logic.

Distances are horizontal pelvis-to-visitor distances. Contact is counted at 200 Hz. A stability stop fails the trial. All three routes require at least 0.75 m separation, torso facing error at most 15° at the 95th percentile and at most 35° peak, and an uninterrupted visitor trajectory within 0.015 m of schedule.

For retreat, require at least 0.12 m net backward motion, less than 0.20 m cross-track excursion, at least 75% of the period after walk onset in 0.80–1.00 m, and the entire last two seconds inside the band with at most 0.05 m drift. For a pass, require at least 0.50 m displacement toward the appropriate edge, at least 0.70 m pelvis offset during the encounter, and at least 0.05 m conservative clearance between collision geometry and the swept visitor lane during the encounter and after the pass. The visitor must finish at least 0.50 m beyond G1.

## Accepted paired demonstrations

Controller revision `e39fcd6f`. The evidence uses the following native captures in `data_collection/data/raw/approach_visitor/`. Each processed `approach_<route>_v1` collection passed training-mode validation, including unique packet-to-physics alignment. Raw data, training packages and videos live in the workspace.

| Route | Capture | Closest (m) | Final (m) | Measured response | Facing p95 | Visitor contacts |
|---|---|---:|---:|---|---:|---:|
| retreat_stop | `run-VqPw3rOm` | 0.849 | 0.924 | 0.423 m retreat | 9.68° | 0 |
| pass_left | `run-7KgNuYhz` | 0.866 | 2.166 | +1.079 m lateral | 10.52° | 0 |
| pass_right | `run-Ret8a0k2` | 0.803 | 1.927 | -1.077 m lateral | 12.20° | 0 |

The retreat spent 88.2% in the target band. Its final two-second drift was 0.013 m. The left and right passes cleared the visitor's swept lane by at least 0.759 and 0.736 m during the encounter. The visitor continued 1.786 and 1.576 m beyond the robot.

![Measured distance against the pilot checkpoint](approach_yield_distance.png)

## Existing checkpoint

One closed-loop trial per route used `motion_models/outputs/approach_pilot_v1/checkpoint.pt` (SHA-256 `b5432588252c51793e3dee6d8f4ed4ba9cfcef1bfcfad748984f2d7f5d871e81`). All three failed. The pilot retreated by -0.010 m in the stop trial, where positive denotes back. The pass trials had actual visitor contact.

| Evaluation output directory | Closest (m) | Visitor-contact samples |
|---|---:|---:|
| `retreat_stop_20261207T013250663517Z` | 0.504 | 0 |
| `pass_left_20261207T013250663227Z` | 0.302 | 358 |
| `pass_right_20261207T013250671884Z` | 0.297 | 347 |

## Repeatability and limits

All four captures at the final controller revision passed the physical checks. The three runs in the accepted demonstrations table were packaged.

| Route | Final-revision capture | Physical result |
|---|---|---|
| retreat_stop | `run-o4pur6oA` | Pass |
| retreat_stop | `run-VqPw3rOm` | Pass |
| pass_right | `run-Ret8a0k2` | Pass |
| pass_left | `run-7KgNuYhz` | Pass |

Earlier development captures exposed late clearance, a transient false lateral trigger, or excessive lateral drift during a radial retreat. The numerical acceptance thresholds stayed fixed through tuning. These sampled routes cover a single visitor on an open floor. Generalization, learned yielding and hardware operation require separate evaluation.
