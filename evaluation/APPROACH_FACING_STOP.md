# Facing and stopping with the frozen approach model

Checkpoint SHA-256 `9ab0c09ec0e389bc493b322a00180582afdb9ab02f7bcac262ec6d80fef2280a` is the same 2,400-step model as the [replan comparison](REPLAN_COMPARISON.md). This experiment uses existing measured histories and native demonstrations, and introduces no new demonstrations or weight updates. The changes are opt-in in the standard evaluation entry point. All reported runs use physical MuJoCo trajectories with native SONIC on the original visitor schedules.

In the fixed matched tests the G1 turned toward the visitor while clearing the left lane on both starts. Torso facing error fell to 10.5° and 10.1° at the 95th percentile. One passed every route check, the second came within 0.742 m. Both retreat trials stopped and settled in band. The fresh retreat also settled at 0.927 m, although it came within 0.641 m during the encounter and spent only 48.4% of visitor-motion time in band. Both matched right trials contacted the visitor. These results support testing the left and retreat changes further in simulation.

## Reference changes

Left yielding retains 0.4 s model inference. Right yielding uses the previous 0.2 s comparison period. Both keep 5 Hz publication and the model's leg position references. Feedback leads the measured line of sight using relative velocity and adjusts pelvis and waist yaw. The waist continues correcting as measured sideways travel builds. Pelvis translation and foot placement emerge from the simulated tracker and dynamics.

Retreat uses 0.2 s inference. A 0.48 s projected distance controls how much of the predicted gait is blended toward the checkpoint standing pose. Once the visitor stops, a standing hold reduces continued motion near 0.90 m. A bounded alternating leg correction is enabled for a persistent low-speed distance error. These are runtime changes to the outgoing reference. The route preset selects the mode. Automatic switching between yielding and retreat was outside this experiment.

## Matched starts and scoring

Two previously recorded independent prefixes per route are replayed through the native tracker. The MuJoCo and policy fingerprint must match the predecessor before activation at 4.60 s for yielding or 2.60 s for retreat. The native process has its own internal state. Additional runs use the normal entry point from standing without replay. The native teacher illustration follows the same visitor schedule in its original demonstration.

Measured facing is the absolute shortest horizontal angle between the torso and the pelvis-to-visitor vector. Facing admission requires a 95th percentile of at most 15° from visitor motion onset and a maximum of at most 35°. Safe passage requires no visitor contact, closest distance at least 0.75 m, correct directional clearance, and the visitor actually walking past. Retreat settling requires all final two seconds inside 0.80–1.00 m with pelvis drift at most 0.05 m. Full-route scores also check tracking time, radial response and other original criteria.

| Route | Start | Period | P95 / max heading error | Min / final gap | Lateral shift at pass or final 2 s drift | Contact | Full route / failed criteria |
|---|---|---|---:|---:|---:|---|---|
| Yield left | Teacher | native | 10.5° / 16.6° | 0.866 / 2.166 m | +1.08 m at pass | no | pass |
| Yield left | Prior 1 | 0.4 s | 68.1° / 71.6° | 0.797 / 2.219 m | +1.00 m at pass | no | facing |
| Yield left | Prior 2 | 0.4 s | 63.5° / 68.3° | 0.747 / 2.226 m | +0.86 m at pass | no | comfortable, facing |
| Yield left | Feedback 1 | 0.4 s | 10.5° / 13.9° | 0.755 / 1.706 m | +0.79 m at pass | no | pass |
| Yield left | Feedback 2 | 0.4 s | 10.1° / 13.8° | 0.742 / 2.425 m | +1.33 m at pass | no | comfortable |
| Yield left | Fresh, feedback | 0.4 s | 5.8° / 10.1° | 0.833 / 2.621 m | +1.49 m at pass | no | pass |
| Retreat and stop | Teacher | native | 9.7° / 14.2° | 0.849 / 0.924 m | 1.3 cm drift | no | pass |
| Retreat and stop | Prior 1 | 0.2 s | 7.3° / 11.4° | 0.721 / 0.749 m | 3.3 cm drift | no | comfortable, tracked, settled |
| Retreat and stop | Prior 2 | 0.2 s | 10.3° / 17.2° | 0.922 / 1.429 m | 0.3 cm drift | no | tracked, settled, radial response |
| Retreat and stop | Feedback 1 | 0.2 s | 7.8° / 12.0° | 0.827 / 0.901 m | 0.7 cm drift | no | pass |
| Retreat and stop | Feedback 2 | 0.2 s | 6.1° / 10.1° | 0.785 / 0.960 m | 0.3 cm drift | no | pass |
| Retreat and stop | Fresh, feedback | 0.2 s | 6.8° / 9.5° | 0.641 / 0.927 m | 0.6 cm drift | no | comfortable, tracked |
| Yield right | Teacher | native | 12.2° / 20.8° | 0.803 / 1.927 m | -1.08 m at pass | no | pass |
| Yield right | Prior 1 | 0.2 s | 25.8° / 28.9° | 0.347 / 0.776 m | +0.50 m at pass | yes | no contact, comfortable, facing, sidestepped, lane clear |
| Yield right | Prior 2 | 0.2 s | 16.0° / 19.1° | 0.305 / 1.884 m | -0.30 m at pass | yes | no contact, comfortable, facing, sidestepped, lane clear |
| Yield right | Feedback 1 | 0.2 s | 11.4° / 26.4° | 0.427 / 2.026 m | -0.37 m at pass | yes | no contact, comfortable, sidestepped, lane clear |
| Yield right | Feedback 2 | 0.2 s | 11.2° / 20.8° | 0.339 / 2.064 m | -0.23 m at pass | yes | no contact, comfortable, sidestepped, lane clear |
| Yield right | Fresh, feedback | 0.2 s | 12.2° / 17.3° | 0.573 / 1.192 m | +0.80 m at pass | no | comfortable, sidestepped, lane clear |

![Measured horizontal distance](facing_stop_distance.png)

![Measured torso heading error](facing_stop_heading.png)

## Left-step continuity and repeatability

The two matched confirmation runs of the final lateral implementation (Feedback 1/2 above) moved the pelvis 12.6 and 10.1 cm in the first two seconds after release. The predecessor covered 25.3 and 25.6 cm. Both final runs cleared the lane without visitor contact. This measures directional progress and clearance. A subjective motion-quality score was not collected.

## Tuning and limitations

The experiments first tested heading lead and gait damping, then continuous waist tracking and post-stop residual steps. A terminal hold was added after a preliminary retreat landed inside the gap band but drifted 12.3 cm over its final two seconds. The table above uses the fixed final implementation for each route. The earlier tuning runs share the test prefixes, so they do not constitute independent generalization evidence. Same-history repeats may differ because the native tracker and DDS process start independently.

The table below includes all feedback configurations on the two matched prefixes. Entries show full route / facing / no-contact passes, each out of two. A dash means that configuration did not run on that route.

| Configuration | Left | Retreat | Right |
|---|---|---|---|
| Initial magnitude and heading feedback | 0 / 0 / 2 | 1 / 2 / 2 | 0 / 1 / 0 |
| Earlier braking and increased waist feedback | 0 / 0 / 2 | 2 / 2 / 2 | 0 / 2 / 1 |
| Continuous heading or continuous stride correction | 1 / 1 / 1 | 0 / 2 / 2 | 0 / 1 / 0 |
| Persistent waist tracking | 1 / 2 / 2 | — | 0 / 2 / 0 |
| Residual correction after visitor stops | — | 2 / 2 / 2 | — |
| Repeat of braking without residual correction | — | 2 / 2 / 2 | — |
| Repeat of waist or residual correction | 0 / 2 / 1 | 1 / 2 / 2 | 0 / 2 / 0 |
| Fixed waist tracking or first residual implementation | 1 / 2 / 2 | 1 / 2 / 2 | 0 / 2 / 0 |
| Added terminal hold | — | 2 / 2 / 2 | — |
| Terminal hold repeat on fixed implementation | — | 2 / 2 / 2 | — |

## Reproduction and artifacts

See [evaluation commands](README.md#test-facing-and-braking-with-a-fixed-approach-checkpoint). All 52 simulation runs from tuning and verification completed, including six fixed matched tests and three fresh tests of the chosen modes. The Linux workspace stores the comparison media, full scores and per-run timestamped measurements under `evaluation/outputs/approach_facing_stop_v1/`. Trial IDs in `scores.json` resolve to individual `evaluation/outputs/TRIAL` folders with raw physics trajectories and logs. The original tuning implementations are retained in the assessment folder. Each MP4 shows a teacher, a matched prior rollout and a rollout of the fixed feedback implementation. Green bands in the figures show the task thresholds. X marks the first visitor contact.
