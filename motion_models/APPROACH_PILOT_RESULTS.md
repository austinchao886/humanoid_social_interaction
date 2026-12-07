# Three-skill pilot results

**Readiness.** The selected checkpoint passed one of eight held-out MuJoCo trials.
It held distance with a stationary visitor starting at 0.90 m. With motion or
an initial 1.80 m gap it faced the visitor but failed the distance/response gates.
The two gesture transitions remain untested. The default checkpoint was preserved.

## Selection and training

Eight preassigned families used whole-route splits (a–e train, f validation,
g–h test). Of 56 acquisitions, 31 passed both behavioral and pairing checks.
The selection uses 30 new episodes, omitting one repeat of the validation hold,
plus five previously accepted training demonstrations. The 35 approach episodes
split 28/3/4. The original gesture selection contributes 186 rows before its
normal-episode training filter. Only training rows entered gradient updates and
only validation rows selected the checkpoint. All 221 selected episodes passed
dataset and grouping checks. Among rejected demonstrations, 13 crossed the
0.75 m minimum, 11 missed the time-in-band gate and two contacted the visitor.
These categories overlap.

The first three-skill model used the MLP100 initialization and the 86-slot
skill-configured masks. It trained for 1,400 steps on 100 eligible training
episodes with 27 validation episodes. Step 1,300 minimized the equal-skill mean
validation joint MAE (0.06045 rad). Individual MAEs in radians were 0.01822
(wave), 0.01826 (beckon) and 0.14487 (approach). The checkpoint SHA-256 is
`b5432588252c51793e3dee6d8f4ed4ba9cfcef1bfcfad748984f2d7f5d871e81`;
the dataset manifest SHA-256 is
`9b0eb009d543740b6cbb9010ea6ce33ac69725c413a2fa0252a6c03e8e880527`.

## Held-out physics results

All eight trials used that fixed checkpoint, native SONIC streaming, live
measured observations and the original physical stability gates. G starts at
0.90 m, +14°, with a moving speed of 0.09 m/s. H starts at 1.80 m, −43°, with
0.13 m/s. Each route was run once. There were zero visitor-contact samples and
no falls. Time in band uses 0.80–1.00 m, measured during the scoring interval.

| Route | Final gap (m) | Minimum gap (m) | Time in band | Facing p95 | Result | Workstation trial |
|---|---:|---:|---:|---:|---|---|
| g:hold | 0.885 | 0.877 | 100.0% | 2.6° | Pass | `pilot_g_hold_20261207T011342265935Z` |
| g:incoming | 0.519 | 0.512 | 13.8% | 3.6° | Fail | `pilot_g_incoming_20261207T011342269367Z` |
| g:away | 1.255 | 0.878 | 17.6% | 2.5° | Fail | `pilot_g_away_20261207T011342268883Z` |
| g:reverse | 0.889 | 0.880 | 70.5% | 2.8° | Fail | `pilot_g_reverse_20261207T011342268936Z` |
| h:hold | 1.823 | 1.789 | 0.0% | 7.3° | Fail | `pilot_h_hold_20261207T011448097642Z` |
| h:incoming | 1.216 | 1.203 | 0.0% | 5.2° | Fail | `pilot_h_incoming_20261207T011448318677Z` |
| h:away | 2.341 | 1.793 | 0.0% | 7.9° | Fail | `pilot_h_away_20261207T011448508741Z` |
| h:reverse | 1.789 | 1.779 | 0.0% | 9.4° | Fail | `pilot_h_reverse_20261207T011452804476Z` |

For the near incoming case the robot's signed retreat during visitor motion was
−0.001 m; for near away it advanced −0.002 m. For the far stationary case the
distance ended at 1.823 m. Facing alone does not establish locomotion.

Raw measured traces, score files, and H.264 videos are in
`evaluation/outputs/<workstation trial>/`. Open `pilot_trajectory.npz`,
`pilot_metrics.json` and `approach.mp4` there. The experiment checkpoint is in
`motion_models/outputs/approach_pilot_v1/`. The [selection](../data_collection/data/datasets/approach_three_skill_pilot_v1/dataset.json)
identifies every collection. See the [model](README.md) and [evaluation](../evaluation/README.md)
instructions to reproduce training and assessment.

## Recorded-reference diagnostic

Two additional trials used the same checkpoint warmup, physical scene and
streamed SONIC interface, then supplied previously recorded native reference
joints and pelvis orientation instead of predicted windows. Joint rates were
estimated from the recorded target angles on their measured time axis. Both
runs used open-loop playback with the original visitor trajectory. They do not
enter the checkpoint pass count.

- On `g:away` the learned model's signed forward motion was −0.002 m. Streaming
  the accepted episode's recorded reference produced +0.171 m and ended at
  1.107 m. See `scripted_20261207T011745959147Z`.
- On a training-family `c:incoming` reference, G1 retreated 0.474 m and ended
  at 0.709 m. See `scripted_20261207T011745954779Z`.

The reference path can induce both movement directions. Neither open-loop
playback held the required final distance. An offline comparison on a training
away example with teacher-measured input histories gave 0.050 rad mean leg
joint error during visitor movement. This leaves stride initiation from the
model's own standing state and subsequent feedback tracking as separate
questions for a subsequent experiment.
