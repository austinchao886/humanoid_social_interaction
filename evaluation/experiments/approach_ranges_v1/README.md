# Random-distance approach with the Native Teacher

The independent candidate passed 0/8 autonomous MuJoCo trials. The archived step-1200 baseline passed 0/8 on matching configurations. Each checkpoint has one independent run per distance and visitor behavior. All eight candidate configurations were fixed before fitting. The original checkpoint remains available.

| Initial distance (m) | Visitor | Baseline final (m) | Candidate final (m) | Candidate min (m) | Candidate worst torso error in final 2 s (deg) | Candidate robot travel toward visitor (m) | Candidate pass |
|---:|---|---:|---:|---:|---:|---:|:---:|
| 2.16 | static | 1.551 | 1.693 | 1.684 | 8.7 | 0.47 | no |
| 2.16 | mutual | 1.174 | 0.758 | 0.746 | 16.5 | 0.84 | no |
| 4.18 | static | 1.811 | 3.544 | 3.519 | 5.7 | 0.64 | no |
| 4.18 | mutual | 1.461 | 1.975 | 1.959 | 5.8 | 0.73 | no |
| 6.00 | static | 2.409 | 2.345 | 2.315 | 9.3 | 3.65 | no |
| 6.00 | mutual | 1.471 | 1.101 | 1.045 | 39.1 | 2.62 | no |
| 7.90 | static | 1.400 | 7.350 | 7.333 | 4.9 | 0.55 | no |
| 7.90 | mutual | 1.600 | 2.538 | 2.513 | 17.2 | 2.21 | no |

[Four-panel synchronized 6 m replay at 4×](comparison.mp4) · [Distance and absolute torso error for every trial](comparison.png) · [Baseline scores](baseline.json) · [Candidate scores](candidate.json). Rows in the video are the original and candidate checkpoints. Columns are stationary and incoming visitors.

## Scenarios and admission

The three collection distances were 2.35, 4.62 and 6.54 m. Seed 391072 drew one distance in each of three predefined bands. Each has a complete stationary and incoming demonstration from standing. At the middle distance two additional captures transferred the step-1200 learner to the native planner when closing speed dropped to about 0.03 m/s at 2.331 m and 2.253 m. The distance and closing speed in an intervention are relative to the visitor. The incoming visitor approached at up to 0.13 m/s and stopped on the prescribed route. The third-party tracker executed every trajectory in simulation.

Of 18 capture attempts, 8 entered training. The first qualifying trajectory for each route was selected. In addition to 2 s continuously at 0.80–1.00 m and at most 15° torso error, admission required a final drift of at most 0.05 m, speed P95 at most 0.06 m/s, no contact, a minimum gap of 0.80 m across the demonstration and actual robot travel on incoming routes. Earlier attempts missed the settling criterion or came too close. Later repeats with the same route were recorded in the ledger. The admitted trajectories ended between 0.913 and 0.979 m. Their worst final-two-second torso error was 6.07°. The [capture ledger](attempts.json) and [admitted settings](capture_settings) retain the selected routes and the attempts considered.

Whole-trajectory supervision includes the approach, slowdown and a short terminal hold. The training window ends up to 2.2 s after the start of the final in-band, aligned, slow suffix. For takeovers only future knots from uninterrupted confirmed planner packets are supervised; preceding state is available to the observation history. Live 86D observations and 32D native targets were matched to saved packets. For a moving episode cropped at takeover the first stored visitor-velocity difference has no predecessor inside the cropped sequence; comparison starts at frame 1. Full episodes were checked from the first frame. Maximum checked observation/target discrepancies were 4.77e-7 and 5.97e-8. [Admission and source hashes](admission.json).

The new [selection](../../../data_collection/data/datasets/approach_ranges_v1/manifest.jsonl) retains all 16 previous episodes and adds eight training episodes. The two existing validation episodes remain held out. The fit starts at terminal step 1200, runs 1200 updates at learning rate 0.00005, and selects the checkpoint at update 900 by validation joint MAE (0.08803 rad). No benchmark result entered model selection. The test distances were 2.16, 4.18, 6.00 and 7.90 m. The 6 m trial is a fixed anchor. Other distances were drawn in the preceding benchmark, and all four were excluded from the new training geometries.

Acceptance requires the full horizon without a fall or visitor contact, the last 2 s within 0.80–1.00 m with absolute torso error at most 15°, and the same final settling limits. In the mutual case G1 must travel at least 0.12 m toward the visitor while the visitor is moving. The benchmark visitor covers 45% of the excess initial distance, so the visitor alone cannot satisfy the goal. Measured native streaming retains 0.4 s replanning, 0.2 s publication and cached heading preservation.

## Reproduction

Use the [materialized PR 21 terminal-approach runtime](https://github.com/austinchao886/humanoid_social_interaction/blob/93aaf30b1bdb3aa5e4291ecb4caa5ce36705dd3d/evaluation/experiments/approach_terminal_v1/README.md). The study's incremental collector and packaging change, originally [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/1496a90/evaluation/experiments/approach_ranges_v1/runtime.patch), and its Data Collection, Motion Models and Evaluation modules and host launcher are part of the workspace source. Overlay this report directory and the published dataset definition and model configuration. Provide the archived raw and processed collections at their manifest paths, the parent checkpoint, the pinned vendor checkout and bootstrap stand clip.

To repeat an individual demonstration, install its full selected settings under the `approach_routes` entry matching its `route_id` in the materialized Data Collection configuration. Use `bash data_collection/run_files/collect_approach.sh ROUTE` on the simulation host and `bash data_collection/run_files/finish_approach.sh run-ID COLLECTION_ID` to verify and package the recording. Native startup timing can produce different trajectories on a fresh run. The exact fit uses the archived episodes.

Run from the workspace root on the simulation host with a fresh output name or directory.

```bash
MOTION_PRIOR="$PWD/motion_models/outputs/approach_terminal_v1/final.pt" bash motion_models/run_files/train_masked_flow.sh approach_ranges_v1 --config motion_models/config/approach_ranges_v1.yaml --save-final
bash evaluation/run_files/evaluate_range_fit.sh evaluation/experiments/approach_ranges_v1
```

Inside the pinned SONIC Python environment use `python -m evaluation.scripts.assess_range_fit evaluation/outputs/approach_ranges_v1_heldout` for 200 Hz distance/torso curves, contact checks, native packet audits and measured robot and visitor travel. To regenerate the selection with a fresh name run `python -m evaluation.scripts.prepare_range_fit BUNDLE NEW_NAME` with `collection_design.json` copied to `BUNDLE/design.json` and the published `routes.yaml` beside it. The coordinator calls Data Collection to select and validate episodes, then Motion Models to generate the fit configuration. Evaluation records the admission evidence. Replaying the module-owned preparation on the archived recordings reproduced all 24 manifest rows, the dataset definition, the training YAML and the admission report byte-for-byte. Sim host archives retain all traces, settings and original trial IDs under `evaluation/outputs/approach_ranges_v1/`.

SHA-256 values for the parent checkpoint, selected candidate and training selection are `c06fd4209b580e5a5c53c685693da894d0b1c5059b9a757f994f7adc48cbab61`, `2184b125496ef83f86fa372addc9fc282c7dfa1b11cbad580431e1a884505be2` and `122645c964bf8c3a5db63e3a66975a5588b1bcc5c833c99ea0b52bd2f309e3f1`. Data Collection, Evaluation and Motion Models ran 49, 20 and 4 unit tests respectively.
