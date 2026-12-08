# Terminal teacher takeover from the step-1200 approach policy

The terminal fit reached and held the target band in one of eight autonomous trials. All eight missed the full distance-and-facing goal. In fixed-horizon run 1 G1 entered the band at 9.30 s and finished at 0.960 m, with 0.007 m final drift. Its facing P95 after 7 s was 30.4° and its band occupancy was 74.4%. The other three fixed-horizon trials stopped at 1.343–1.458 m. The archived parent had no band entries in its four evaluation trials. Some additional parent capture attempts crossed the handoff interval without slowing; the capture ledger records their 15 s distance readings separately.

G1 started from standing, 2 m in front of a stationary visitor. We compared the parent with two snapshots from one independent supervised fit. The simulation used a 16 s horizon, the existing 86D observation and motion history, learned pelvis yaw, 0.4 s replanning and 0.2 s publication with cached heading preserved. The candidate owned the entire autonomous rollout.

| Model | Final distances (m) | Entered 0.80–1.00 m | Stationary final 2 s in band | Facing P95 after 7 s (°) | Full pass |
| --- | --- | --- | --- | --- | --- |
| Parent · previous step 1200 | 1.082, 1.082, 1.067, 1.318 | 0/4 | 0/4 | 12.7, 4.1, 17.1, 14.4 | 0/4 |
| Terminal fit · selected step 1000 | 1.265, 1.442, 1.582, 1.396 | 0/4 | 0/4 | 44.8, 26.2, 14.8, 12.6 | 0/4 |
| Terminal fit · fixed step 1200 | 0.960, 1.449, 1.343, 1.458 | 1/4 | 1/4 | 30.4, 18.1, 30.1, 8.2 | 0/4 |

Full pass uses the existing pilot checks, including at least 75% band occupancy after 7 s, facing error P95 ≤15°, zero visitor contact and a final two-second hold entirely within 0.80–1.00 m. The hold also requires pelvis drift ≤0.05 m and trailing 0.4 s speed P95 ≤0.06 m/s. Distance is horizontal pelvis-to-visitor separation. Facing is absolute torso yaw error relative to visitor bearing. Each candidate had four independent starts, specified before testing. The four parent evaluations reuse verified prior trials at the same settings. Contact sample counts for the eight new runs were 0. These repeats cover one frontal stationary geometry.

The [synchronized replay](teacher_and_autonomous.mp4) shows terminal_stall_04 with a confirmed teacher handoff on the left. The right panel is fully autonomous, final run 1, chosen first for passing the full goal, then for a settled ending, then for proximity to 0.9 m. The candidate snapshot is ranked by full passes, settled runs, then median terminal distance error. The [distance and facing curves](distance_facing.png) include every admitted demonstration and all twelve scored trials. Dots mark the first confirmed teacher packet, ticks mark teacher footfalls, and the vertical dotted line marks the 7 s scoring start. See [per-run metrics, contacts and footfalls](summary.json).

## Supervision and provenance

20 independent capture attempts produced 2 admitted corrections. The learner had to advance from 2 m and slow to an absolute radial speed ≤0.035 m/s over a trailing 0.32 s while its measured distance was 1.05–1.32 m. We verified the requested gap, prior closing motion, native handoff, actual learner steps, aligned 86D observations and 32D teacher targets. Only uninterrupted native teacher targets enter the corrective loss. A qualifying forward placement is at least 3 cm after at least 40 ms off the floor. Each admitted recording has one or two teacher forward landings whose swing began after the first confirmed planner packet. Admission also requires a final two seconds entirely within 0.85–0.95 m, facing P95 ≤15°, stable pelvis and reduced closing speed. [Attempt ledger](capture_attempts.json) · [Admission and supervision windows](admission.json).

| Collection | Handoff (m) | Teacher forward steps | Final gap (m) | Final facing P95 (°) | Peak closing → final absolute P95 (m/s) | Windows |
| --- | --- | --- | --- | --- | --- | --- |
| terminal_stall_03 | 1.163 | 2 | 0.937 | 1.7 | 0.300 → 0.025 | 133 |
| terminal_stall_04 | 1.134 | 2 | 0.928 | 1.6 | 0.300 → 0.016 | 183 |

The 14 original grouped rows and their splits were retained. New data enter training only. The resulting [selection](../../../data_collection/data/datasets/approach_terminal_v1/manifest.jsonl) contains 16 recordings. New teacher examples contribute 316 overlapping windows. The held-out groups are unchanged and contain no newly captured terminal correction. The [training configuration](../../../motion_models/config/approach_terminal_v1.yaml) retains seed 26, batch 96, learning rate 0.00005 and 1200 updates. Selection uses validation joint error.

## Reproduction

Reconstruct the [PR #20 runtime and source assets](https://github.com/austinchao886/humanoid_social_interaction/blob/0c8cda1633f25b940aad97a0d60fece4080f6b1d/evaluation/experiments/approach_midrange_v1/README.md). The study's incremental runtime change, originally [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/93aaf30/evaluation/experiments/approach_terminal_v1/runtime.patch), is part of the workspace source. Copy the new evaluation scripts, Data Collection test, dataset selection and training config from this PR to the same paths. Supply the archived raw and processed captures under Data Collection. Source hashes and per-capture IDs appear in the selection and admission records. The host archive lives under `evaluation/outputs/approach_terminal_v1/` and both new weights under `motion_models/outputs/approach_terminal_v1/`.

Run on the experiment host from the reconstructed workspace root, with its SONIC vendor and standing clip environment configured:

```bash
parent=motion_models/outputs/approach_midrange_v1/final.pt
bash data_collection/run_files/collect_approach.sh terminal_stall "$parent"
bash data_collection/run_files/finish_approach.sh "$run_id" "$collection_id"
MOTION_PRIOR="$PWD/$parent" bash motion_models/run_files/train_masked_flow.sh approach_terminal_v1 --config motion_models/config/approach_terminal_v1.yaml --save-final
out=evaluation/outputs/approach_terminal_replay
for mode in selected final; do
  file=checkpoint.pt
  if [ "$mode" = final ]; then file=final.pt; fi
  for label in "$mode" "${mode}_confirm"; do
    for repeat in 1 2; do
      python3 -B -m evaluation.scripts.run_forward_fit "$out" "$label" "motion_models/outputs/approach_terminal_v1/$file" "$repeat" || exit 1
    done
  done
done
```

To assemble a fresh fit from finished captures, use collection IDs beginning with `terminal_stall_`. In the pinned SONIC environment, run `python -m evaluation.scripts.prepare_terminal_fit evaluation/outputs/approach_terminal_replay fresh_terminal_fit` against a fresh output name and an existing writable bundle. For exact replay, provision the indexed recordings and use the published config. Supply the admission JSON in the replay bundle and run `python -m evaluation.scripts.assess_forward_takeover evaluation/outputs/approach_terminal_replay evaluation/outputs/approach_midrange_v1 --terminal`. The assessor checks hashes, trajectory clocks, and native command timing on each run. Re-render the paired video with `python -m evaluation.scripts.render_forward_takeover` and the raw capture and scripted trial indicated in the summary.

SHA-256 values:

- Parent `52ce212ac5583ca018b55af9b31af8a69c7b24d26d9a123b907a52cf59e70784`
- Validation snapshot `cd238b9a6544c62b6f375c790dabc0eb89311f42d7ab2d802e8e17d87f69674e`
- Fixed snapshot `c06fd4209b580e5a5c53c685693da894d0b1c5059b9a757f994f7adc48cbab61`
- Selection `d7a516543eff0767fe044ecda0da9c0bfc8f4fa724f4b66e68c53366d9013039`

Verification passed 45 Data Collection tests, 4 Motion Model tests, and 20 Evaluation tests in the pinned environment.
