# Learning approach_visitor from the native planner

The original and fine-tuned policies each passed 0 of 6 complete held-out routes and 0 of 6 first-step checks. The fine-tuned policy avoided visitor contact in both left-yield trials. Its torso facing error reached a 95th percentile of 100.8° and 85.1°. Both right-yield trials still contacted the visitor. The two retreat trials ended at 0.510 m and 0.601 m. These results do not support promoting the experimental checkpoint.

## Data and alignment

The unchanged baseline is the 2,400-step `approach_yield_fit_v1_step2400/fixed_step.pt` model, SHA-256 `682abcf9105f0063cc40b82e1890eb110acf37bbb5be158e0d397bdabc2c8d3e`. Its [original training selection](https://github.com/austinchao886/humanoid_social_interaction/pull/11) has SHA-256 `7d870891df0c9da3f4f0221003a234ce9dffd3dec0f6e7b9c22cc28f144a15be`.

Four new planner-only MuJoCo runs recorded a masked 86-slot observation and a 32-component native target. Each native packet contains the target and all 29 measured joint positions. The live recorder uses these positions to locate a unique physics substep and builds the observation for that instant using the checkpoint's mask and normalization means. The target contains 29 joint angles and the pelvis roll, pitch and yaw. An independent pass through the standard paired-collection converter and model input encoder checked packet continuity, substep timestamps, joint order and every observation and target slot.

| Route | Training capture | Outcome |
|---|---|---|
| Left | +2°, 0.95 m | Passed the full route and first step. 824 aligned frames. Supervised future targets span 3.5–16.4 s to include the first step and subsequent passage. |
| Left | −2°, 0.96 m | Excluded after the facing check failed. |
| Retreat | +1°, 0.95 m | Passed the full route and settled at 0.973 m. 700 aligned frames. Supervision covers braking and settling from 6.0–13.9 s. The earlier first step missed its deadline. |
| Retreat | −1°, 0.96 m | Excluded after the time-in-distance-band check failed. |
| Right | Original `pass-right-001` | Reused all 825 frames of the admitted native episode. Its 86-slot inputs were reconstructed from the archived synchronized measurements. |

Across the two admitted new captures the maximum absolute encoder difference was 3.95e-7. The maximum target difference was 2.39e-7 rad. All native-to-physics joint matches were unique and within 1e-7 rad. The restored validation episodes remain assigned to validation. The [new manifest](../../../data_collection/data/datasets/approach_native_round1/manifest.jsonl) has SHA-256 `edc25637bd2eb24b6c591a60cbf8762ee2b0fadabb6904733b6219d1d7ef7568`. See the [alignment measurements](alignment.json).

## Fine-tuning and autonomous evaluation

The supervised run starts from the original 2,400-step checkpoint. It uses 848 overlapping training windows from three distinct episodes, 935 validation windows before the trainer's validation subsampling, batch size 64, seed 26 and a flow learning rate of 0.00002. Every future target knot lies inside its episode's selected interval. Evaluation uses the preselected final update at step 400, SHA-256 `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`. [Training settings](inputs/training.yaml)

Each model starts afresh from standing with the visitor at 0.99 m / +6° (A) or 1.02 m / −8° (B). These starting geometries were held out. Both models receive the same authored visitor schedule per condition, with ordinary policy inference every 0.4 s for left yield and 0.2 s otherwise. The native tracker executes the model's reference. No planner takeover or post-policy correction runs in these trials. There is one rollout per model, route and starting geometry. Each rollout starts an independent native tracker process.

| Route | Start | Closest gap, original → tuned (m) | Final gap, original → tuned (m) | Facing P95, original → tuned | Contact, original → tuned |
|---|---|---:|---:|---:|---|
| Left | A | 0.297 → 0.977 | 1.735 → 1.825 | 96.6° → 100.8° | yes → no |
| Left | B | 0.328 → 0.551 | 1.828 → 2.316 | 80.2° → 85.1° | yes → no |
| Retreat | A | 0.598 → 0.435 | 0.598 → 0.510 | 3.7° → 6.0° | no → no |
| Retreat | B | 0.588 → 0.592 | 0.594 → 0.601 | 4.8° → 6.2° | no → no |
| Right | A | 0.350 → 0.309 | 1.616 → 1.713 | 25.1° → 18.8° | yes → yes |
| Right | B | 0.311 → 0.296 | 1.554 → 0.816 | 16.5° → 12.1° | yes → yes |

The distance curves use the horizontal pelvis-to-visitor displacement. Facing is the absolute wrapped difference between measured torso yaw and the bearing to the visitor. Facing P95 uses the interval after visitor motion onset. For passage, the visitor continues walking past G1. For retreat, the target band is 0.80–1.00 m with no more than 0.05 m of pelvis drift during the final two seconds. [All checks and trial IDs](scores.json)

![Measured distance](distance.png)

![Measured torso facing error](facing.png)

## Reproduction

The experiment host preserves the full raw records, paired collections, model outputs, and each individual trial in the usual module artifact directories. The assessment directory is `evaluation/outputs/approach_native_round1/`. It includes the two same-clock comparison videos, 12 measured CSVs, scores, training configuration, and logs.

The native-only experimental runtime was commit `08deb0a225ba938e88669e9ea4e8e7c4756bc4a5` with a study capture and scoring patch, which remains in Git history at [ac6f80b](https://github.com/austinchao886/humanoid_social_interaction/blob/ac6f80b556060659ffa2f9c3506ce6608146d44f/evaluation/experiments/approach_native_round1/runtime.patch). Its changes are now part of the workspace source: the native observation recorder ([native_observation_stream.py](../../../data_collection/scripts/native_observation_stream.py)), interval selection in training, and the [comparison figure and video tool](../../scripts/compare_native_round1.py). The raw captures also preserve their exact collection-time source patches and dependency hashes. The review branch contains the dataset selection and experiment evidence separately from the runtime under study.

On the Linux experiment host, use the workspace together with [the pair verifier](../../../data_collection/scripts/verify_native_round1.py), [the model input builder](../../../motion_models/scripts/native_round1_fit.py) and [the evaluation coordinator](../../scripts/prepare_native_round1.py). Copy the files in [inputs](inputs/) to `evaluation/outputs/approach_native_round1/`. Provision the original baseline checkpoint, original selection, raw and processed episode files in their workspace-relative locations. With the historical capture files available, run the alignment and selection command in the pinned SONIC Python environment, from the workspace root:

```sh
python -m evaluation.scripts.prepare_native_round1
```

Replaying the verification regenerated the six-row manifest, the dataset definition, the validation report and the training YAML byte-for-byte. The pairing and first-step measurements matched the archived values. The model reader produced 848 training windows and 935 validation windows.

The verifier compares every admitted new packet against the stored paired episode, verifies the original right episode, and checks all six train/validation rows through the selection validator. To repeat acquisition, use the Data Collection host commands `bash data_collection/run_files/collect_approach.sh native_r1_left_a` and `bash data_collection/run_files/finish_approach.sh run-ID native_r1_left_a` for each of the four capture IDs. Repeats produce distinct raw records and must pass the same admission checks.

Run training and autonomous trials from the Linux GPU workspace root. The experiment selects the fixed final checkpoint before looking at the held-out scores:

```sh
case_dir=evaluation/outputs/approach_native_round1
original=motion_models/outputs/approach_yield_fit_v1_step2400/fixed_step.pt
MOTION_PRIOR="$PWD/$original" bash motion_models/run_files/train_masked_flow.sh approach_native_round1 \
  --config "/new/$case_dir/training.yaml" --save-final
for model in base student; do
  checkpoint="$original"
  if [ "$model" = student ]; then checkpoint=motion_models/outputs/approach_native_round1/final.pt; fi
  for start in A B; do
    for route in pass_left retreat_stop pass_right; do
      bash evaluation/run_files/evaluate.sh --config "$case_dir/test_${start}_${route}.yaml" \
        --checkpoint "$checkpoint" > "$case_dir/${model}_${start}_${route}.log" 2>&1 || exit 1
    done
  done
done
```

Inside the pinned SONIC runtime, run `python -m evaluation.scripts.compare_native_round1` to regenerate the 200 Hz CSVs, curves and 25 fps comparison captures from the trial logs. The archived `comparison_A.mp4` and `comparison_B.mp4` are H.264 encodes of those captures.
