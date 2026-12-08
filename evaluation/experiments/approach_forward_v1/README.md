# Forward approach from a standing start

A stationary visitor started 2 m directly ahead. Across twelve new 16-second MuJoCo trials, G1 never entered the 0.80–1.00 m target band. The two original baseline trials from the everyday evaluation had the same outcome. The largest closing displacement at the end of a new trial was 0.196 m. Retain the original checkpoint as the baseline.

| Motion Model configuration | Final distance, repeats 1 / 2 (m) | Facing P95, repeats 1 / 2 (°) |
| --- | ---: | ---: |
| Original baseline | 1.989 / 1.976 | 11.3 / 44.8 |
| Supervised fit, validation checkpoint (step 100) | 1.977 / 1.985 | 12.8 / 12.7 |
| Supervised fit, final checkpoint (step 1800) | 2.007 / 1.999 | 35.1 / 33.7 |
| Original weights, demonstration warmup posture | 1.895 / 1.982 | 61.3 / 42.5 |
| Step 1800 fit, demonstration warmup posture | 1.863 / 1.892 | 18.4 / 16.8 |
| Slower startup histories, demonstration posture, validation checkpoint (step 200) | 1.804 / 1.923 | 29.3 / 16.2 |
| Slower startup histories, demonstration posture, final checkpoint (step 1800) | 1.925 / 2.072 | 7.3 / 9.8 |

Each run used measured 86-dimensional observations, the approach mask, the model's own pelvis yaw, 0.4 s replanning and 0.2 s publication. The receiver preserved all 40 cached suffixes in each trial and logged zero skill-phase heading resets. There were zero visitor contacts. Facing P95 and distance-band occupancy are scored from 7 s onwards. The everyday pilot requires at least 75% in band, the entire final two seconds in band, and facing P95 at most 15°. The original pilot checks also apply. The visitor remained stationary throughout. Each configuration has two independent starts. Mutual approach, skill transitions and physical robot behavior are outside this experiment.

[MuJoCo comparison, repeat 1](baseline_candidate.mp4) · [Measured distance and facing curves](distance_facing.png) · [Trial IDs, checks and checkpoint hashes](summary.json)

## Training and diagnosis

Data Collection owns the [selection](../../../data_collection/data/datasets/approach_forward_v1/manifest.jsonl). Each source passed both the collection validator and its native behavior check. Four distinct episodes supplied training windows and two other route groups supplied validation windows. The front demonstration includes walking, standing and a later visitor departure. Its labels here end at 12.5 s, before the departure at 14 s. The remaining intervals are in the [training configuration](../../../motion_models/config/forward_fit.yaml). The [selection validation](selection_validation.json) checked all six episodes. The trainer verified the trajectory and metadata checksums. Both fits used seed 26, batch size 96 and learning rate 0.00008.

On 30 overlapping histories in the first three seconds of the *training* demonstration, the average absolute error in the twelve leg joints dropped from 0.165 to 0.019 rad after 1800 updates. These predictions cover 12 future knots per history. The demonstration first reached the distance band at 3.43 s and measured 0.896 m at 7 s. [Baseline diagnostic](baseline_diagnostic.json) · [Validation-selected model](flow_checkpoint_diagnostic.json) · [Final model](flow_final_diagnostic.json)

The initial robot posture differed between the teacher and the standard model warmup. In the first ordinary-fit rollout, the mean initial joint-angle difference from the teacher was 0.099 rad. Using the teacher's first static reference frame as the warmup target reduced this to 0.046 rad. This changes the candidate's 29 initial joint targets and pelvis roll/pitch. The existing runtime sets yaw from G1 at startup. All subsequent motion is autonomous.

The slow-start fit applies six motion scales to the first 67 robot-state channels of selected training histories between 0.36 and 2.8 s in the frontal episode. Each scaled history keeps its visitor inputs, skill label and original future expert target. This is a training-only augmentation of an existing episode. It adds no independent examples of recovery from a failed start.

To locate the shortfall, compare the peak-to-peak difference between left and right hip pitch over the first four seconds of repeat 1. With the ordinary final fit, the published reference, SONIC's received target and the measured G1 motion span 0.187, 0.187 and 0.102 rad respectively. With the validation-selected slow-start fit they span 0.918, 0.918 and 0.724 rad. The teacher's reference and measured spans were 1.297 and 1.381 rad. Larger initial leg motion helped G1 move a short distance. These runs still lack sustained forward travel. The next targeted comparison would label the model's own state when this movement stalls and measure whether it can complete successive steps.

## Reproduction

Use the isolated runtime and native executable described in the [everyday benchmark at its recorded revision](https://github.com/austinchao886/humanoid_social_interaction/blob/abe5cc0b25729b471557874df43c33a4626850d4/evaluation/experiments/approach_daily_v1/README.md). It includes the standing clip, data conversion/validation, the masked trainer with fixed-horizon checkpoint output, the cached-heading receiver and the standard frontal route. Provision the six checksummed episode directories and the original checkpoint under their workspace paths. Its SHA-256 is `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`. The native executable SHA-256 is `09534d02d8b8bc62cd1831cd86b64652fb0ab6fa43136fdc00d925fbf6221a09`.

The workspace source includes this experiment's Data Collection selection, both training YAML files, three Motion Model scripts, Motion Model test and two Evaluation scripts. The trainer change from the original [training.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/bea1d65/evaluation/experiments/approach_forward_v1/training.patch) is part of `motion_models/scripts/train_masked_flow.py`. It enables an optional training-window augmentation in the approach-capable trainer. The original training command and model interfaces are preserved when this setting is absent.

From the runtime root, in the pinned SONIC Python environment, run the selection and unit checks.

```bash
selection=data_collection/data/datasets/approach_forward_v1
python -m data_collection.scripts.validation.validate_selection "$selection" --for-training
python -m unittest discover -s motion_models/tests -q
python -m unittest discover -s evaluation/tests -q
```

The training launcher runs on the Linux host. Use a fresh output directory for every training or evaluation run.

```bash
prior=motion_models/outputs/approach_native_round1/final.pt
MOTION_PRIOR="$PWD/$prior" bash motion_models/run_files/train_masked_flow.sh approach_forward_fit_v1 \
  --config motion_models/config/forward_fit.yaml --save-final
```

In the pinned SONIC Python environment, prepare the independent posture controls.

```bash
manifest=data_collection/data/datasets/approach_forward_v1/manifest.jsonl
standing=motion_models/outputs/approach_forward_standing
python -m motion_models.scripts.set_experiment_warmup_pose motion_models/outputs/approach_native_round1/final.pt \
  "$manifest" approach_visitor_v1 "$standing/prior.pt"
python -m motion_models.scripts.set_experiment_warmup_pose motion_models/outputs/approach_forward_fit_v1/final.pt \
  "$manifest" approach_visitor_v1 "$standing/fit.pt"
```

On the host, train the augmented candidate and launch the recorded variants under the everyday benchmark's `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP` settings.

```bash
models=motion_models/outputs
MOTION_PRIOR="$PWD/$models/approach_forward_standing/prior.pt" bash motion_models/run_files/train_masked_flow.sh \
  approach_forward_slow_start --config motion_models/config/forward_slow_start.yaml --save-final
out=evaluation/outputs/approach_forward_replay
for pair in flow_best:approach_forward_fit_v1/checkpoint.pt flow_final:approach_forward_fit_v1/final.pt \
            posture_prior:approach_forward_standing/prior.pt posture_fit:approach_forward_standing/fit.pt \
            slow_best:approach_forward_slow_start/checkpoint.pt slow_final:approach_forward_slow_start/final.pt; do
  for repeat in 1 2; do
    python3 -B -m evaluation.scripts.run_forward_fit "$out" "${pair%%:*}" "$models/${pair#*:}" "$repeat" || exit 1
  done
done
```

In the pinned SONIC environment run `python -m evaluation.scripts.assess_forward_fit evaluation/outputs/approach_forward_replay evaluation/outputs/approach_daily_v1` with the archived baseline trials under the same outputs parent as the baseline bundle. The assessor checks settings, weights, timestamps, the native packet audit and the pilot scores against the raw 200 Hz trace. On the experiment host, `evaluation/outputs/approach_forward_v1/` contains the configs, log pointers, supervised diagnostics, per-packet audits, CSV curves and video. Each trial directory listed in [summary.json](summary.json) retains native logs, trajectories and a full replay. Candidate artifacts remain in the three separate `motion_models/outputs/approach_forward_*` directories.
