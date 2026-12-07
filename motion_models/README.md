# Motion Models

## Current model: Masked Flow + IntentArm

The default Sim Evaluation checkpoint is `motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt`.
It contains both the whole-body model and the arm network for `wave_greet` and `beckon`.
Run these commands from the workspace root.

| Task | Where to run | Command |
|---|---|---|
| Train a fresh checkpoint | Linux host | `bash motion_models/run_files/train_masked_flow.sh` |
| Predict references for one recorded episode | SONIC container | `bash motion_models/run_files/infer_masked_flow.sh "$checkpoint" "$episode" "$output"` |
| Evaluate the default checkpoint in simulation | Linux host | `bash evaluation/run_files/evaluate.sh --scenario turn_in_place` |
| Select a checkpoint interactively | Linux host | `bash evaluation/run_files/evaluate.sh --serve` |

The active training configuration is [config/config.yaml](config/config.yaml). To run inference or evaluation after cloning, provision the checkpoint at the default path above or select another compatible checkpoint. Git ignores the trained weights.

Training reads the MLP100 initialization weights from the sibling workspace
`socialnav_humanoid_ws`. Offline inference uses the trained checkpoint and the
episode's matching JSON metadata. Choose a new output filename for each prediction.

Example inside the SONIC container:

```bash
checkpoint=motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt
episode=data_collection/data/processed/multi_skill/wave_greet_beckon_recovery_v2/episodes/intent26-wb-08-c-normal.npz
output=motion_models/outputs/offline_wb_08.npz
bash motion_models/run_files/infer_masked_flow.sh "$checkpoint" "$episode" "$output"
```

A successful prediction prints the reference-frame and replan counts. The new NPZ contains `time_s`, `joint_names`, the per-frame `sonic_reference`, and the planned windows in `future_references` with their `future_start_frames`.

The model architecture, historical benchmark commands and results are documented in [Masked Flow](MASKED_FLOW.md).

## Archived baseline

The Git tag `motion-models-before-baseline-cleanup` contains the first-generation
MLP, its shell entry points, and the historical benchmark and scoring scripts.
For their original commands, run
`git show motion-models-before-baseline-cleanup:motion_models/MASKED_FLOW.md`.

## Terminal approach from 2 m

The [terminal approach fit](../evaluation/experiments/approach_terminal_v1/README.md) fine-tunes the step-1200 midrange checkpoint on verified expert windows. It archives separate validation-selected and fixed-horizon weights. From the reconstructed workspace root on the host, run `MOTION_PRIOR="$PWD/motion_models/outputs/approach_midrange_v1/final.pt" bash motion_models/run_files/train_masked_flow.sh approach_terminal_v1 --config motion_models/config/approach_terminal_v1.yaml --save-final` into a fresh model output directory.
