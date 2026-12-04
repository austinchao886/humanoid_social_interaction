# Motion Models

For the masked wave/beckon checkpoint, closed-loop results, and reproduction commands, see [Masked Flow](MASKED_FLOW.md).

The first model learns wave_greet and beckon from normal episodes in
wave_greet_beckon_recovery_v2. It uses the dataset's train and validation groups.
Preparation keeps the opening of each episode and uses the recorded skill schedule.
Prediction windows end before the next command change.

From the workspace root inside the existing sonic_tracker container, run:

```bash
bash motion_models/run_files/train.sh
```

Edit training settings in `config/config.yaml`. Each completed run gets a directory
under `outputs/` with the weights, training-only normalization, joint order,
resolved settings, manifest hash, and per-epoch training and validation metrics.
The selected epoch has the lowest validation joint-angle MAE.

The shared feature builder takes joint positions, joint velocities, pelvis tilt,
and the visitor's bearing in G1 coordinates from the latest observation history.
The current skill is one-hot encoded. The per-skill allowlists in
`observation_masks` are saved in the checkpoint. Visitor distance, facing and
velocity occupy fixed columns. Masked columns are zero after normalization
throughout the history, and attention is excluded. The online-facing feature
builder receives measured state only. The model predicts future SONIC reference angles relative to the current
measured pose, using 29 joints and pelvis roll, pitch, and yaw. Returned angles
are absolute in the source conventions. The default horizon is 10 frames at 50 Hz.

To inspect an offline prediction, supply the checkpoint path printed by training
and the path to a core episode NPZ:

```bash
bash motion_models/run_files/infer.sh "$checkpoint" "$episode" --frame 200 --skill wave_greet
```

Add `--output path/to/prediction.npz` to save the predicted `sonic_reference`
with episode-relative timestamps, joint names, skill and source frame.
