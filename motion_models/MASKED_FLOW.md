# Masked wave and beckon

The selected checkpoint and its simulation evidence are in `outputs/masked_wave_beckon_v1/`. See [the measured results](MASKED_FLOW_RESULTS.md) for measured results. The model has a 7-frame observation history and 12 future whole-body knots covering 1.2 seconds. It replans every 10 measured ticks at 50 Hz. A command-conditioned arm network learns the two gestures. The reference generator interpolates the knots, blends successive plans, bounds joint changes, and limits pelvis heading correction toward the visitor to 32 degrees per second.

The single checkpoint contains the two trained state dictionaries, normalization vectors, joint order, timing contract, standing pose, mask and provenance hashes. Its standalone Python entry point is `motion_models.scripts.masked_inference.MaskedReferencePolicy`. The training and inference code in this workspace share the same feature builder. The environment features for both skills are the unit bearing expressed in the G1 pelvis frame. The two direction components use a fixed 2 m scale for compatibility with the pretrained encoder. The visitor's distance, yaw, velocity and attention cannot change the resulting observation at a fixed bearing.

## Rerun on the Linux workstation

Run the following commands from `/home/adcs-public-robot/Documents/humanoid_motion_ws` on `codex/masked-wave-beckon`.

Train into a fresh output directory using the MLP100 initialization and the published YAML settings. The script mounts the selected old checkpoint and the source dataset read-only. The trained model can subsequently be loaded from this workspace alone.

```bash
bash motion_models/run_files/train_masked_flow.sh masked_flow_my_run
```

Load the delivered checkpoint inside the existing SONIC image and make an offline prediction on a validation episode. Pick a fresh output file when repeating this command.

```bash
docker exec -w /workspace/humanoid_motion_ws sonic_tracker /opt/sonic-teleop/bin/python \
    -m motion_models.scripts.predict_masked \
    motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt \
    data_collection/data/processed/multi_skill/wave_greet_beckon_recovery_v2/episodes/intent26-wb-08-c-normal.npz \
    motion_models/outputs/offline_wb_08.npz
```

For current Sim Evaluation, use `bash evaluation/run_files/evaluate.sh --scenario turn_in_place` on the Linux host.

## Reproduce the historical benchmark

For the historical comparison, the host command starts a task-owned worker with isolated loopback networking, GPU 1, native SONIC, and the original MuJoCo physics harness. It prints the output directory. The experiment runner uses SONIC's official ZMQ manager for headless startup. The familiar manual simulator/controller terminals are independent of this worker.

```bash
python3 -m motion_models.scripts.benchmark candidate combined \
    --checkpoint motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt
python3 -m motion_models.scripts.benchmark legacy combined
python3 -m motion_models.scripts.benchmark main combined \
    --checkpoint motion_models/outputs/wave_beckon_20261204T221049802445Z/checkpoint.pt
```

Scenario names are `combined`, `front`, `turn_in_place`, `wave_left`, `wave_right`, `beckon_left`, `beckon_right`, `wide`, and `wide_clearance`. The combined scenario issues wave at 0 s, beckon at 12 s, then wave at 24 s. The pretrained comparison model and historical test harness are read from the sibling workspace `socialnav_humanoid_ws`. The committed 10-frame MLP uses the same neutral warmup as the other policies; the reference transport holds the last predicted pose beyond its 10-frame horizon until its next replan.

Generate the continuous and comparison videos by passing the two printed run paths and a new destination.

```bash
bash evaluation/run_files/render.sh "$candidate_run" evaluation/outputs/continuous.mp4
bash evaluation/run_files/render.sh "$legacy_run" evaluation/outputs/comparison.mp4 --compare "$candidate_run"
```

The checkpoint bundle's `REPRODUCE.md` records the commands at training time. Use the Evaluation commands above to render those recordings with the current workspace.

The simulation clock in the videos starts after SONIC's standing initialization and the shared 175-tick warmup. The first gesture uses the recorded startup envelope, which begins opening at 3.42 s and reaches full scale at 4.60 s. Subsequent Brain commands use the 0.92 s blend. Measured onset is reported separately in the results. Simulator state and visitor position are read fresh each tick, and scoring and rendering use the post-step physical G1 trajectory.
