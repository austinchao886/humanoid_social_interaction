# Left yield with model-predicted pelvis yaw

The model-yaw option cleared the lane and avoided visitor contact on all four matched starts. Its torso-facing P95 was 40.6–87.9°, above the 15° gate in every case. The current output contacted the visitor on two starts. Both modes passed 0/4 full routes.

## Comparison conditions

- Frozen checkpoint `motion_models/outputs/approach_native_round1/final.pt`, SHA-256 `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`, from the [native teacher experiment](https://github.com/austinchao886/humanoid_social_interaction/pull/12).
- Same visitor starts A (0.99 m / +6°) and B (1.02 m / −8°). Two independent warmup captures per start. Each current/model pair uses the same measured MuJoCo integration state, visitor geometry and policy warmup history immediately before the first live decision. The first raw network forecast and every non-yaw column in the initial published plan were identical within each pair. Each rollout has its own native tracker process.
- Both variants run 16.5 s, observe at 50 Hz, infer every 0.4 s and publish windows every 0.2 s. **Current** applies the existing visitor-based overwrite of the pelvis yaw column. **Model** uses the network's relative yaw converted to world coordinates, with the same interpolation and overlap blending used for the rest of the trajectory. The experiment added no demonstrations or weight updates.

| Start / repeat | Torso facing P95, current → model | Minimum distance, current → model | Visitor contact, current → model | Signed shift at passage, current → model |
|---|---:|---:|---|---:|
| A / 1 | 106.0° → 74.1° | 0.816 → 0.977 m | no → no | +0.96 → +1.29 m |
| A / 2 | 117.5° → 64.0° | 0.529 → 0.963 m | yes → no | +0.57 → +1.35 m |
| B / 1 | 74.3° → 40.6° | 0.688 → 1.005 m | no → no | +0.71 → +1.18 m |
| B / 2 | 88.3° → 87.9° | 0.380 → 1.007 m | yes → no | +0.61 → +0.96 m |

Facing admission requires torso error P95 ≤15° and maximum ≤35° after visitor motion onset. The safe-passage checks also require the correct lateral displacement and corridor clearance, ≥0.75 m minimum distance and no visitor contact. The separate first-step deadline passed once for current output and zero times for model yaw. The sample covers two geometries and shows substantial run-to-run variation.

## Where the turn is lost

1. **The current outgoing heading can reach the bearing to the visitor while the native target stays close to the measured pelvis.** At 16.00 s in A/1 the world-frame visitor bearing was −123.3°, the outgoing nominal frame was −124.0°, the native target was −19.6°, the measured pelvis was −18.7° and the torso was −15.6°. Across the four current runs, the post-passage median absolute outgoing-to-native gap was 57.6–98.7°. On the model-yaw runs it was 6.8–11.9°. The post-passage median native-target-to-measured-pelvis gap was 0.4–2.3° across all eight.
2. **The SONIC log records the same reset pattern in every rollout.** In the middle of each 0.4 s model cycle, the 0.2 s publisher resends the remaining cached plan. Its final frame index equals the previous window's final frame. The native merger reports `forcing catch-up` and `did_catchup=1`, then logs a heading reset. This occurred on all 41 cached publications per rollout, 328 events overall. In every event the logged initial reference quaternion matched one of the first two quaternions of the delivered window to better than 0.0001° rotation distance. At 15.8 s in A/1 current mode, the reference reset yaw was −124.0°, the robot reset yaw was −19.6° and the resulting yaw offset was +104.4°. The paired comparison kept this behavior in both conditions. Its independent effect on route success remains unmeasured.
3. **The network also predicts a limited turn.** In the direct-model runs after passage, the per-run median forecast at +0.4 s turned 9.9–15.0° right of the measured pelvis at issue time. At the forecast's target time the actual bearing was 22.9–66.4° right of that starting pelvis heading (per-run medians). These are different closed-loop trajectories after the identical starting states. The result identifies a residual model-side error even when the outgoing overwrite is bypassed.

The native target comes from `g1_debug.base_quat_target`. All 825 packets per rollout aligned to unique measured MuJoCo substeps using the 29 joint positions, and the native mode at every admitted packet was `streamed`. The nominal outgoing trace is indexed by reference frame. Native playback has its own frame clock and applies a heading transform. The plots preserve that distinction.

The pinned vendor implementation is GEAR SONIC commit `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`. In `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/`, `streamed_motion_merger.hpp` handles non-advancing window ends and `zmq_endpoint_interface.hpp` requests heading reinitialization on catch-up. `UpdateHeadingState()` in `src/g1_deploy_onnx_ref.cpp` stores the robot and reference headings. `include/output_interface/output_interface.hpp` applies the heading offset when emitting the debug target.

## Measured traces and replays

Each figure uses the initial measured pelvis yaw as the common zero within its panel. Network outputs are converted from relative yaw to world yaw and interpolated before overlap blending. The raw curve uses only the most recent forecast issued by the time displayed. The outgoing curve uses the normalized float32 quaternion for that target frame from the latest window already published. Right at a replan the raw curve begins at its measured anchor. Separate forecast CSVs preserve the network knots at +0.1, +0.4 and +1.2 s, their true target times, and the corresponding yaw from the window sent at issue time. Circular differences are wrapped before computing errors.

![Heading trace, matched repetition 1](yaw_repeat_1.png)

![Heading trace, matched repetition 2](yaw_repeat_2.png)

[Full trial IDs, matching digests and measurements](summary.json). The Linux workspace retains the eight original trial directories in `evaluation/outputs/` and the comparison bundle in `evaluation/outputs/approach_pelvis_yaw_v1/`. Each of `repeat_1.mp4` and `repeat_2.mp4` shows start A followed by start B, current on the left and model yaw on the right. The camera follows measured physics poses; the small compass shows measured torso and visitor bearing.

## Reproduction on the experiment host

The study's runtime changes are part of the workspace source: the yaw trace and direct model yaw option in `evaluation/scripts/run_trial.py`, the paired start in `evaluation/scripts/paired_start.py` and the yaw output in `motion_models/scripts/masked_inference.py`. The original runs used commit `08deb0a225ba938e88669e9ea4e8e7c4756bc4a5` with the native round-one and instrumentation patches applied; both patches remain in Git history at [ac6f80b](https://github.com/austinchao886/humanoid_social_interaction/blob/ac6f80b556060659ffa2f9c3506ce6608146d44f/evaluation/experiments/approach_native_round1/runtime.patch) and [3f323ac](https://github.com/austinchao886/humanoid_social_interaction/blob/3f323ac/evaluation/experiments/approach_pelvis_yaw_v1/runtime.patch). Copy the [input directory](inputs/) into the workspace path the pair script reads, and provision the checkpoint above and the usual evaluation runtime assets.

From the Linux GPU workspace root, run the host entry point for each matched pair:

```sh
for start in A B; do
  for repeat in 1 2; do
    bash evaluation/run_files/run_pelvis_yaw_pair.sh "$start" "$repeat" || exit 1
  done
done
```

From the same root in the pinned SONIC Python environment, reconstruct the figures, CSVs and side-by-side captures:

```sh
out=evaluation/outputs/approach_pelvis_yaw_v1
python -m evaluation.scripts.assess_pelvis_yaw "$out"
python -m evaluation.scripts.render_pelvis_yaw "$out" 1
python -m evaluation.scripts.render_pelvis_yaw "$out" 2
```

The assessment verifies pairing, inference/publication indices, outgoing quaternion norms, native packet alignment, reset evidence and checkpoint identity. The comparison captures can be encoded to H.264 with the same ffmpeg image used by `evaluation/run_files/evaluate.sh`.
