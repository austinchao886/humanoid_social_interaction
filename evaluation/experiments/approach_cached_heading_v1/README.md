# Preserve SONIC heading on cached left-yield windows

Preserving heading reduced measured facing error in all four matched pairs. All eight rollouts completed without visitor contact. Both repetitions from start B still cleared the lane. From start A the G1 yielded too little and missed the comfort and lane-clearance checks in both repetitions.

| Start and repeat | Facing P95, reset / keep | Time within 15°, reset / keep | Lateral shift at pass, reset / keep | Closest gap, reset / keep |
|---|---:|---:|---:|---:|
| A · 0.99 m / +6° · 1 | 89.2° / 34.4° | 28.8% / 54.6% | 1.22 / 0.35 m | 0.98 / 0.50 m |
| A · 0.99 m / +6° · 2 | 90.5° / 24.3° | 31.9% / 71.1% | 1.05 / 0.49 m | 0.97 / 0.64 m |
| B · 1.02 m / −8° · 1 | 47.9° / 15.9° | 20.5% / 94.3% | 1.13 / 0.75 m | 1.00 / 0.91 m |
| B · 1.02 m / −8° · 2 | 71.6° / 17.4° | 9.6% / 78.1% | 1.48 / 0.89 m | 1.01 / 0.98 m |

The facing measures use the angle between measured torso heading and the pelvis-to-visitor direction. The existing gate starts when the visitor starts walking at 2.5 s and requires P95 ≤15° and peak ≤35°. Every run missed the P95 threshold. All four controls passed the lateral, lane-clearance and comfort checks. The keep arm passed those three checks twice. The separate first-step deadline failed in all eight runs.

![Measured facing error across both starts and repetitions](facing_error.png)

## Matched inputs and native behavior

Both conditions used the direct pelvis-yaw prediction from `motion_models/outputs/approach_native_round1/final.pt` (SHA-256 `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`). Both ran the same locally built native executable. Both received 83 protocol-v1 windows, including 41 cached windows, and made 42 new plans in 16.5 s. The warmup, observation loop, 0.4 s replanning and 0.2 s publication cadence came from the preceding experiment. Both controls and treatments were rerun. No training, new dataset or external facing controller was involved.

The only treatment switch was the native handling of a verified cached suffix. On a unit-stride v1 catch-up the receiver compares the overlapping global frame range, joint positions, joint velocities and body quaternions. On a match, the treatment preserves the robot heading, delta heading and reference-root anchor, including the controller's independent frame-zero initialization. An explicit pending reset is still honored. New streams and genuine discontinuities retain the existing handling. Both arms keep accepting the window and restarting playback at its local frame zero.

Each native log recorded 41 equal-end catch-ups and 41 cursor restarts during the skill. Heading resets occurred 41 times per control run and zero times per treatment run. The treatment also logged zero delta resets, reference-root resets and streamed frame-zero anchor writes during the skill. Initialization and standing warmup are counted separately in [summary.json](summary.json). The analysis matched every outgoing window to the native receiver and verified continuous streamed playback. Native debug has its own emission clock and supplied 825–829 consecutive matched samples per trial, with gaps of at most 35 ms in physics time. The physical facing curves use all 3,300 measured substeps per rollout.

All four physics and model-history digests matched the archived prefixes. Predictions and the complete first motion plan were bit-identical within each pair. Native controller initialization ran independently; the largest paired initial joint-command difference was 0.0132 rad. Results cover two starts and two repeats.

## Replays and reproduction

The host archive `evaluation/outputs/approach_cached_heading_v1/` contains two H.264 replays, the actual configs and run logs, the facing CSVs, packet audits and binary checksums. Each replay shows A then B. The left panel resets heading on cached motion and the right panel preserves it. The [summary](summary.json) links each condition to its raw trial directory including the native log, contact trace and controller telemetry.

1. Use this workspace and restore the [PR #14 archived prefixes](../approach_cache_resend_v1/README.md). The study's evaluation changes, originally [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/5e66b59/evaluation/experiments/approach_cached_heading_v1/runtime.patch), are part of the workspace source as the `keep_cached_heading` setting.
2. Make a private copy of the provisioned SONIC vendor tree pinned at `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`, including its models and configured build tree. Apply [sonic.patch](sonic.patch) in that copy. Export its absolute path as `APPROACH_VENDOR`. The original vendor deployment stays usable. Both arms of this experiment used native executable SHA-256 `09534d02d8b8bc62cd1831cd86b64652fb0ab6fa43136fdc00d925fbf6221a09`.
3. Rebuild the private executable with the pinned evaluation image:

```sh
docker run --rm --pull=never --network none --cpus 4 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$APPROACH_VENDOR:/sonic" -v "$APPROACH_VENDOR:/workspace/vendor/GR00T-WholeBodyControl" \
  -w /sonic/gear_sonic_deploy --entrypoint /bin/bash \
  sha256:a7d56cf5de7361b83d64ca465efc3da71ef243ea1b00507bf343def9578e6963 \
  -ec 'cmake --build build --target g1_deploy_onnx_ref -j3'
```

4. Set `EVALUATION_STAND_CLIP` to the provisioned standing clip. From the runtime root the matched runner calls the normal `evaluation/run_files/evaluate.sh` entry point:

```sh
out=evaluation/outputs/approach_cached_heading_replay
for start in A B; do
  for repeat in 1 2; do
    python3 -B -m evaluation.scripts.run_cache_resend_pair "$out" "$start" "$repeat" --cached-heading || exit 1
  done
done
```

5. In the pinned SONIC Python environment, from the runtime root, run the assessment and renderer:

```sh
out=evaluation/outputs/approach_cached_heading_replay
python -m evaluation.scripts.assess_cache_resend "$out" --cached-heading
for r in 1 2; do
  python -m evaluation.scripts.render_pelvis_yaw "$out" "$r" --cached-heading || exit 1
done
```

The H.264 captures use the same ffmpeg image and encoding settings as the evaluation entry point. Verification included the evaluation (20), Motion Model (3) and Robot Control (27) unit tests, and 28 native tests. The remaining native forward-kinematics test could not run because its expected `reference/bones_072925_test/` fixture is absent from the provisioned vendor tree. Both patches passed forward and reverse applicability checks. All eight configs generated by the reproduction recipe matched the executed inputs.
