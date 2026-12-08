# Midrange teacher takeover after two or three autonomous steps

The fixed-horizon candidate advanced beyond the 1.4–1.8 m intervention range in four of four independent MuJoCo trials. It completed the 16 s trials at 1.082, 1.082, 1.067 and 1.318 m. The closest measured distance was 1.051 m. Neither new snapshot reached the 0.80–1.00 m band in any trial, so the full approach-and-hold goal remains open. All eight new autonomous trials completed without visitor contact.

| Starting point or candidate | Final distance across repeats (m) | Longest sequence of alternating forward steps | Facing P95 from 7 s (degrees) | Entered distance band |
| --- | --- | --- | --- | --- |
| Parent, previous fit step 400 | 1.987, 1.474, 1.451, 1.790 | 0, 3, 3, 1 | 7.5, 14.5, 12.4, 19.7 | 0/4 |
| Midrange fit, validation-selected step 100 | 1.957, 1.793, 2.019, 1.488 | 1, 2, 1, 3 | 9.8, 21.2, 6.6, 30.6 | 0/4 |
| Midrange fit, fixed horizon step 1200 | 1.082, 1.082, 1.067, 1.318 | 3, 6, 2, 2 | 12.7, 4.1, 17.1, 14.4 | 0/4 |

The four fixed-horizon trials ended with 0.002–0.009 m maximum pelvis drift over their final 2 s, showing that G1 stood still too far away. Three of these four satisfied the existing facing limit of 15° P95. All candidates use the original 86D interface, direct learned pelvis yaw and native SONIC tracking. The checker verified 40 decisions and 80 publications per run, all cached suffixes preserved, and zero heading resets in the skill segment. Parent results reuse its four earlier independent trials with matching settings. The four repeats of each new snapshot were specified before evaluating the candidates.

[MuJoCo comparison](teacher_and_autonomous.mp4) · [Distance and facing error](distance_facing.png) · [Full results with footfalls and checkpoint hashes](summary.json)

The left panel shows capture 26, in which three forward steps occurred before the first confirmed teacher packet at a measured gap of 1.627 m. The right shows run 1 of the fixed-horizon candidate, chosen for its final distance near the four-run median. G1 uses only its own policy throughout the right panel. The curves include every admitted demonstration, the parent and both new snapshots. Dots indicate confirmed teacher handovers. Vertical marks and crosses indicate second and third alternating steps. Distance is horizontal pelvis-to-visitor separation; facing error is measured torso heading relative to the visitor bearing. Evaluation requires band occupancy ≥75% after 7 s, facing P95 ≤15°, the pilot checks, and a final two-second stationary hold within the band.

## Captures and labels

The learner starts 2 m from a stationary visitor and runs the step-400 parent with direct model pelvis yaw. It replans every 0.4 s, publishes every 0.2 s and preserves native heading when resending the cache. A scratch MuJoCo state checks floor contacts at 200 Hz. The capture gate requires two or three forward footfalls, with at least two alternating feet, a net advance of at least 3 cm per landing, and at least 40 ms in the air. The last qualifying alternating landings must be within 2 s of one another. A subset of attempts waits for three successive landings. The gap must be in [1.4, 1.8] m when the request is sent. Radial speed is measured over the preceding 0.32 s; it must previously have reached 0.06 m/s and then dropped to at most 0.035 m/s. Independent reconstruction on the physics prefix verifies feet, placement, times, measured gap and the first native planner packet.

| Capture | Learner steps | Gap at first teacher packet (m) | Teacher final gap (m) | Final facing P95 (°) | Expert windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 2 | 1.645 | 0.860 | 8.2 | 250 |
| 26 | 3 | 1.627 | 0.876 | 3.3 | 232 |
| 28 | 2 | 1.737 | 0.834 | 2.1 | 305 |
| 29 | 2 | 1.662 | 0.896 | 1.3 | 246 |

Of 32 attempts, 21 did not trigger and seven interventions failed the teaching criteria. One rejected simulation recorded visitor contact. Native turn-in-place was used to improve facing during collection. In the last capture configuration the native teacher maintains a standing command once it reaches the near-target pose and compensates persistent heading error before settling. Capture 20 used the earlier turning configuration. Each raw directory preserves its own settings and source patch. These collection commands end at the demonstration boundary; autonomous evaluation uses only the model and standard tracker. All four admitted captures are contact-free, reached 0.80–1.00 m and held it throughout the final 2 s with at most 5 cm pelvis drift and smoothed-speed P95 ≤0.06 m/s. Both facing checks passed at ≤15° P95, over the final 2 s and from first arrival through the end of the teacher clip. These gated cases represent specific stalls that the parent actually reached. [Attempt ledger](capture_attempts.json) · [Per-episode admission and alignment](admission.json)

The [selection](../../../data_collection/data/datasets/approach_midrange_v1/manifest.jsonl) adds these four recordings to the parent's eight training episodes and two validation episodes. All repeats from the same frontal takeover geometry remain in training. The existing split and prior sources were verified by checksum. Every supervised future knot uses a confirmed Native Teacher action, with genuine measured histories across the switch. For each new episode, supervise through the first complete two-second interval meeting distance, drift, speed and final-facing criteria. The complete held poses remain in the raw and processed archives. Independent alignment compares the 86D observation and 32D target against the synchronous native packet sidecar. The new recordings contribute 1,033 overlapping training windows. The loader reports 4,407 training windows including upstream augmentation and 781 validation windows before its evaluation subsampling.

The [supervised fit](../../../motion_models/config/midrange_fit.yaml) retains seed 26, batch size 96, learning rate 0.00005 and 1,200 optimizer updates. Validation-selected step 100 and fixed-horizon step 1200 are snapshots from the same run. The parent SHA-256 is `4bff99919847e41854f49dc46eec4b6de5f8f7d2f2feb12a9cb838eba04b2fac`; the original baseline retains `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`. No default model was promoted.

## Reproduction

Reconstruct the [PR #19 runtime at its pinned revision](https://github.com/austinchao886/humanoid_social_interaction/blob/64408fc362c2f2ac968f4df99ac9a945edaa6141/evaluation/experiments/approach_forward_takeover_v1/README.md), including the step-400 parent, upstream recordings, isolated native executable and standing clip. The study's collector and assessment changes, originally [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/0c8cda1/evaluation/experiments/approach_midrange_v1/runtime.patch), are part of the workspace source. Copy this study's data selection, training YAML, Data Collection test and Evaluation capture audit into their corresponding directories. Provision the accepted raw and processed recordings listed in the admission JSON for exact training replay. The canonical experiment host keeps these directories under `data_collection/data/{raw,processed}/approach_visitor/`.

From the Linux runtime root, use the same vendor and standing-clip environment as PR #19 to collect a fresh episode. Adding `third_step` as a third argument requires a three-step sequence. The collector prints the raw run ID. Finish the capture under a new collection ID. Fresh trajectories carry their own hashes and require a new selection.

```bash
parent=motion_models/outputs/approach_forward_takeover_v1/checkpoint.pt
bash data_collection/run_files/collect_approach.sh midrange_stall "$parent"
bash data_collection/run_files/finish_approach.sh "$run_id" "$collection_id"
```

In the pinned SONIC environment, verify the archived selection and audit an admitted prefix:

```bash
python -m data_collection.scripts.validation.validate_selection data_collection/data/datasets/approach_midrange_v1 --for-training
python -m data_collection.scripts.verify_forward_intervention data_collection/data/processed/approach_visitor/midrange_stall_26 motion_models/outputs/approach_forward_takeover_v1/checkpoint.pt
python -m evaluation.scripts.check_midrange_capture data_collection/data/raw/approach_visitor/run-YE7mMO3s
```

On the host, in a fresh runtime output directory, train and evaluate with:

```bash
models=motion_models/outputs
MOTION_PRIOR="$PWD/$models/approach_forward_takeover_v1/checkpoint.pt" bash motion_models/run_files/train_masked_flow.sh \
  approach_midrange_v1 --config motion_models/config/midrange_fit.yaml --save-final
out=evaluation/outputs/approach_midrange_replay
for variant in selected final; do
  file=checkpoint.pt
  if [ "$variant" = final ]; then file=final.pt; fi
  for part in "$variant" "${variant}_confirm"; do
    for repeat in 1 2; do
      python3 -B -m evaluation.scripts.run_forward_fit "$out" "$part" "$models/approach_midrange_v1/$file" "$repeat" || exit 1
    done
  done
done
```

Copy `admission.json` from this report into the replay bundle. From the pinned SONIC environment run `python -m evaluation.scripts.assess_forward_takeover evaluation/outputs/approach_midrange_replay evaluation/outputs/approach_forward_takeover_v1 --midrange`. Keep the parent's scripted trial directories under its bundle's outputs parent. The assessor verifies checkpoint, settings, trajectory timestamps and native packets, and writes the CSV, per-run results and figure. Use `python -m evaluation.scripts.render_forward_takeover` with that summary, an admitted raw capture, a completed scripted trial and a fresh MP4 path for synchronized playback.

The canonical host archive is `evaluation/outputs/approach_midrange_v1/` and the independent weights are under `motion_models/outputs/approach_midrange_v1/`. Verification includes 44 Data Collection, 4 Motion Model and 20 Evaluation tests. This study covers independent starts at one stationary frontal visitor geometry.
