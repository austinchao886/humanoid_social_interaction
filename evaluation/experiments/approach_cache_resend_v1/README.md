# Cached-window publication during left yield

Suppressing the interim cached publication eliminated all skill-phase heading resets in four native SONIC rollouts. All four still missed the facing criterion and contacted the visitor. The four controls that resent the cached window cleared the lane without contact.

Both arms used the direct pelvis yaw from the Motion Model, checkpoint `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`, and the same 20-tick (0.4 s) replanning period. MuJoCo, observation history and the policy continued stepping in both conditions. Each simulation ran for 16.5 s after standing warmup. Only the publication of the cached remainder at the intervening 10-tick mark differed. No training or data collection was involved.

| Start | Repeat | Facing P95, resend / new only | Closest distance, resend / new only | Lateral shift at pass, resend / new only |
|---|---:|---:|---:|---:|
| A · 0.99 m / +6° | 1 | 52.1° / 63.4° | 0.97 / 0.30 m | 1.08 / 0.32 m |
| A · 0.99 m / +6° | 2 | 84.7° / 41.5° | 0.97 / 0.51 m | 0.85 / 0.54 m |
| B · 1.02 m / −8° | 1 | 72.8° / 54.9° | 1.01 / 0.32 m | 1.42 / 0.25 m |
| B · 1.02 m / −8° | 2 | 87.5° / 63.3° | 1.01 / 0.31 m | 0.95 / 0.31 m |

The native receiver processed all 83 versus 42 skill publications per rollout. Each of the 41 cached publications repeated the preceding window end and triggered catch-up, a heading reset, a delta-heading reset and reference-root reinitialization. The new-only runs logged zero such events after the first skill publication. Both arms had three to five heading resets during controller initialization and standing warmup. The native controller played streamed motion at all 825 matched skill samples in every trial.

All paired physics and model-history digests matched the archived starting states from the previous study. The first predicted yaw sequence and the full first motion plan were bit-identical within each pair. Native SONIC ran as a separate live process. Its initial joint command differed by up to 0.0233 rad across paired arms. The comparison covers two starts with two repetitions each. Both the effective stream cadence and the receiver's reset behavior change when the cached publication is suppressed, so these runs cannot assign the contact regression specifically to heading resets.

![Measured facing error in both conditions and all four matched pairs](facing_error.png)

Facing error is the absolute angle between measured torso heading and the pelvis-to-visitor bearing, sampled at 200 Hz. The vertical dotted line marks visitor motion onset at 2.5 s. The shaded vertical intervals show measured contact with the visitor proxy in the corresponding treatment color. The green horizontal band ends at 15° and the dashed line is at 35°. Evaluation starts at visitor motion onset and requires P95 ≤15° and maximum ≤35°. The existing time-gated first-step check passed in 0/8 runs.

The archived bundle `evaluation/outputs/approach_cache_resend_v1/` holds H.264 replays `repeat_1.mp4` and `repeat_2.mp4`, four 200 Hz facing CSVs, eight packet audits and the actual trial configs and logs. Both videos show start A followed by B, with cached resend on the left and new-only on the right. The [trial summary](summary.json) includes all trial identifiers, startup and skill counts, route and first-step metrics. Raw native logs and physics traces live in the corresponding trial directories on the Linux experiment host.

## Reproduction

The original runs used a disposable worktree of the evaluation runtime at `08deb0a225ba938e88669e9ea4e8e7c4756bc4a5` with the PR #12, #13 and #14 runtime patches applied. Those changes are now part of the workspace source, so reproduce from the workspace with the native SONIC vendor/runtime assets and the fixed checkpoint under `motion_models/outputs/approach_native_round1/final.pt`. The preceding [direct-yaw study](https://github.com/austinchao886/humanoid_social_interaction/blob/3f323aca85cb6c46cb0913495068e6b9d1088805/evaluation/experiments/approach_pelvis_yaw_v1/README.md) describes its inputs. Copy the PR #13 inputs A and B under `evaluation/experiments/approach_pelvis_yaw_v1/inputs/`. Restore the four archived physics prefixes at the relative paths in [prefixes.json](prefixes.json).

The opt-in `resend_cached_window` setting of `evaluation/scripts/run_trial.py` replaces the original [runtime.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/8d531fe/evaluation/experiments/approach_cache_resend_v1/runtime.patch). It preserves the existing default publication behavior. Set `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP` to the provisioned host assets when using a worktree.

From the runtime root, run the paired conditions through the standard evaluation entry point:

```sh
out=evaluation/outputs/approach_cache_resend_replay
for start in A B; do
  for repeat in 1 2; do
    python3 -B -m evaluation.scripts.run_cache_resend_pair "$out" "$start" "$repeat" || exit 1
  done
done
```

The runner checks each prefix checksum. Use a fresh output directory for a rerun. Inside the pinned SONIC Python environment, with the runtime as the working directory, run:

```sh
out=evaluation/outputs/approach_cache_resend_replay
python -m evaluation.scripts.assess_cache_resend "$out"
for r in 1 2; do
  python -m evaluation.scripts.render_pelvis_yaw "$out" "$r" --cache-resend || exit 1
done
```

Encode the comparison captures with the same H.264 ffmpeg image as `evaluation/run_files/evaluate.sh`. The analysis checks checkpoint identity, full-length physics and native playback, pair and first-plan equality, native receipt of every publication and independent agreement with the workspace facing metrics. The evaluation and Motion Model unit suites passed (20 and 3 tests).
