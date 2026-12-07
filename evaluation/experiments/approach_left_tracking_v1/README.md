# Left-yield lateral tracking with heading preserved

The two A rollouts yielded 0.43 m and 0.50 m at visitor passage (the second reached 0.498 m). Their leg-pose forecasts already differed from the B rollout that cleared the lane. B also produced a short-yield rollout, with contact. All four used the same checkpoint and publication settings.

| Geometry | Run | Measured shift at pass | Facing P95 | Closest gap | Cleared lane | Visitor contact |
|---|---:|---:|---:|---:|---|---|
| A · 0.99 m / +6° | 1 | 0.429 m | 21.5° | 0.577 m | No | No |
| A · 0.99 m / +6° | 2 | 0.498 m | 37.0° | 0.653 m | No | No |
| B · 1.02 m / −8° | 1 | 0.803 m | 22.2° | 0.897 m | Yes | No |
| B · 1.02 m / −8° | 2 | 0.298 m | 49.0° | 0.457 m | No | Yes |

![Measured pelvis shift and facing error](shift_and_facing.png)

Dots mark the measured instant the visitor passed the pelvis along the visitor's course. The existing sidestep gate requires 0.50 m directed shift at passage and sufficient clearance during the encounter. The horizontal lines on the facing panels show the P95 (15°) and peak (35°) limits. P95 covers the interval from visitor motion onset at 2.5 s to the end of each rollout. B2 first contacted the visitor at 9.365 s, after the diagnostic interval below.

## Where the difference first appears

The Motion Model outputs 29 joint angles and world-frame pelvis roll, pitch and yaw after yaw de-anchoring. Its output contains no commanded world-space pelvis XY. A direct model-versus-measured translation comparison would therefore mislabel an inferred displacement as a prediction.

The interval from 4.5 to 8.0 s begins at the existing first-step scoring window and ends before visitor passage or contact in every trial. The first column below measures the largest of the two absolute lateral ankle displacements relative to the pelvis over the next 0.4 s of each raw forecast, averaged over forecasts wholly in the interval. It uses the model pose and forward kinematics without a support-foot assumption. All four stages in the next four columns use the same floor contacts from the measured rollout to infer signed lateral travel. Positive is left in the workspace's visitor-lane coordinate system.

| Run | Raw predicted ankle excursion | Raw FK | Sent FK | SONIC playback FK | Measured FK | Actual pelvis | Native leg tracking RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 8.4 cm | −0.221 m | −0.070 m | 0.000 m | 0.066 m | 0.106 m | 9.0° |
| A2 | 8.7 cm | −0.222 m | −0.053 m | 0.020 m | 0.118 m | 0.126 m | 9.2° |
| B1 | 14.1 cm | +0.123 m | +0.241 m | 0.257 m | 0.542 m | 0.624 m | 8.5° |
| B2 | 8.0 cm | −0.085 m | +0.033 m | 0.082 m | 0.089 m | 0.103 m | 8.7° |

All 701 native samples in this common interval could be matched to a unique globally indexed frame using their full 29-joint reference. Median native playback delay relative to the nominal reference frame was 115, 115, 115 and 120 ms for A1, A2, B1 and B2. The 12-leg-joint tracking errors were comparable. The successful B1 shift already had a larger forecast swing and a stronger leftward component before publication. All three short shifts had smaller raw lateral ankle excursions. Native tracking contributes additional differences, including sizeable motion from balance and contact. These closed-loop runs do not isolate a cause independent of prior robot states, support phases and controller actions.

![Support-conditioned lateral estimates and actual displacement](lateral_tracking.png)

At 50 Hz we reconstruct the point of contact on each grounded ankle in MuJoCo at the midpoint of the next 20 ms, then evaluate that same local point at both endpoint poses. We project its motion relative to the pelvis onto the lane-left axis and reverse the sign, as if the support point stayed on the ground. The two feet receive equal weight in double support. Every interval up to passage had a supporting foot. Corrections at replanning boundaries can introduce artificial jumps in stitched forecasts, so each raw/sent increment uses two frames of the plan or transmitted window available at the start of that interval. Native increments follow actual playback time and measured increments follow actual physics time. The measured-FK to actual-pelvis difference gauges approximation error on the realized motion. The method conditions every stage on the observed support sequence, which itself depends on the controller. A negative raw FK total describes this projection and is not a commanded rightward pelvis goal.

## Provenance and evidence

The [four live trial records](summary.json) include native reset audits, tracking metrics and first-step scores. Each trial verified 42 model decisions (0.4 s), 83 received publications (0.2 s), 41 preserved cached suffixes, and zero skill-phase heading resets and frame-zero anchor writes. The checkpoint SHA-256 was `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d` and the native executable SHA-256 was `09534d02d8b8bc62cd1831cd86b64652fb0ab6fa43136fdc00d925fbf6221a09`. No model or native control setting changed. The only config change from the earlier keep-heading trials enabled diagnostic recording.

Each trial reused its archived warmup prefix. The [comparison with PR #15](provenance.json) verifies the exact same predecision state digest and bit-identical full first plan for each corresponding historical trial. Native initialization was independent. The largest initial joint-command difference from a previous run was 0.0394 rad. B cleared the lane twice in PR #15 and once in these two new rollouts.

The Linux archive `evaluation/outputs/approach_left_tracking_v1/` includes the two H.264 A/B replays, both plots, signed lateral estimates at 50 Hz, physical metrics at 200 Hz, packet audits and exact YAML inputs and logs. The four trial directories alongside the bundle contain the raw forecasts, outgoing windows, native target telemetry and physics traces. The plots and videos compare A and B within each repeat.

## Reproduction

Reconstruct the [PR #15 cached-heading evaluation runtime](https://github.com/austinchao886/humanoid_social_interaction/blob/5e66b59b284baab9ff29124c91cfac11c22326de/evaluation/experiments/approach_cached_heading_v1/README.md) and use its provisioned private native build, standing clip and four archived prefixes. Apply [runtime.patch](runtime.patch) from the runtime root and copy `evaluation/scripts/{assess_left_tracking,lateral_kinematics}.py` from this review branch into that runtime. Set `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP` to the private vendor tree and fixture as in PR #15. From the host runtime root, create a new evaluation bundle and run the same inputs:

```sh
export out=evaluation/outputs/approach_left_tracking_replay
python3 -B - <<'PY'
import os, yaml
from pathlib import Path
from evaluation.scripts.run_cache_resend_pair import config_for
out = Path(os.environ["out"])
out.mkdir(parents=True, exist_ok=False)
for start in "AB":
    for repeat in (1, 2):
        cfg = config_for(start, repeat)
        cfg.update(keep_cached_heading=True, resend_cached_window=True, record_motion_signals=True)
        (out / f"keep_{start}_{repeat}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
for input in "$out"/keep_*.yaml; do
  bash evaluation/run_files/evaluate.sh --config "$input" > "${input%.yaml}.log" 2>&1 || exit 1
done
```

In the pinned SONIC Python environment from the same runtime root, set `out` to the replay bundle and run:

```sh
python -m evaluation.scripts.assess_left_tracking "$out"
for r in 1 2; do
  python -m evaluation.scripts.render_pelvis_yaw "$out" "$r" --compare-starts || exit 1
done
```

The comparison captures can be encoded using the H.264 settings in `evaluation/run_files/evaluate.sh`. Validation included all four normal evaluation runs, all 20 evaluation and three Motion Model unit tests, exact equality of the cached joint suffixes, native-mode and clock checks, initial-plan and fork checks against the archived runs, and independent recomputation of each official lateral-at-pass and facing P95 metric.
