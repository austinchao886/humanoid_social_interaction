# Lead to the exhibit with a moving visitor

All nine scored trials reached the side station within the [provisional 20 cm target](../../TEN_SKILLS_V1.md).
Only the three long stops triggered a beckon. All three returned to the planner in the same
MuJoCo session. This preview leaves the choice of timing and motion quality open for review.

## Setup

Source `ab42cd7d93f8fc403b31938d8853ebb3a6567f20` on main `8d93b74`, SONIC `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`.
The ten implementation, test and scenario files on the simulation host matched the source commit
by SHA-256. The host used GPU 0, the workspace SONIC image, `greet26-v1-front`, torch seed 26
and `present_exhibit_v1` with SHA-256
`1b5292bb3b69bbd835d0c5bd03ace4b847eabe339963dfa374c21e5d9ef79362`. No training or vendor edits.

- Start standing at the origin, facing +X. The visitor begins 0.95 m down the aisle behind G1
  in the −Y direction and faces +Y. The stand is centered at (0, 4) m and the green side station
  is at (1.4863, 2.6617) m facing −X. The trial approximates the orientation after an invitation
  with relaxed arms. It runs only the lead, without the invitation or presentation.
- The blue capsule follows fixed keyframes. Only its measured current position reaches the controller.
  The commanded speed cap is 0.38 m/s. The controller slows near the station and as the longitudinal
  gap grows above 1.30 m. A 1.55 m gap requests a stop, followed 0.7 s later by a 115° turn request.
  The gap measures pelvis Y minus visitor Y so lateral offset alone cannot trigger a stop.
- After 3.2 s of looking back, a visitor still beyond the 1.10 m resume threshold and moving forward
  slower than 0.08 m/s triggers the streaming handoff. Recheck after 1.2 s in `wait_neutral`.
  Request `beckon` for 4.8 s only if the delay persists. Return to neutral for at least 2 s
  and resume after catch-up. A short wait skips streaming. The native planner controls the whole
  body while walking. The controller requests final facing within 14 cm, then records another 4 s.

## Measured results

All nine runs have continuous 200 Hz measurements and no recorded fall, visitor or stand contact,
non-foot floor contact or exclusion entry. The minimum clearance below is from the pelvis to the
exclusion box. These checks cover the simulated scene only. Each trial ID starts with
`scripted_20270101T`. Times are seconds, distances are metres and angles are degrees.
Speed is median measured horizontal pelvis speed in m/s over 2.3–4.3 s. Heading error is target
minus measured torso yaw at the last sample. Look-back is the absolute unwrapped torso change
between the stop request and the last look-back sample. Final turn is the absolute unwrapped
change from the arrival request to the last sample.

| Run | ID suffix | Time | Max gap | Min visitor distance | Min clearance | Speed | Final offset | Heading error | Look-back | Final turn |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| steady_r1 | 214909623399Z | 17.980 | 1.384 | 0.936 | 0.612 | 0.381 | 0.038 | -9.6 | – | 183 |
| steady_r2 | 214910627105Z | 15.140 | 1.439 | 0.942 | 0.642 | 0.519 | 0.052 | -6.2 | – | 176 |
| steady_r3 | 214953420585Z | 14.560 | 1.390 | 0.942 | 0.514 | 0.418 | 0.109 | -5.5 | – | 161 |
| pause_r1 | 214910000708Z | 20.180 | 1.761 | 0.940 | 0.563 | 0.432 | 0.076 | -6.2 | 109 | 173 |
| pause_r2 | 214911012304Z | 22.300 | 1.741 | 0.936 | 0.666 | 0.362 | 0.135 | +12.0 | 104 | 158 |
| pause_r3 | 214953814461Z | 20.400 | 1.726 | 0.938 | 0.646 | 0.369 | 0.120 | -7.1 | 110 | 192 |
| beckon_r1 | 214910320977Z | 26.705 | 1.763 | 0.939 | 0.733 | 0.399 | 0.152 | +7.5 | 112 | 98 |
| beckon_r2 | 214911353205Z | 26.905 | 1.834 | 0.943 | 0.772 | 0.357 | 0.114 | +10.7 | 112 | 95 |
| beckon_r3 | 214954167893Z | 26.750 | 1.691 | 0.935 | 0.755 | 0.415 | 0.104 | +8.7 | 112 | 97 |

- **Steady** 3/3 stayed in planner mode. **Pause** 3/3 stopped, turned and resumed without gesturing
  after the visitor paused from 4.5 to 7.4 s. **Beckon** 3/3 stopped, turned, beckoned once and resumed
  after a pause from 4.5 to 15.2 s. Native logs for these last three show `stand → planner_motion →
  temporary_motion → streamed → planner_motion`. The right wrist peaked at 1.03–1.04 m during the beckon.
- **Review points.** The last turn reaches nearly half a revolution in several runs and can go
  either way. The measured right wrist briefly reached 1.05 m near the station in steady_r1
  and 0.94 m in pause_r2 under planner control. These movements had no beckon request.
  Repeats vary in approach path, duration and arm swing. This fixed route assumes a clear aisle,
  one side station and ground-truth positions. Other directions, interrupting a gesture,
  continuous skill chaining and physical hardware remain untested.
- **Tuning runs excluded from the nine repeats.** The first pilot also beckoned during a
  brief pause. The visitor had restarted but the gap was still large. The next pilot used a
  forward-speed check and a partial turn, and missed the draft 20 cm target on two runs
  (23.7 cm pause, 21.7 cm beckon). The reported version tightened the arrival threshold,
  adjusted minimum commanded walking speed and picked up measured heading after streaming.
  Pilot trajectories in `pilots/` are diagnostic only and predate this source revision.

## Evidence and reproduction

Simulation server directory `~/Documents/humanoid_experiment_evidence/lead_exhibit_preview_v1/`.
Each `trials/<run>/` holds the exact scenario, trial ID, controller motion labels, logs, trajectory,
ground truth and metrics. The root contains the checkpoint under its workspace-relative path,
test log, source ID and `SHA256SUMS`. Verify from that directory with `sha256sum -c SHA256SUMS`.
The three measured replays are `video/steady_r2.mp4`, `video/pause_r1.mp4` and
`video/beckon_r1.mp4`. The overlay shows requested phases, elapsed time and measured aisle gap.
The right panel smooths only the camera. Playback uses every eighth physics sample at 25 fps.

From the provisioned Linux host workspace root, use the listed checkpoint at the same relative
path as the archive. Run each configuration three times.

```bash
for scenario in steady pause beckon; do
  for repeat in 1 2 3; do
    EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/lead_exhibit_preview_v1/$scenario.yaml" || exit 1
  done
done
```

Inside the SONIC container at the workspace root with GPU rendering and writable trial output,
set `trial` to the workspace-relative path printed by the host. Render a new review with

```bash
MUJOCO_GL=egl /opt/sonic-teleop/bin/python3 -m evaluation.scripts.review_lead "$trial" --video "$trial/lead.capture.mp4"
```

The review copies use FFmpeg libx264, CRF 17, yuv420p and faststart.
