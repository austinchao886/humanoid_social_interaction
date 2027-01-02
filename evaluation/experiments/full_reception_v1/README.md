# Ten skills in one continuous MuJoCo visit

All six measured visits completed the ten skills and the return to neutral. There were
no falls, visitor or stand contacts, or detected entries into the exclusion zone.
The largest wrist change near a switch was the recovery from invitation in each run.
Smoothness awaits visual review. The experiment covers one route, a scripted visitor
and a single checkpoint. Hardware, cross-checkpoint changes and grasp contact are untested.

## Protocol

The eight source, test and scenario files on the simulation host matched commit
`0f215f24b401018169071902e67fca7bb58f1037` by SHA-256. This builds on [the three-skill sequence](../exhibit_sequence_v1/README.md)
in PR #76 at `aab8d47b85a836064cdcab04c5e449dd3f170b9f`. The runs used GPU 0, seed 26,
MuJoCo ground truth, SONIC `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9` and
`motion_models/outputs/present_exhibit_v1/checkpoint.pt` with SHA-256
`1b5292bb3b69bbd835d0c5bd03ace4b847eabe339963dfa374c21e5d9ef79362`.
Each run records one uninterrupted 200 Hz physics trace. Replays show two simultaneous views at 25 fps.

1. Start in `wait_neutral` facing a visitor 2.05 m ahead. Play `wave_greet`, `beckon`
   and a short neutral interval. At 16 s, use the existing visitor follower and SONIC
   planner for `approach_visitor` with a 0.90 m target and 0.26 m/s speed limit.
2. Wait for 0.5 s of double support with the follower idle, distance 0.80–1.00 m,
   torso facing error ≤ 15° and planar speed ≤ 0.12 m/s. Replay the standing policy's
   3.5 s initialization from the measured pose. Run `offer_handshake` and `retract_hand`.
   The visitor is a capsule. This measures extension and retraction only.
3. Run `invite_to_exhibit` for 5.6 s, request neutral for 1.4 s and switch to
   `lead_to_exhibit`. The visitor follows relative to invitation onset. In `delayed`
   the visitor pauses for 10.7 s, triggering a stop, turn, extra beckon and return to walking.
4. Turn at the station (−1.5617, 1.7363) m beside the stand at (−2.90, 0.25) m.
   Require double support, offset ≤ 30 cm, heading error ≤ 22° and speed ≤ 0.14 m/s
   for 0.4 s. Replay the 3.5 s initialization and run `present_exhibit` for 16 s.
   Wait 1.6 s, play `wave_goodbye` for 8 s as the visitor leaves, and record two seconds of neutral.

## Measurements

The trial column is the suffix after `scripted_20270102T`. Distance is from pelvis to
visitor at offer onset. Reach is peak right wrist forward extension relative to the last
0.25 s of retraction. Turn is unwrapped torso yaw from arrival to standing handoff.
Entry and exit measure pelvis offset from the station at the start and end of presentation.
Clearance is the minimum pelvis clearance from the marked exclusion rectangle.

| Run | Trial | Time (s) | Distance (cm) | Reach (cm) | Turn (°) | Entry (cm) | Exit (cm) | Transfer (cm) | Lower (cm) | Clearance (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| delayed_r1 | 001455061039Z | 95.56 | 91.64 | 23.17 | 106.57 | 14.83 | 16.34 | 1.01 | 4.92 | 73.71 |
| delayed_r2 | 001455671803Z | 96.01 | 95.53 | 23.18 | 96.32 | 15.67 | 17.86 | 1.00 | 4.68 | 76.94 |
| delayed_r3 | 001531349819Z | 95.18 | 91.96 | 23.02 | 108.30 | 13.71 | 15.44 | 1.18 | 5.30 | 76.13 |
| steady_r1 | 001454739843Z | 84.96 | 95.75 | 23.27 | 168.28 | 20.57 | 22.39 | 1.13 | 5.57 | 65.01 |
| steady_r2 | 001455345131Z | 85.01 | 94.17 | 23.39 | 161.78 | 11.26 | 11.74 | 1.01 | 4.76 | 61.32 |
| steady_r3 | 001531017696Z | 85.56 | 89.62 | 23.05 | 168.04 | 13.89 | 15.34 | 1.06 | 5.24 | 62.32 |

- Transfer and lower are peak torso-relative displacements of either wrist over 20 ms.
  Transfer spans 20 ms before the standing handoff through one second of presentation.
  Lower spans arm recovery from invitation until departure. Differences in requested
  motion also affect these values. The separate phase review measures each switch
  from 0.2 s before until 0.6 s after and includes joint changes.
- All runs showed three complete greeting cycles and seven farewell cycles. Native
  controller logs confirmed two trips from streamed poses to the planner and back,
  plus a third for the extra beckon in each delayed run.
- Five of six reached the [proposed 20 cm target](../../TEN_SKILLS_V1.md) at presentation
  entry. In `steady_r1` the offset grew from 20.57 to 22.39 cm during presentation.
  The safety checks cover falls, contacts and pelvis and visitor positions for the zone.
  They do not certify foot clearance or gesture quality.
- Review `steady_r1` at 37.4 s for lowering, 50.7–57.3 s for the turn and transfer,
  and 75.0 s for farewell. In `delayed_r1`, inspect the interruption at 43.9–56.2 s.

## Reproduce and review

On the provisioned simulation host at the workspace root with the checkpoint in place, run

```bash
for case_name in steady delayed; do
  for repeat in 1 2 3; do
    EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/full_reception_v1/$case_name.yaml" || exit 1
  done
done
```

From the workspace root inside the GPU-enabled SONIC container, set `trial` to the printed
workspace-relative trial directory. Use a fresh writable video path. Verify both
`completed` and `safety_passed` in the reception report. The renderer also writes
`visit.metrics.json`. Timing and station offsets vary between simulations.

```bash
/opt/sonic-teleop/bin/python3 -m evaluation.scripts.full_reception "$trial" --output "$trial/reception_metrics.json"
MUJOCO_GL=egl /opt/sonic-teleop/bin/python3 -m evaluation.scripts.review_lead "$trial" --video "$trial/visit.mp4"
```

Server archive `~/Documents/humanoid_experiment_evidence/full_reception_v1/` contains
`video/steady_r1.mp4`, `video/delayed_r1.mp4`, `trials/<run>/` with measured trajectories,
raw controller logs and both reports, and two separate setup runs under `pilots/`.
The archive also holds the checkpoint, test report, configs, source ID and `SHA256SUMS`.
Run `sha256sum -c SHA256SUMS` from the archive root to verify the files.
