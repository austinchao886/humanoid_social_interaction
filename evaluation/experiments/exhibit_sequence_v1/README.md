# Invite, lead and present in one MuJoCo session

The G1 completed the sequence in all nine repetitions. The owner accepted the first version.
The two handoffs remain available for comparison. There is no new default or training run.

## Protocol

Source `87922ff79af8119097731da311ae4fe96dea951b` builds on the [lead preview](../lead_exhibit_preview_v1/README.md)
in PR #75 at `13f7164`. The ten changed implementation, test and scenario files on the simulation
host matched that revision by SHA-256. Runs used GPU 0, the workspace SONIC image, vendor
`b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`, the `greet26-v1-front` bootstrap and seed 26.
The only checkpoint is `motion_models/outputs/present_exhibit_v1/checkpoint.pt`,
SHA-256 `1b5292bb3b69bbd835d0c5bd03ace4b847eabe339963dfa374c21e5d9ef79362`.

G1 initially faces a visitor at (0.95, 0) m. The stand center is at (−4, 0.25) m, slightly
off the rear axis to disambiguate the turn. The side station is at (−2.6617, 1.7363) m
with a −90° heading between the visitor and exhibit. Ground truth supplies observations.
The visitor follows scripted keyframes. There are no intermediate pose resets or cuts.

1. Stream the learned invitation for 5.6 s. Request neutral for arm recovery and switch to
   the native planner at 7 s. The aisle now runs along −X.
2. At the station, the planner turns G1. Require continuous double support, horizontal pelvis
   speed ≤ 0.14 m/s, station offset ≤ 30 cm and absolute heading error ≤ 22° for 0.4 s.
   This handoff condition is separate from the draft 20 cm endpoint target.
3. Start a fresh instance of the same standing policy at the measured pose. In `direct`,
   initialize its history in memory and stream neutral for about 0.8 s. In `steady` and
   `beckon`, play its 175 initialization ticks at 50 Hz before requesting presentation.
   The latter visitor also pauses for 10.7 s, prompting a beckon and a return to the planner.
4. Run the complete 16 s [presentation](../present_exhibit_v1/README.md), including its initial
   rest cue, then record two seconds of neutral. All nine controller logs confirm streamed
   invitation, native leading and streamed presentation. The three delayed trials also
   show the extra stream and planner handoff. This tests one route and one checkpoint
   in simulation. Other layouts, the full reception and hardware remain open.

## Measurements

Times are seconds from the first invitation request. IDs start with `scripted_20270101T`.
Turn and drift are signed changes in unwrapped measured torso yaw (degrees) from the arrival
request to the handoff request and from there to presentation, respectively. Lower and transfer
are peak displacements in cm of either torso-relative wrist over 20 ms at 200 Hz, during invitation
recovery and from 20 ms before handoff through the first second of presentation. Offsets are
horizontal pelvis error in cm at presentation entry and the end. Point is mean absolute horizontal
right forearm error in degrees over 11.05–11.55 s of presentation using
[the original metric](../../scripts/review_presentation.py).

| Run | ID suffix | Length | Arrive | Handoff | Present | Turn | Drift | Lower | Transfer | Entry | End | Point |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beckon_r1 | 221321676325Z | 54.34 | 29.91 | 32.83 | 36.34 | 115.99 | -7.73 | 4.99 | 1.08 | 10.09 | 10.47 | 0.45 |
| beckon_r2 | 221322535968Z | 54.01 | 29.77 | 32.51 | 36.01 | 96.24 | -4.62 | 5.00 | 1.09 | 18.50 | 18.28 | 0.20 |
| beckon_r3 | 221353351648Z | 53.98 | 29.79 | 32.47 | 35.98 | 104.44 | -5.23 | 4.75 | 1.15 | 21.94 | 22.08 | 0.84 |
| direct_r1 | 221321399158Z | 40.84 | 19.40 | 22.04 | 22.84 | 149.48 | -3.56 | 5.08 | 3.07 | 19.13 | 20.87 | 0.48 |
| direct_r2 | 221322238507Z | 49.23 | 27.88 | 30.42 | 31.23 | -127.66 | 2.11 | 4.55 | 2.33 | 6.70 | 7.29 | 2.14 |
| direct_r3 | 221352996473Z | 40.33 | 18.40 | 21.52 | 22.32 | -168.61 | -0.71 | 4.86 | 2.07 | 10.90 | 8.91 | 2.55 |
| steady_r1 | 221321095384Z | 45.43 | 21.04 | 23.92 | 27.43 | -168.95 | 5.13 | 4.46 | 0.93 | 10.08 | 9.95 | 1.00 |
| steady_r2 | 221321965659Z | 46.07 | 21.42 | 24.56 | 28.07 | -133.44 | 6.19 | 4.95 | 0.99 | 12.13 | 12.69 | 2.13 |
| steady_r3 | 221352621908Z | 43.45 | 18.68 | 21.94 | 25.45 | -176.24 | 6.27 | 4.92 | 0.93 | 6.56 | 7.46 | 0.60 |

- No recorded fall, visitor, stand or non-foot floor contact, or exclusion entry in 9/9 runs.
  The zone check uses the pelvis and visitor positions. At the final sample 7/9 were within
  20 cm. The misses were `direct_r1` and `beckon_r3`. At presentation entry 8/9 met that target.
- With steady following, peak wrist displacement was 2.07–3.07 cm for direct handoffs and
  0.93–0.99 cm after warmup. Warmup took about 2.7 s longer. Turns and earlier paths varied,
  so these are repeated observations from different trajectories. The larger wrist change
  at invitation recovery (4.46–5.08 cm) is visible in the full replays.
- Four tuning runs are archived separately. The first pair revealed a wrist transient after
  restoring streaming. The next pair tested playing the initialization windows. They predate
  the final scheduling code and are excluded from the table.

## Review and reproduction

Server archive `~/Documents/humanoid_experiment_evidence/exhibit_sequence_v1/` contains the
checkpoint at its workspace-relative path, source identifier, `tests.out`, settings,
`trials/<run>/`, `pilots/` and `video/`. Verify with `sha256sum -c SHA256SUMS` in that directory.
`video/turn169.mp4` pairs `direct_r3` on the left with `steady_r1` on the right.
`video/turn130.mp4` pairs `direct_r2` and `steady_r2`. Each comparison covers 5 s before and
9 s after the handoff request at original speed, aligned to the nearest video frame.
The four original dual views and `video/beckon_r1.mp4` cover the complete trials.

From the provisioned Linux host workspace root, with the checkpoint in place, run

```bash
for case_name in direct steady beckon; do
  for repeat in 1 2 3; do
    EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/exhibit_sequence_v1/$case_name.yaml" || exit 1
  done
done
```

In the GPU-enabled SONIC container, from the workspace root, set `trial` to the workspace-relative
trial path printed above and choose a writable destination. This produces the two-view replay and
`visit.metrics.json` alongside it.

```bash
MUJOCO_GL=egl /opt/sonic-teleop/bin/python3 -m evaluation.scripts.review_lead "$trial" --video "$trial/visit.mp4"
```
