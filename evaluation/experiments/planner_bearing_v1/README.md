# Visitor changes bearing at 0.90 m

All 18 measured runs held both distance and facing throughout the moving arc and subsequent
standstill. The fastest initial turn deserves review. In right rear run 3 the torso turned
73.5° between 0.115 and 0.315 s, while the visitor was still about 2.1 m away. Tracking
accuracy alone cannot establish that this initial turn feels natural.

## Watch the paired trials

The videos and plots are under `~/Documents/humanoid_experiment_evidence/planner_bearing_v1/`
on the simulation server. To verify the archive on the server, run
`cd ~/Documents/humanoid_experiment_evidence/planner_bearing_v1 && sha256sum -c SHA256SUMS`.

The top row starts on G1's left, the bottom on its right. Each row combines the measured
motion and a fixed overhead camera. The colored interval marks that row's 9 s arc. The
videos share simulation time from the start, so the two visitors can change direction at
different times. Each row shows the run with the largest absolute torso error during its
arc among three repeats. We retained every full-length 25 fps frame in the selected runs.

| Start | Video | Left run and trigger | Right run and trigger |
|---|---|---|---|
| Front diagonal | `G1_45.mp4` | 1 at 5.560 s | 3 at 7.070 s |
| Side | `G1_90.mp4` | 3 at 7.115 s | 1 at 5.375 s |
| Rear diagonal | `G1_135.mp4` | 1 at 3.525 s | 3 at 5.865 s |

## Results

Three independent starts for each signed bearing. Alignment is the first instant followed
by at least 0.5 s continuously within 15° of the visitor. The torso initially faces away
from the off-axis visitor. Those initial errors are measured separately from the arc.
At the trigger, all heading errors were at most 4.84°. The torso followed a changing
bearing even when the planner requested idle.

| Entry | Initial alignment (s) | Trigger (s) | Arc distance (m) | Mean absolute torso error | Peak torso error | Passed arc and stop |
|---|---:|---:|---:|---:|---:|---:|
| Left 45° | 0.360–0.440 | 5.560–5.960 | 0.862–0.969 | 7.87° | 11.78° | 3/3 |
| Right 45° | 0.400–0.445 | 5.020–7.070 | 0.852–0.968 | 6.80° | 10.71° | 3/3 |
| Left 90° | 0.475–0.560 | 5.700–7.955 | 0.849–0.976 | 6.72° | 11.32° | 3/3 |
| Right 90° | 0.485–0.550 | 5.280–5.550 | 0.849–0.967 | 5.48° | 8.67° | 3/3 |
| Left 135° | 0.610–0.680 | 3.245–4.835 | 0.865–0.994 | 5.54° | 11.51° | 3/3 |
| Right 135° | 0.505–0.625 | 4.895–5.865 | 0.847–0.966 | 5.81° | 9.77° | 3/3 |

The server plot `tracking.png` shows initial alignment and tracking from the first crossing.

- **During the arc** all 32,400 samples met the proposed 0.80–1.00 m and ≤15° criteria.
  Mean separation was 0.9085 m, mean absolute distance error 2.23 cm and mean absolute
  heading error 6.37°. The measured visitor bearing changed 85.0–92.0° in magnitude.
  Torso yaw changed 76.6–91.6° over the same intervals. Heading is relative to the live
  line of sight, which also depends on G1's movement.
- **After the trigger including the stop** all 62,898 samples met both criteria. There
  were no out-of-band intervals to time for recovery. Endpoint error was at most 4.97°.
  All 18 full runs passed the reception safety checks, including during initial alignment.
  No falls, visitor or stand contacts, or non-foot floor contacts were observed.
- **Limits** apply to this slow approach and a single smooth positional sweep in MuJoCo.
  The instantaneous change from radial to tangential travel is scripted. No physical robot,
  perception, crowds or fast walking were tested. The earlier [forward stop and restart
  misses](../planner_follow_v1/README.md) remain. The controller and command limits are unchanged.

## Procedure

Use the [reception scene](../reception_v1/README.md) and the [existing follow controller](../../scripts/visitor_following.py)
at its 0.26 m/s command cap. G1 starts unsupported. Positive bearings are left relative to
the initial measured torso yaw. The visitor starts 2.1 m from the measured pelvis and walks
at 0.125 m/s toward the starting pelvis position. Both G1 and the visitor are free to move
during the approach. Only measured visitor positions go to the controller.

On the first measured separation ≤0.90 m, the [scenario](../../scripts/visitor_arc.py)
latches the pelvis position and current radius (0.8991–0.8999 m across these trials).
It moves the visitor 90° about that **fixed world point** over 9 s at approximately
0.157 m/s, clockwise for left entries and counterclockwise for right entries. The visitor
stops for the remainder of the 23 s trial. Later pelvis drift changes the separation.
A missed trigger or an incomplete arc fails the trial.

### Reproduce

The run source is preserved in `57eba00bcc54d0214eb425258ef4329334a41499` on top of #63 (`02dc0e9153680038439236ac43ae6a12e0f750cb`).
Scoring uses `72d2bb838d37c3b5be038785fdd38f6502fe04b8`. Run from the workspace root on the
[provisioned simulation host](../../README.md#before-running-a-trial) with the same
`greet26-v1-front` bootstrap, pinned SONIC image and vendor revision as the
[frontal comparison](../planner_follow_v1/README.md). Runs have isolated loopback DDS.
Initial free settling and planner timing vary across repeats.

```bash
sha256sum -c evaluation/experiments/planner_bearing_v1/source.sha256
bash automation/run_files/run_tests.sh
for entry in left45 right45 left90 right90 left135 right135
do
    for repeat in 1 2 3
    do
        bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/planner_bearing_v1/${entry}.yaml"
    done
done
```

[Individual measurements and host directories](runs.csv) map to [per-run metrics](evidence/).
Git retains `visit_metrics.json` and the rescored `arc_scores.json`. The corresponding
`evidence/<case>/` folders in the server archive contain 200 Hz ground truth and 50 Hz
commands. Source checksums matched the host. We checked the 0.90 m crossing,
fixed pivot, angular sweep and distance and facing metrics independently from recorded
XY and torso yaw. The controller log in each run identified `planner_motion`.

An initial scoring check found a floating-point boundary error in left90_3, right90_3 and
left135_2. The first sample at rest was also included in the uncorrected arc interval
instead of starting the hold there. We rounded the end time to the simulator's timestamp
precision, added a regression test, and rescored all original trajectories with
[`score_arc`](../../scripts/approach_scores.py). Each arc now has exactly 1,800 samples
and the hold starts at its endpoint. No poses or commands were changed. An additional left
90° run (`planner_approach_20261228T212135875235Z`) through the normal launcher verified the
corrected output against offline rescoring. It is excluded from the balanced comparison.
