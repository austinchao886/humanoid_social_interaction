# Exhibit invitation demonstration preview

G1 starts facing a stationary visitor at a measured separation of 0.87 m. The exhibit is 1.16 m to the side and 0.10 m forward of the world origin. G1 turns partway toward it, steps the exhibit-side foot back and presents the exhibit with that arm. The visitor-side arm stays bent. The reference holds one final pose.

[Right exhibit, full body and feet](right.mp4) · [Left exhibit, full body and feet](left.mp4). Both videos show measured motion at original speed. The blue capsule is the visitor, and the orange object is the exhibit. Timings below are on the simulation clock after warmup.

| Measured quantity | Exhibit on right | Exhibit on left |
|---|---:|---:|
| Torso turn from entry | 44.3° right | 46.4° left |
| Rear foot and net backward placement | Right, 15.1 cm | Left, 12.9 cm |
| Ankle lift above entry height | 2.7 cm | 3.3 cm |
| Rear foot off the floor | 3.025–3.245 s | 3.000–3.200 s |
| Pivot foot and change in its yaw | Left, 14.4° right | Right, 15.7° left |
| Maximum horizontal pivot ankle travel | 2.2 cm | 3.2 cm |
| Final exhibit-side elbow opening | 159.6° | 160.4° |
| Final visitor-side elbow opening | 92.6° | 89.9° |
| Exhibit-side forearm error to exhibit center | 9.9° | 10.2° |
| Visitor-side forearm error to exhibit center | 33.3° | 29.0° |

Each final direction has one 7 s free MuJoCo + SONIC run. The support foot stayed in contact on all 1,400 physics samples per run. Both feet supported the final hold and the visitor contact count was zero. During the last half-second, torso yaw spanned 0.09° on the right and 0.33° on the left. Foot contact was reconstructed from each recorded physics pose. Pivot travel uses the ankle origin, so it includes displacement as the foot swivels on the sole. Arm angles use the shoulder, elbow, wrist and exhibit center. The hand reference controls the 29 body joints, including wrists. Finger articulation was not part of this demonstration.

## Source and tracking

Data Collection took 50 Hz samples 691–782 (inclusive) of the measured turn episode `turn_steps_teacher_v1/episodes/0-row-0075.npz`, SHA-256 `b25eea14760661e32df4c0a94e9d864df9c27e3216fd0bfaa9f17d2cc0a90c25`. It retargeted rear-foot clearance, backward placement and the planted swivel, and mirrored the lower-body clip for the left exhibit. Both arm poses were authored by inverse kinematics against the exhibit in each scene. The reference files are [right.npz](right.npz) and [left.npz](left.npz). These are derived references for a motion review. A learned invitation policy and independently collected invitation performances would require additional work.

During development the initial left source replayed with no left-foot liftoff. A mirrored measured right step restored the rear placement on both sides. Later adjustments targeted planted foot yaw, torso tracking and arm extension. The table reports the final reference revision on each side. The outcome is limited to the two fixed exhibit positions and an initially stationary visitor.

## Reproduce

The source revision for the final references and evaluation is `f603ddc`. From the workspace root on the simulation host with the workspace's pinned SONIC runtime, vendor files and standing bootstrap clip, run the following commands.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_exhibit_demo_v1/right.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_exhibit_demo_v1/left.yaml
```

The published reference windows contain named joint positions, velocities and world pelvis orientation. After initialization the floating-base G1 is driven by SONIC. The movie uses its measured poses. Each output folder includes `executed_trajectory.npz` at 50 Hz, `footfall_trace.npz` at 200 Hz, a reference digest in `trial.json`, the metrics and the MP4. The original [right trial scores](right_metrics.json) are from `scripted_20261210T185612913181Z`. The [left scores](left_metrics.json) are from `scripted_20261210T185612902967Z`.

All 38 Evaluation and 54 Data Collection unit tests passed in the pinned runtime.
