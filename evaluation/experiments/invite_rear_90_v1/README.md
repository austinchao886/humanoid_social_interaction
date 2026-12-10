# Inviting a visitor to an exhibit directly behind G1

G1 starts facing a stationary visitor at world (0.90, 0) m. The exhibit center is at (−1.16, 0, 0.89) m. The requested motion turns the torso 90° toward either side while the exhibit-side foot steps back. The same-side hand presents the exhibit and the other arm stays bent. Each reference holds the final pose through the end of the seven-second recording.

[Right turn](right.mp4) · [Left turn](left.mp4). Both movies play at real time. The full-body view shows the live torso angle relative to the mean entry heading. The second view shows the feet. The blue capsule represents the visitor and the orange object represents the exhibit.

## Measured motion

| Trial | Exhibit bearing at entry | Torso turn | Pelvis turn | Rear step | Pivot ankle travel¹ | Pivot contact | Exhibit arm elbow | Forearm error² | Final yaw span³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Right video](right_metrics.json) | 178.5° | 89.8° | 50.0° | 22.9 cm | 5.2 cm | 100.0% | 168.6° | 9.8° | 0.10° |
| [Left video](left_metrics.json) | 179.7° | 90.2° | 56.9° | 20.5 cm | 5.3 cm | 100.0% | 160.8° | 6.5° | 0.44° |
| [Right repeat](right_repeat_metrics.json) | 178.7° | 89.6° | 50.2° | 19.0 cm | 3.3 cm | 99.9% | 169.4° | 11.0° | 0.18° |
| [Left repeat](left_repeat_metrics.json) | 179.4° | 90.2° | 56.8° | 20.5 cm | 5.7 cm | 99.9% | 160.9° | 6.5° | 0.53° |

¹ Maximum horizontal displacement of the pivot ankle from its mean entry position. This includes rotation about the sole as well as any sliding.
² Three-dimensional angle from the elbow-to-wrist line to the line from that elbow to the exhibit center, on the last physics frame.
³ Torso angle spans the final 0.5 s. Turn and rearward placement compare the mean of this interval with the initial 0.4 s.

- Right video, `scripted_20261210T193214389479Z`. The right foot lifted 4.1 cm and was airborne at 2.990–3.315 s. The left pivot foot swiveled 44.7°. Both feet supported the final hold. Visitor contact samples numbered zero.
- Left video, `scripted_20261210T193214370249Z`. The left foot lifted 3.7 cm and was airborne at 3.000–3.300 s. The right pivot foot swiveled 38.2°. Both feet supported the final hold. Visitor contact samples numbered zero.
- Right repeat, `scripted_20261210T193309391055Z`. The right foot lifted 3.5 cm and was airborne at 3.010–3.280 s. The left pivot foot swiveled 42.9°. Both feet supported the final hold. Visitor contact samples numbered zero.
- Left repeat, `scripted_20261210T193309383860Z`. The left foot lifted 3.8 cm and was airborne at 2.970–3.300 s. The right pivot foot swiveled 38.7°. Both feet supported the final hold. Visitor contact samples numbered zero.

## References and reproduction

Implementation and reference revision `a1c4095`. The references draw on the same recorded 50 Hz G1 turn-step segment and standing bootstrap as the [side-exhibit demonstration](../invite_exhibit_demo_v1/README.md). The rear variant extends the pelvis yaw during the step. Arm inverse kinematics use the actual exhibit position. The shoulder, pelvis and waist commands include tracking corrections for this scene. The first free-tracking trials turned 114.2° right and 110.6° left. Adjusting the arm goal also changed the executed torso turn, so the final correction was evaluated with both arms active.

Run from the workspace root on the provisioned Linux simulation host. Each command launches SONIC with a floating-base G1 and saves the measured MuJoCo trajectory. Each repeat starts a fresh trial with the same reference file.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_rear_90_v1/right.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_rear_90_v1/left.yaml
```

To regenerate a reference from the source recording in the pinned SONIC runtime, run the command below from the workspace root. Change the first argument and output filename for a left turn.

```bash
python -m data_collection.scripts.invite_reference right evaluation/experiments/invite_rear_90_v1/rear.xml /tmp/rear_right.npz --turn-deg 90
```

The references are [right.npz](right.npz) and [left.npz](left.npz). The tests cover a fixed rear exhibit, a stationary visitor and a specified turn direction. The videos show a tracked demonstration with SONIC. Training an invitation policy or selecting its turn direction automatically remains separate.

Verification included 39 Evaluation tests, 54 Data Collection tests, and an array-by-array comparison with the original 45° left and right reference files.
