# Standing hand skills in closed-loop simulation

The candidate receives an external skill selection, measured G1 state and the near visitor's position. The frozen gesture network generates the wave. The trained hand decoder generates offer, retract and neutral references. Each trial uses one uninterrupted native SONIC controller session and the standard standing bootstrap.

## Trial design

The committed schedules use new switch times, including requests between 0.2 s publications. The nominal trial has a long wave and a held offer. The early trial shortens the wave and interrupts retraction after 0.72 s. The interrupted trial requests neutral during a wave and during an unfinished offer, then completes an offer and retraction. Visitor positions differ across trials. All three test standing with a fixed visitor.

For the nominal trial the descriptive targets are two complete wave cycles, 15 cm forward motion into offer, less than 2 cm maximum wrist drift around its final half-second mean and a final wrist position within 3 cm of the initial neutral pose for both arms. Inspect the maximum single 20 ms joint step around each handoff alongside measured wrist speed and continuous floor support. The interrupted trial measures how soon both wrists return to and stay within 3 cm of neutral for at least 0.30 s. These engineering targets apply to this simulation experiment.

From the workspace root on the provisioned simulation host, after training:

```bash
for trial in nominal early interrupted; do
    bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/standing_hand_skills_v1/$trial.yaml"
done
```

Each fresh evaluation directory includes the checkpoint digest, requested and accepted skill timeline, measured post-step poses, synchronized references, wrist metrics and a full-speed H.264 video.

## Recorded results

The [17.2 s greeting](nominal.mp4) shows three complete waves, a held right-hand offer and a return to standing. The [early retraction](early.mp4) switches to neutral after 0.72 s of retraction. The [interruption trial](interrupted.mp4) requests neutral during both a wave and an offer. The [right wrist traces](wrist_transitions.png) show forward travel and height relative to each trial's initial standing hold.

| Measured torso-frame wrist motion | Nominal | Early retraction | Interrupted gestures |
|---|---:|---:|---:|
| Forward distance at the sustained offer | 20.8 cm | 20.7 cm | 21.0 cm |
| Maximum deviation from the final half-second mean of that offer | 1.0 mm | 1.6 mm | 0.3 mm |
| Time from final neutral request until both wrists stay within 3 cm | 0.68 s | 0.64 s | 0.70 s |
| Final right / left wrist distance from the starting neutral hold | 1.0 / 2.8 mm | 4.6 / 3.1 mm | 0.5 / 2.5 mm |
| Maximum horizontal pelvis excursion | 3.9 cm | 2.5 cm | 1.4 cm |
| Visitor contact ticks / measured ticks | 0 / 860 | 0 / 635 | 0 / 1000 |

In the nominal trial, G1 moved its wrist back 21.95 cm during retraction. From wave to offer the wrist dipped 3.9 mm below the eventual offered height. Forward travel peaked at 23.6 cm and settled at 20.8 cm. Both feet had floor contact on every measured control tick in all three trials. In the interruption trial, both wrists settled in 0.84 s after interrupting the wave and 0.74 s after interrupting the offer. After cancelling the short offer at 7.92 s, the right wrist continued forward by 3.4 cm for 0.20 s before turning back. The command timeline supplies the skill labels. All reference windows during the live trials were generated using the checkpoint and measured state. Each switch schedule was run once with seed 26 and a stationary near visitor. Repeatability, moving visitors and physical contact were outside these trials.

The [nominal](nominal_scores.json), [early](early_scores.json) and [interrupted](interrupted_scores.json) scores include right wrist speed and maximum reference and measured joint displacement near each switch. Source code revision `012f3e72e1c0e0bf8a7fe97ba1f225e518a17c7a` produced the checkpoint and the three trials. In order, the raw trial IDs are `scripted_20261209T203245831397Z`, `scripted_20261209T203245833392Z` and `scripted_20261209T203353148556Z`.

## Data and fitting

The [base teacher captures](base_teacher_measurements.json) contain 41,830 paired ticks across 48 independently grouped original near demonstrations. At the wave-to-offer handoff, re-entering the recorded arm motion at its low starting pose produced a median 10.63 cm wrist dip below the offer height. A further 12 [raised-entry sessions](raised_teacher_measurements.json) added 12,500 ticks with 24 wave-to-offer transitions and another 12 direct offer-to-neutral transitions. Starting later in the same arm recording reduced the primary handoff's median dip to 0.085 cm. For training, the first two seconds of a wave-to-offer come from raised-entry sessions. The full-reach recordings still contribute the settled offer, retraction, neutral and other recorded transitions.

The [paired selection](../../../data_collection/data/datasets/standing_hands_v1/dataset.json) has 60 episodes and 54,330 native ticks. The original 36 training, six validation and six test groups contain 44, eight and eight episodes respectively. A derived episode stays with its original group. The [training report](training.json) records model and dataset digests, learning settings and validation history. On held-out groups, right-arm mean absolute reference error was 0.51° for offer, 0.55° for retract and 0.34° for neutral. Validation selected update 1800. Candidate SHA-256 is `c0f144e581cfdaac6b4e0b566555a4565ca2f41c448a852a231f7fd191f510b4`. The executable checkpoint and paired recording archive are provisioned separately from Git.
