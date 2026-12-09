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
