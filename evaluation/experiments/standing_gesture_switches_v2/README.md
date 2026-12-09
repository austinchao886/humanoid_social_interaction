# Standing gesture and handshake transitions

This experiment tests direct switches in both directions between a right-hand offer and either a right-hand wave or a bilateral beckon. Evaluation supplies the current skill and sensor state. Each trial uses one native SONIC session with a stationary near visitor. The task schedules request retraction only after an offer.

## Training and evaluation

The 12 supplemental captures use the same original source groups as the raised-entry supplement. Capture timing varies across groups, including short interrupted offers. Data Collection validates paired recordings and split membership. Motion Models reads the selection via the existing dataset contract. The candidate uses the same gesture weights, 86-dimensional gesture observation, 158-dimensional standing decoder inputs, seed and 1,800-update budget as `standing_hands_v1`. Its three standing skills are fitted on the expanded dataset.

From the workspace root on the provisioned simulation host, run the [capture](../../README.md), [packaging](../../../data_collection/README.md) and [training](../../../motion_models/README.md) entry points. Then run:

```bash
for name in wave_first beckon_first interleaved; do
    bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/standing_gesture_switches_v2/$name.yaml"
done
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_hand_skills_v1/nominal.yaml \
    --checkpoint motion_models/outputs/standing_gesture_switches_v2/checkpoint.pt
```

The first two schedules reproduce the v1 comparison. The interleaved schedule starts with an offer and interrupts another after 1.18 s. The fourth schedule checks the original greeting. Each uses seed 26. For held offers lasting at least 2 s, use the previous experiment's 15 cm minimum wrist advance and 2 cm maximum final half-second spread. Short commands measure handoff behavior. Score outbound gestures by completed wrist cycles, bilateral beckon amplitude and correlation. Also inspect wrist speed, per-tick joint steps, floor support, visitor contact and final neutral error. All distances use the measured wrist position in the torso frame.
