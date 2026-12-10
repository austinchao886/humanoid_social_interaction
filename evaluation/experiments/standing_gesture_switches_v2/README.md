# Standing gesture and handshake transitions

This experiment tests direct switches in both directions between a right-hand offer and either a right-hand wave or a bilateral beckon. Evaluation supplies the current skill and sensor state. Each trial uses one native SONIC session with a stationary near visitor. The task schedules request retraction only after an offer.

## Measured results

The [6.8 s synchronized v1/v2 comparison](beckon_to_offer_comparison.mp4) shows the same beckon-to-offer command at simulation time 18.18 s. The left panel shows v1 and the right panel shows v2. V1 lowered the hand toward its side. V2 extended and held it. The values below average the final half second of each held offer relative to the right wrist's starting neutral position.

| Same switch and visitor | V1 forward reach | V2 forward reach | V2 maximum spread around held position |
|---|---:|---:|---:|
| Wave-first trial, 18.18 s | −1.68 cm | 21.19 cm | 0.11 mm |
| Beckon-first trial, 10.38 s | −1.54 cm | 20.98 cm | 1.22 mm |
| Beckon-first trial, 24.72 s | −1.11 cm | 21.02 cm | 0.13 mm |

Across four closed-loop schedules, all eight sustained offers entered directly from wave or beckon met the reach and hold criteria. The three offer-to-wave segments each produced four complete waves. The four offer-to-beckon segments produced one or two complete bilateral cycles, with measured left/right correlations above 0.99. Every scheduled skill was accepted. G1 maintained floor contact on both feet on all 5,841 measured ticks with zero visitor contact ticks. After retraction, both wrists settled within 3 cm of their initial positions in 0.64–0.70 s.

| V2 trial | What to inspect | Evidence |
|---|---|---|
| Wave first | Held offers from both gestures, then a wave following a held offer | [Video](wave_first.mp4) · [scores](wave_first_scores.json) · [v1 scores](v1_wave_first_scores.json) |
| Beckon first | Two beckon-to-offer handoffs and an offer interrupted after 0.86 s | [Video](beckon_first.mp4) · [scores](beckon_first_scores.json) · [v1 scores](v1_beckon_first_scores.json) |
| Interleaved | Start directly with an offer, then return to waving after a 1.18 s offer | [Video](interleaved.mp4) · [scores](interleaved_scores.json) |
| Original greeting | Three wave cycles, 21.00 cm forward reach, 22.04 cm retraction and 0.66 s to settle in neutral | [Video](nominal.mp4) · [scores](nominal_scores.json) |

A short offer may still be moving when the next command arrives. In the 0.86 s wave-to-offer segment the right wrist's maximum distance from its final half-second mean was 12.17 cm (v1 11.80 cm). The following beckon completed two cycles. In the 1.18 s beckon-to-offer segment the spread was 2.00 cm. These interrupted segments are reported separately from held offers. For the four sustained beckon-to-offer segments, the deepest wrist dip below both entry and final height was 1.38 cm and the largest target step in the first 1.3 s was 0.094 rad per 20 ms. These results cover one run of each stationary-visitor schedule.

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

The [supplement](supplement.json) added 18,150 paired 50 Hz samples. The training subset added 16 beckon-to-offer, eight wave-to-offer, 11 offer-to-beckon and five offer-to-wave transitions. The 72-episode [dataset selection](../../../data_collection/data/datasets/standing_gesture_switches_v2/dataset.json) contains 52 training, 10 validation and 10 test episodes across the same 36/6/6 original source groups. The [training report](training.json) records the selected update (1700), dataset digest and right-arm held-out reference errors (offer 0.51°, retract 0.63°, neutral 0.32°). Offline errors refer to the trained standing decoder.

Checkpoint SHA-256 is `4ce52cd953de9e9632d0d639fce24eeb397ac4dbb2c4091d987a2f31c8057f0b` at `motion_models/outputs/standing_gesture_switches_v2/checkpoint.pt` on the experiment host. Model payloads and paired trajectories follow the workspace's out-of-Git provisioning convention. Both the gesture flow and IntentArm tensors match v1 exactly.

Code revision `be482484889e213beaa83b6911e14435f12e1513` produced the candidate and evaluation evidence. V2 trial IDs in table order are `scripted_20261209T212007693012Z`, `scripted_20261209T212007694688Z`, `scripted_20261209T212149983082Z` and `scripted_20261209T212149982366Z`. The two v1 recordings (`scripted_20261209T205008054100Z`, `scripted_20261209T205008044426Z`) were scored with the same evaluation code. All 101 tests in Data Collection, Motion Models and Evaluation passed.
