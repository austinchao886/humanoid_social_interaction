# Preserve facing through standing skills

A side-facing G1 now keeps its entry heading through an offer, retraction and return to neutral, including while the visitor moves across its field of view. Selecting wave or beckon resumes tracking. Both sides used the same v3 weights before and after the inference change.

[Left-first comparison](left.mp4) · [Right-first comparison](right.mp4) · [Moving visitor and rear turn](neutral_moving.mp4) · [Measurements and trial IDs](measurements.json). Each comparison plays both measured trajectories at original speed. Green indicates measured torso heading and gold indicates visitor bearing, both in world coordinates.

## Matched lateral trials

The visitor started at (1.18, ±0.96) m. G1 greeted the visitor for 7.74 s before the standing sequence. The visitor crossed to the opposite side during the offer and retraction, then stayed there. At 21.46 s the operator schedule requested the other gesture. At 29.82 s it switched directly to neutral. Commands were accepted at the scheduled ticks. Each side and revision was run once.

Drift is the absolute shortest angular distance of the measured torso from its orientation on the first tick of the continuous standing sequence. The reference resets after a wave or beckon. End drift is the mean of the final 0.5 s of each command. The peak includes motion during the handoff.

| First gesture | Standing command | Original end drift | Updated end drift | Updated peak drift |
|---|---|---:|---:|---:|
| Wave left | Offer | 38.59° | 0.75° | 7.37° |
| | Retract | 44.55° | 1.48° | 3.13° |
| | Neutral after retract | 41.00° | 0.81° | 1.85° |
| | Later right beckon → neutral | 32.91° | 2.93° | 3.47° |
| Beckon right | Offer | 31.59° | 0.19° | 3.00° |
| | Retract | 31.26° | 1.93° | 3.44° |
| | Neutral after retract | 33.54° | 0.06° | 2.04° |
| | Later left wave → neutral | 25.51° | 1.30° | 3.42° |

Right wrist forward reach was 20.4 and 20.7 cm on the updated runs. Retraction was 22.6 and 23.0 cm. Both wrists settled within 3 cm of their initial neutral positions after retraction in 0.56 and 0.60 s. On the final direct gesture-to-neutral switches, neither trial sustained that wrist criterion. The right wrist ended 3.0 cm from neutral after beckon and 8.3 cm after wave. The heading hold addresses orientation. Arm settling remains a separate limitation.

## Additional conditions

In the moving-visitor scenario, the direct wave-to-neutral return ended 2.07° from the entry heading on average over the final half-second (original 29.62°). The rear-facing beckon-to-neutral switch landed at 167.99°. The original drift reached 179.90° and averaged 160.99° over the final half-second. The updated run peaked at 3.71° and averaged 0.04° over the final half-second. Its right wrist still ended 11.8 cm from neutral. The initial interrupted offer and the later wave return both settled within the 3 cm wrist criterion.

Neither lateral trial nor the rear-visitor trial recorded visitor contact. The changed left and right runs lacked simultaneous two-foot support on 12 and 10 of 1,700 samples respectively. The changed rear-visitor run lacked it on 22 of 1,350 samples, all during beckon, compared with 82 samples in the original run.

With the visitor on the forward axis at 1.2 m and three visitor orientations, the three updated offers reached 20.6–20.7 cm. Retractions were 21.0–23.7 cm. Both wrists settled within 3 cm in 0.52–0.58 s after retraction. All 1,650 samples had simultaneous two-foot support and no visitor contact.

## Manual Web console

Browser trial `manual_4584cc83995b4ec4` ran the corrected standing policy with the five-skill console from PR #37. With the visitor at (1.2, 0.96) m, beckon → neutral latched a 31.24° measured torso heading. After the visitor moved to (1.2, −0.96) m, the operator selected offer, retract and neutral, then wave. The final half-second of the standing sequence averaged 0.36° from the latched heading. The largest transient during that sequence was 4.52°. All five skills were accepted, and the browser successfully reopened the saved video, scores and trajectory links.

## Reproduction

The baseline lateral runs used `d62c092`. The changed inference and lateral commands are in `1fa039d`. All trials use v3 checkpoint SHA-256 `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367` and the provisioned G1 visitor scene, standing clip and pinned SONIC runtime. Results from the earlier v3 study provide the baseline for the two additional scenarios. [Original v3 results](../standing_visitor_mask_v3/README.md).

From a provisioned workspace root on the Linux simulation host, run each scenario separately.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/left.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/right.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_visitor_mask_v3/neutral_moving.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_visitor_mask_v3/handshake_120cm.yaml
```

Each output folder contains the measured trajectory, per-segment `handshake_scores.json` and `handshake_sequence.mp4`. The standing scores include the continuous block entry time, its torso world yaw and the peak and final-half-second drift for each skill. All 20 Motion Models, 36 Evaluation and 54 Data Collection tests passed in the pinned runtime.
