# Stationary exhibit presentation with a fixed gesture schedule

G1 presented for 16 seconds at six new stations. Four additional trials switched to
`wait_neutral` partway through a gesture. Both wrists settled in all ten trials. The
mean horizontal pointing error across the six full trials was **1.39°**.

Source commit `2af299fbc6689c74fe6c9b073cd8450ef7fbc0de` on top of
`1bd1354d4789fde56188e12e5878a26599777463`. The server archive is
`~/Documents/humanoid_experiment_evidence/present_exhibit_v1/`.
It contains the checkpoint under `model/`, all 26 measured trials under `trials/<case>/`,
the generated scenes and settings, full-speed annotated clips under `review/<case>.mp4`
and checksums in `SHA256SUMS`. See [video hashes](videos.sha256).

## Fit

The [trainer](../../../motion_models/scripts/train_present_exhibit.py) used all 18 episodes
from `present_exhibit_stations_v1` (six stations × three static visitor positions).
All 14,400 aligned samples at 50 Hz come from one mirrored source group. The training
stations on each side were 1.5 m at 60° and 2 m at 45° or 60°. There is no independent
motion source for validation. This experiment tests transfer to new layouts with the
same choreography. G1 starts at its station facing between the visitor and the poster.
The visitor stays still. Walking into place, new sequences, speech timing, manual
console control and physical deployment remain untested.

The [fixed schedule](../../../motion_models/scripts/presentation.py) starts with rest at
0 s, present at 1.20, explain at 4.60, rest at 8.00, point at 9.25, explain at 12.60
and rest at 14.56. The presenter uses the unit poster direction relative to the entry
pelvis. Visitor XY stays masked. It learns from the references in the captures.
At evaluation, only the checkpoint, live state and scene geometry generate motion.

A copy of the invitation decoder was fit for 9,000 CPU updates at seed 26 with rehearsal
on four prior standing skills. Training joint MAE was 0.00293 rad on sampled planning
windows. The saved 86-input weights and all pre-existing standing weights are unchanged.
Two full fits gave the same SHA-256, `1b5292bb3b69bbd835d0c5bd03ace4b847eabe339963dfa374c21e5d9ef79362`.
[Training record](training.json) includes both checkpoint identities, episodes and manifest digests.

## MuJoCo and SONIC

Each row covers one run per side. The side indicates the presenting arm. G1 holds
`wait_neutral` for 2.4 s before presentation and 4 s after the switch back.
[Per-trial measurements](presentation.csv) include the original trial ID and all
four earlier calibration runs. Only rows marked `final` enter the totals.

| Clip pair | Radius and angle from stand normal | Presentation duration | Horizontal MAE, L / R | Settled after return, L / R |
|---|---|---|---|---|
| left_middle, right_middle | 1.75 m, 52.5° | 16 s | 1.21° / 2.54° | 0.84 / 0.92 s |
| left_near, right_near | 1.85 m, 48° | 16 s | 2.85° / 0.22° | 0.86 / 0.86 s |
| left_far, right_far | 2.10 m, 57° | 16 s | 1.36° / 0.17° | 0.82 / 0.92 s |
| slow_left_show, slow_right_show | 1.70 m, 55° | 3.06 s | interrupted | 1.34 / 1.32 s |
| slow_left_point, slow_right_point | 1.95 m, 50° | 11.24 s | interrupted | 1.36 / 1.38 s |

The [reviewer](../../scripts/review_presentation.py) measures the absolute angle between
elbow-to-wrist and elbow-to-poster vectors projected on the floor, averaged from 11.05
to 11.55 s after presentation starts. Early returns omit that incomplete window.
Settling requires both torso-relative wrists to stay within 3 cm of their individual
pre-presentation means through the end of the trial, with at least 0.30 s remaining.
The largest final half-second mean wrist offset was 2.09 cm. Across 37,730 checks
(200 Hz and the endpoint of each run) both feet retained contact, no foot box entered
the stand exclusion zone, and there was no visitor, stand or non-foot floor contact.
The smallest separating margin was 14.23 cm.

Entry and normal exit use a 40-tick blend. Interrupting pointing with that same blend
gave peak wrist travel of 2.91 / 2.88 cm per 20 ms. The final 80-tick early return
reduced it to 1.42 / 1.84 cm, with a longer settling time of 1.36 / 1.38 s compared with
0.82 / 0.96 s. This applies to a switch to neutral before 14.56 s. The `slow_` prefix
describes the blend. All clips play at real speed. The four early stations were used
to tune the blend and are reported separately from the six full trials.

## Existing skills

[Matched input replay](replay.txt) compares clean main with the prior against this
source with the candidate. At seed 26 the output poses and published joint position,
joint velocity and root quaternion bytes agreed for all 1,700 steps of the standing
sequence and 350 steps of each invitation. Both policies received the same synchronized
pre-step state and preceding measured torso yaw, using the first yaw at the first
step. Separate live runs can diverge as the observations change.

[Closed-loop checks](regression.json) used one run per setting and checkpoint.
Both standing runs had zero visitor contact ticks. Both invitation pairs passed
the existing checks.

| Measurement | Prior | Candidate |
|---|---:|---:|
| Wave / beckon cycles | 6 / 3 | 6 / 3 |
| Offer forward / retract distance | 20.80 / 20.21 cm | 20.74 / 21.53 cm |
| Neutral after retract / beckon | 0.54 / 1.00 s | 0.62 / 1.08 s |
| Invitation turn, left / right | +81.27° / −64.74° | +80.82° / −65.16° |
| Invitation 3D forearm error, left / right | 11.04° / 4.48° | 10.42° / 5.98° |

The independent rule-based planner never loads the checkpoint. On `near.yaml`
(0.26 m/s cap), the distance and facing checks passed together on 98.28% of main
samples and 100% here. On `near_limited.yaml` (0.22 m/s), both runs missed the strict
0.80–1.00 m band briefly. Main reached 1.018 m (97.11% jointly in range) and this
branch reached 0.796 m (99.31%). All four passed the scene safety checks.

The separate #69 compatibility run included `wave_goodbye` from
`073f0e320fd974f2d31d8d8b8c5de6b1ea005668` with both sets of skill checks enabled.
Each checkpoint produced 3 greeting and 3 goodbye cycles with no visitor contact.
The final neutral took 1.12 s and 1.32 s respectively. All 850 replay steps
matched. This PR leaves that alias to #69. Single runs cannot establish a systematic
timing difference or cover every transition.

## Reproduce

Use the pinned SONIC image, vendor checkout and a fresh output directory on the
simulation host. Restore the [configured datasets and prior](../../../motion_models/config/present_exhibit_v1.yaml),
including the processed episodes referenced by the standing rehearsal manifest.
The original presentation collection is archived under
`~/Documents/humanoid_experiment_evidence/present_exhibit_stations_v1/collection/`.
Run at the workspace root on the host.

```bash
bash motion_models/run_files/train_standing_hands.sh present_exhibit_v1 --present
sha256sum motion_models/outputs/present_exhibit_v1/checkpoint.pt
cases=evaluation/outputs/present_exhibit_v1/cases
python3 -m evaluation.scripts.presentation_trials --output "$cases"
for config in "$cases"/*.yaml; do
    EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config "$config"
done
```

In the SONIC container with EGL from the same root, set `trial` to each printed trial
directory using a workspace-relative path. The reviewer writes raw measured video.
The archived review copies add captions and H.264 encoding.

```bash
python3 -m evaluation.scripts.review_presentation "$trial" --video "$trial/review.mp4"
```

For the standing check use `bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/left.yaml --checkpoint "$checkpoint"`
with each of `motion_models/outputs/{invite_direction_v1,present_exhibit_v1}/checkpoint.pt`.
Generate invitation settings with `python3 -m evaluation.scripts.invite_direction_trials --output "$cases" --checkpoint "$checkpoint"`
in a separate directory for each checkpoint, then run the same evaluator on
`left_225_116.yaml` and `right_525_116.yaml`. Use the two [planner configurations](../planner_follow_v1/)
on both commits. The optional #69 check uses its `wave_goodbye_v1/handoff.yaml` on the
combined code. The server archive also contains the corresponding scenario YAMLs,
test logs and two training digests.
