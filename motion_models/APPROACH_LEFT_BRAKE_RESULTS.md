# Left-step initiation and retreat braking

Four left-start and four braking corrections passed data validation. The fixed
2,400-step model completed **0/6** autonomous routes. It took a qualifying first
step in one retreat, neither left yield and one right yield. Both retreat runs
stopped short of the 0.80–1.00 m band. Both left and both right runs contacted
the approaching visitor. This checkpoint remains experimental.

## Data and training

The preceding [takeover experiment](APPROACH_TAKEOVER_RESULTS.md) supplies the
learner for collection and the initialization for training, SHA-256
`b29bb5b34afc418e966f734ec9a0c0e9bd6389a285cc9373981fe1e214eb0ee8`.
Each intervention switches the native controller in a running simulation with
its actual pelvis, feet, base velocity and visitor state. Left corrections
start from an unfulfilled sidestep request and achieved 0.388–0.444 m of directed
teacher pelvis progress. Braking transfers occurred 2.84–2.98 s after the start.
The accepted brake clips ended at 0.887, 0.917, 0.934 and 0.953 m. The rejected
capture ended at 0.916 m but drifted 0.124 m over its final two seconds.

The [dataset selection](../data_collection/data/datasets/approach_left_brake_v1/manifest.jsonl)
contains 20 training and three held-out family-f episodes. The 5,113 overlapping
training windows comprise 302 from new left starts, 1,963 from new braking clips,
and 2,848 from three full demonstrations and nine previous interventions. The
unequal window counts matter when interpreting equal numbers of captured
episodes. Only confirmed teacher target frames receive supervision on corrections.
The run retains the 86-slot observation, the existing approach mask and the
existing reference and tracking interfaces. Seed 26, 2,400 gradient steps.
Training and evaluation here cover `approach_visitor` only.

## Autonomous trials

All trials use the standard MuJoCo visitor schedule and native SONIC. The primary
checkpoint was fixed in advance, SHA-256
`9ab0c09ec0e389bc493b322a00180582afdb9ab02f7bcac262ec6d80fef2280a`.
First-step checks require initial standing drift ≤0.10 m, no visitor contact
through the check, and a directed foot landing ≥0.03 m. Directed pelvis travel
must reach 0.05 m in retreat (2.50–3.80 s) or 0.10 m for a left/right yield
(4.50–6.12/6.60 s). Full routes additionally check visitor clearance and facing.
Stopping requires all final two seconds within 0.80–1.00 m and pelvis drift ≤0.05 m.

| Route | Primary first step | Directed pelvis, runs 1 / 2 | Full route | Physical outcome |
|---|---:|---:|---:|---|
| Retreat and stop | 1/2 | 5.9 / 1.0 cm | 0/2 | Final gaps 0.775 / 0.518 m. Final drift 3.9 / 0.2 cm. |
| Yield left | 0/2 | 0.5 / 2.3 cm | 0/2 | Neither landed a qualifying step. First visitor contact at 6.45 / 6.88 s. |
| Yield right | 1/2 | 13.1 / 7.1 cm | 0/2 | First visitor contact at 6.71 / 7.04 s. |

A fresh run of the preceding checkpoint passed the retreat first step, failed
both lateral first steps and completed 0/3 full routes. The best offline
validation checkpoint from the new fit (step 100, joint MAE 0.1670 rad, SHA-256
`bee9a3f6efa560e07368026a703ab882dbd69890ea7831ad52bb0e0af3d36edc`)
passed 0/3 first steps and 0/3 routes. Repeats use independent native process
starts and the same authored scenarios. These counts describe these executions.

![Measured distance from the G1 pelvis to the visitor](left_brake_distances.png)

## Where the visible oscillation appears

We recorded each published target, the native target SONIC consumed, and actual
MuJoCo joint angles. Native samples match uniquely to the 200 Hz physics trace
by their complete 29-joint vector, within 0.000002 rad. The diagnostic compares
a common 50 Hz grid, applying a third-order forward/backward Butterworth filter
and trimming 0.20 s at either edge. The table uses the 12 leg joints during
10.0–13.8 s of the retreat, after the visitor stopped and without visitor contact.
Plan revision is the RMS difference between two successive plans for the
**same** instant 0.20 s ahead. It measures disagreement about the future.

| Source | Future plan revision | SONIC target, 6–18 Hz | Actual legs, 6–18 Hz | Actual legs, 1–5 Hz | Final gap |
|---|---:|---:|---:|---:|---:|
| Native teacher | n/a | 0.094° | 0.025° | 0.181° | 0.924 m |
| Recorded teacher reference via streaming | 0.00° | 0.081° | 0.024° | 0.129° | 0.673 m |
| Prior model | 8.37° | 0.286° | 0.135° | 1.153° | 1.392 m |
| Fine-tuned, run 1 | 2.05° | 0.087° | 0.123° | 1.362° | 0.775 m |
| Fine-tuned, run 2 | 1.24° | 0.063° | 0.024° | 0.069° | 0.518 m |

The prior policy repeatedly changed its planned leg motion as measured robot
state fed back into the model, even while the visitor stood still. Its actual
target already had extra high-frequency content before tracking. Sending a
recorded teacher reference through the same streaming path reproduced the
teacher's low joint oscillation in this interval. It still missed the desired
world-space gap. The streaming reference specifies joints and root orientation.
Base translation emerges from the tracker, foot contact and simulated dynamics.

The new model reduced revisions and target oscillation. One rollout still
showed substantial lower-frequency motion in the actual legs and residual fast
oscillation. The other became quiet at the wrong distance. The difference
between repeats implicates the closed-loop state as well as the generated
reference. The experiment does not isolate foot contact, gait phase or tracking
gains as an individual cause. Data balance or explicit temporal consistency
could be tested separately.

![Reference revisions and actual joint oscillation](left_brake_jitter.png)

## Reproduction and recordings

Follow the [collection](../data_collection/README.md), [training](README.md) and
[evaluation](../evaluation/README.md) commands. On the experiment host,
`motion_models/outputs/approach_braking_assessment/` contains `trial_ids.json`
for all 15 rollouts (prior, teacher replay, two final and one validation-selected
per route), the measured scores, CSVs, frequency measurements, events and raw
source IDs in `audit.json`. The comparison video shows native teacher, prior and
first fixed run on all routes. A separate correction video marks transfer to the
teacher on one accepted capture per new focus. The plots use horizontal
pelvis-to-visitor distance. Increasing separation after a successful pass is expected.
