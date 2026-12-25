# Five skills in the poster scene

All 18 trials passed the shared safety checks. The two repeatable misses were
right wrist recovery after turning to beckon and forearm alignment with the poster.
These results cover five skills and bring poster coverage to seven of ten.

## Results on 2026-12-25

- **Beckon** met the 15° facing target in 6/6 dedicated trials. Peak errors were
  9.59°, 9.56°, 10.80° from the left and 8.78°, 8.38°, 9.29° from the right.
  Each produced six complete cycles in the 5–16 s window (median period 1.50–1.51 s).
  Both wrists swept 10.35–11.35 cm as the visitor closed to about 0.96–0.98 m.
- **Offer** met both prior checks in 6/6 full holds. Measured entry distance was
  0.80 or 1.22 m. Right wrist reach was 20.68–20.73 cm and maximum hold spread
  was 0.38 mm. These trials test the offer only, without physical hand contact.
- **Retract** withdrew the wrist in all six held and three interrupted offers.
  Both feet stayed supported at all 50 Hz samples. After a hold, mean forward
  position decreased 22.40–23.73 cm. At the 24.32 s interruption the wrist was
  still advancing at 0.31–0.36 m/s over the preceding 100 ms. It continued forward
  another 11.36, 12.41 and 10.33 cm respectively before reversing. Peak measured
  joint steps around the switch were at most 0.0045 rad after holds and 0.0251 rad
  during extension (20 ms samples, −0.12 to +0.20 s window). No smoothness or
  latency threshold is set. Right wrist error was still 6.45–7.21 cm at the end
  of retraction, before the separate neutral command.

| Hands repeat | Reach at interrupt (cm) | Peak (cm) | Delay to peak (s) | Final forward offset (cm) |
|---|---:|---:|---:|---:|
| 1 | 7.72 | 19.08 | 0.48 | −1.43 |
| 2 | 7.73 | 20.14 | 0.46 | −1.82 |
| 3 | 8.73 | 19.06 | 0.44 | −2.73 |

**Neutral** met the wrist settling check in 15/18 returns, excluding initial holds.
All three moving-visitor trials missed the final return at 22.46 s. The right wrist
remained displaced after G1 turned toward the rear visitor. This reproduces the
[previous limitation](../standing_visitor_mask_v3/README.md). The brief turn and
beckon segment began with 111–113° facing error and scored zero complete cycles
in each run. The dedicated approach results do not generalize to this transition.

| Previous command | Settled | Right error (cm) | Left error (cm) | Peak heading drift (°) | Settle time (s) |
|---|---:|---:|---:|---:|---:|
| Retract | 9/9 | 0.08–0.48 | 0.04–0.20 | 2.01–3.44 | 0.58–0.62 |
| Interrupted offer directly to neutral | 3/3 | 0.29–0.40 | 0.12–0.15 | 1.05–1.18 | 0.80–0.84 |
| Wave | 3/3 | 0.19–1.20 | 0.91–1.51 | 5.46–5.70 | 0.88–0.90 |
| Rear beckon, repeats 1/2/3 | 0/3 | 14.05 / 5.35 / 8.85 | 1.17 / 1.16 / 0.85 | 2.40 / 3.79 / 2.97 | never |

Errors are distances between the final and initial hold means (0.5 s each) in
torso coordinates. Heading drift is measured from each neutral entry. The largest
20 ms joint step around a neutral switch was 0.0751 rad or less.

**Invite** passed the signed torso turn check (±5° tolerance) in 6/6 runs and
the 15° pointing check in 0/6. None passed the full [semicircle checks](../../scripts/score_invite_semicircle.py).
The first two left runs also missed the single airborne interval requirement
despite rear travel above 10 cm. All six held both feet down at the end.
Visitor bearing is relative to the torso, positive to the left. It describes
geometry only. Camera visibility was not tested.

| Side and repeat | Turn (°) | Forearm error (°) | Visitor bearing (°) | Visitor distance (m) | Rear airborne intervals ≥40 ms |
|---|---:|---:|---:|---:|---:|
| Left 1 | 45.96 | 23.71 | −46.74 | 0.912 | 0 |
| Left 2 | 45.95 | 23.49 | −46.37 | 0.920 | 2 |
| Left 3 | 45.46 | 23.73 | −46.54 | 0.925 | 1 |
| Right 1 | −47.80 | 25.93 | 44.27 | 0.916 | 1 |
| Right 2 | −48.11 | 25.74 | 45.22 | 0.917 | 1 |
| Right 3 | −47.90 | 26.56 | 45.12 | 0.917 | 1 |

The [earlier invitation benchmark](../invite_direction_policy_v1/README.md) used
a different bearing set and a lower, nearer target. The policy receives planar
direction. The scorer compares the final elbow-to-wrist vector with the 3D vector
from elbow to target. This experiment cannot isolate which geometry change matters.

## Reproduction

Run each command three times from the workspace root on the provisioned simulation host.
Each creates a separate timestamped trial. Use the unchanged checkpoints named in the YAML
files. The bot ran the working tree on base `79d4070` before creating
the implementation commit. Identify that commit after checkout with
`git log -1 --diff-filter=A --format=%H -- evaluation/experiments/poster_skills_v1/hands.yaml`.
The container could not resolve the host Git worktree path. All commands exited
zero and each trial recorded the checkpoint SHA-256 in `trial.json`. Verify the
changed runtime files and inputs with
`sha256sum -c evaluation/experiments/poster_skills_v1/source.sha256`.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/beckon_left.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/beckon_right.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/hands.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/neutral.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/invite_left.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/invite_right.yaml
```

## Measurement protocol

Apply the [phase-one safety checks](../poster_visit_v1/README.md) to each full trial.
Review both views alongside the physics trace and switch measurements. Keep safety separate
from the [draft skill targets](../../TEN_SKILLS_V1.md).

- Beckon uses mirrored approaches after five stationary seconds. Report full-trial peak
  absolute facing error against 15° and measured cycles after the first five seconds.
- Hands combines two full offers (front and offset, visitor yaw 180° and 90°) with a
  short offer interrupted at 0.92 s. Apply the [prior reach and spread checks](../standing_visitor_mask_v3/README.md)
  of at least 15 cm and at most 2 cm only to full offers. Compare switch reach, subsequent
  peak, return and measured joint steps for the three retractions. Check the actual
  extension phase in the trajectory before interpreting the short offer.
- Neutral repeats the moving visitor schedule from the standing experiment, including
  a rear visitor after beckoning. Use the initial hold as baseline. Report both wrist
  errors and continuous settling within 3 cm for at least the last 0.30 s on each return.
  Measure heading drift from each neutral entry.
- Invitations use mirrored ±90° bearings with a ±45° torso goal. Score the final forearm
  against the yellow target at 1.4 m height, report the visitor bearing and separate
  the 15° pointing check from the full legacy semicircle gates. The target differs
  in height and range from the original invitation benchmark.

## Trial evidence

Each row links the dual-view video and archived measurements. Trial IDs below
omit the common prefix `scripted_20261225T`. The archives contain settings,
checkpoint identity, 50 Hz executed poses, skill scores, 200 Hz ground truth
(`ground_truth.csv.gz`) and visit metrics. Standing trials also include synchronized
commands and responses. Invitations include footfall traces.

All 18 schedules matched the accepted skills. No falls, visitor or stand contacts,
non-foot floor contacts or exclusion entries were detected. Minimum clearances were
3.21 m for the pelvis and 0.90 m for the visitor center with the provisional
0.5 m buffer. Maximum changes per 5 ms were 0.0481 rad for a joint and 2.23 mm
for the pelvis, both during the turn into beckoning in neutral repeat 2.
All 7,725 frames decoded at 1280 × 590. Four frames per video were spot-checked,
including the interrupted reach and rear recovery. Sampled frames showed no obvious
pose discontinuity. The close view can crop the visitor, so use the overhead view
for relative placement. These checks cannot exclude brief visual artifacts.

| Scenario | Trial suffix | Evidence |
|---|---|---|
| beckon_left_1 | 221109562958Z | [Video](evidence/beckon_left_1/wave_beckon.mp4) · [Measurements](evidence/beckon_left_1/) |
| beckon_left_2 | 221223698805Z | [Video](evidence/beckon_left_2/wave_beckon.mp4) · [Measurements](evidence/beckon_left_2/) |
| beckon_left_3 | 221338049615Z | [Video](evidence/beckon_left_3/wave_beckon.mp4) · [Measurements](evidence/beckon_left_3/) |
| beckon_right_1 | 221452222700Z | [Video](evidence/beckon_right_1/wave_beckon.mp4) · [Measurements](evidence/beckon_right_1/) |
| beckon_right_2 | 221607218309Z | [Video](evidence/beckon_right_2/wave_beckon.mp4) · [Measurements](evidence/beckon_right_2/) |
| beckon_right_3 | 221722415756Z | [Video](evidence/beckon_right_3/wave_beckon.mp4) · [Measurements](evidence/beckon_right_3/) |
| hands_1 | 221836754337Z | [Video](evidence/hands_1/handshake_sequence.mp4) · [Measurements](evidence/hands_1/) |
| hands_2 | 222016376531Z | [Video](evidence/hands_2/handshake_sequence.mp4) · [Measurements](evidence/hands_2/) |
| hands_3 | 222154755910Z | [Video](evidence/hands_3/handshake_sequence.mp4) · [Measurements](evidence/hands_3/) |
| neutral_1 | 222334452085Z | [Video](evidence/neutral_1/handshake_sequence.mp4) · [Measurements](evidence/neutral_1/) |
| neutral_2 | 222507821499Z | [Video](evidence/neutral_2/handshake_sequence.mp4) · [Measurements](evidence/neutral_2/) |
| neutral_3 | 222641946768Z | [Video](evidence/neutral_3/handshake_sequence.mp4) · [Measurements](evidence/neutral_3/) |
| invite_left_1 | 222815945496Z | [Video](evidence/invite_left_1/invite_to_exhibit.mp4) · [Measurements](evidence/invite_left_1/) |
| invite_left_2 | 222917295042Z | [Video](evidence/invite_left_2/invite_to_exhibit.mp4) · [Measurements](evidence/invite_left_2/) |
| invite_left_3 | 223018426379Z | [Video](evidence/invite_left_3/invite_to_exhibit.mp4) · [Measurements](evidence/invite_left_3/) |
| invite_right_1 | 223120078498Z | [Video](evidence/invite_right_1/invite_to_exhibit.mp4) · [Measurements](evidence/invite_right_1/) |
| invite_right_2 | 223221421947Z | [Video](evidence/invite_right_2/invite_to_exhibit.mp4) · [Measurements](evidence/invite_right_2/) |
| invite_right_3 | 223322851558Z | [Video](evidence/invite_right_3/invite_to_exhibit.mp4) · [Measurements](evidence/invite_right_3/) |
