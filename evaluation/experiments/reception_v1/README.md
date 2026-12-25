# Reception layout for the ten skills

The [shared scene](../../../execution_backend/sim/scenes/g1_reception.xml) keeps the
10 × 10 m floor and mirrors the original front stand across the origin. From −X to +X
the order is stand (−4 m), presentation spot (−2.5 m), G1 (near zero), visitor.
G1 starts looking along +X. The poster target faces the arrivals at (−3.975, 0, 1.4) m.
The presentation arrow points back toward the poster. The red rectangle extends
0.5 m beyond the base. Use this scene for future lead, presentation and goodbye
trials when those skills are available.

## Reproduce

Use the implementation in this change based on `24bd1c3d99b8619101f706169d2653e3a39ceac0`.
Verify the final sources with `sha256sum -c evaluation/experiments/reception_v1/source.sha256`.
From the workspace root
on the [provisioned simulation host](../../README.md#before-running-a-trial), run
each once to check scene integration with the seven available skills.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/wave.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/beckon.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/planner.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/hands.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/invite.yaml
```

Check the overhead video and first row of `ground_truth.csv` for a visitor ahead
and a target behind. Inspect `visit_metrics.json` for falls, contacts and exclusion
entries. The existing safety check does not measure whether a visitor can walk past G1.

- Wave uses one continuous path. At 0, 10 and 21 s the visitor stops at X = 1.7 m,
  Y = 0, +0.85 and −0.85 m respectively. Each stop holds four headings for one
  second each, starting at offsets 0, 2, 4 and 6 s. The headings are toward the
  nominal origin, +90°, away and −90° relative to that line. Check 2.55 m travel
  and 963.435° cumulative rotation. These are twelve poses in one trial.
- Beckon, planner and hands reuse the earlier left approach, static planner start
  and offer/retract/neutral schedule with only the scene changed.
- Invite uses station 0° with a 90° reference turn. Both scoring sides share this
  target. The [model](../invite_direction_policy_v1/README.md) chooses the shorter
  turn from measured entry pelvis orientation. For this symmetric target, the reviewer selects the
  arm and rear foot from the sign of the measured torso turn. A zero turn falls
  back to the configured right side and fails the 90° check. The scoring side
  does not command a turn. Side stands retain their required direction.

## Results on 2026-12-25

All six trials (one per configuration plus one invitation repeat) passed shared
safety with no falls, visitor or stand contacts, non-foot floor contacts or zone entries.
Initial absolute facing errors were 0.55–2.31° and absolute target bearings were
177.56–178.35°. All 2,501 video frames decoded and first, middle and last frames
were inspected per trial. All six runs exited zero despite a container Git
worktree lookup error. The base revision was checked on the host.

- [Wave video](evidence/wave/wave_beckon.mp4) and [trace](evidence/wave/ground_truth.csv.gz).
  Each of the twelve poses matched at least 200 samples in its one-second hold
  including the endpoint. Travel was 2.55 m and rotation was 963.435°.
  [25 cycles](evidence/wave/wrist_scores.json) from 5–28 s. Peak absolute facing
  error reached 18.04°, above the draft 15° target.
- [Beckon video](evidence/beckon/wave_beckon.mp4). [Six cycles](evidence/beckon/wrist_scores.json)
  from 5–16 s with 9.68° peak absolute facing error.
- [Planner video](evidence/planner/planner_approach.mp4). The [2 m approach](evidence/planner/planner_metrics.json)
  finished at 0.956 m and missed the original two-second 0.85–0.95 m hold.
- [Hands video](evidence/hands/handshake_sequence.mp4). [Two full offers](evidence/hands/handshake_scores.json)
  reached 20.86 cm. After the interruption at 24.32 s the wrist advanced another
  10.30 cm. All three returns to neutral after retraction settled within 3 cm
  in 0.58–0.60 s. This excludes the earlier rear beckon transition.
- [First invite video](evidence/invite_initial/invite_to_exhibit.mp4).
  The [original fixed-right review](evidence/invite_initial/invite_metrics.json)
  assigned the wrong arm and foot. G1 turned left 88.43°. Its left forearm missed
  by 23.59°, above the draft 15° limit. The original scores are preserved.
  The reviewer was then updated to follow the measured turn for this layout.
- [Repeat invite video](evidence/invite/invite_to_exhibit.mp4) and
  [corrected review](evidence/invite/invite_metrics.json). With the same checkpoint
  and scenario, G1 turned left 88.64° and stepped back 20.22 cm with the left foot.
  Right pivot support was 99.93% with 6.07 cm travel. Only pointing failed, with
  24.08° left forearm error. Both invitations went left. Right turns in this
  layout and passage by a moving visitor remain untested.

These runs check scene integration. They do not establish repeatability or
explain the pointing error. Each evidence directory includes the scenario,
trial metadata, measured trajectory, compressed ground truth and visit metrics.
