# Ten skills in MuJoCo — first evaluation plan

The owner selected MuJoCo ground truth for the first review of all ten
[registered skills](../data_collection/data/skills.json). The scene and tests below are a plan.
[Project status](../STATUS.md#what-works-in-simulation) links the results available today.
The proposed checks and thresholds still need owner approval.

## Scene and observations

Use the [reception scene](experiments/reception_v1/README.md) for all ten skills. At entry,
G1 faces +X toward the visitor with the stand directly behind it at (−4, 0) m. The poster
faces +X. Visitors can face G1, turn either side toward it or face away. The 10 × 10 m
floor stays clear between G1 and the presentation spot at (−2.5, 0) m facing the stand.
Keep the front and side layouts for comparisons. Dimensions and clearance margins are
provisional. Autonomous routing and obstacle avoidance are outside this review.

Execution Backend owns the MuJoCo scene and measurements. Evaluation sets the visitor path and
uses measured G1 pose, visitor pose and scene geometry to score motion. Render measured poses
for review. Camera images are unnecessary as policy inputs in this phase.

For later perception tests, the owner chose a global camera on a tall stand extending from the
exhibit, looking down obliquely, and identified the onboard camera as a Stereolabs ZED 2i.
A virtual camera study could check coverage, visitor occlusion behind G1, localization error and
latency before hardware trials. Calibration, world origin, global camera model, compute placement
and hardware deployment remain open.

## Motion sources and switching

Use multiple Motion Models alongside the native SONIC planner. Retain the existing checkpoints
and default. The final model count and per-skill assignments remain open. A candidate split uses
learned standing gestures and planner locomotion, including a return to gestures while waiting
for the visitor. The [handoff trial](experiments/planner_handoff_v1/README.md) demonstrated a
round trip with one standing model and a stationary visitor. The [lead preview](experiments/lead_exhibit_preview_v1/README.md) resumed walking
after a beckon on one route. Switching between different checkpoints still needs testing.

Under the [current interfaces](../ARCHITECTURE.md#public-interface-index), Evaluation scripts
skill requests and timing. Motion Models supplies trajectory windows for Robot Control's
`send_reference(window)`. Native walking uses `send_planner_command(mode, movement, facing, speed)`
directly. A future Brain layer would select the skill, target and switch time outside Evaluation.
The plan defines no new API.

## Proposed behavior and individual trials

Start each skill independently. Keep it active or hold its completed pose until the next request.
Test interruption during motion and from the held pose. Inspect the measured response on both
sides of each switch.

| Skill | Intended behavior | Scenario and evidence to collect |
|---|---|---|
| `wave_greet` | Face the visitor and keep waving naturally. | Move and turn the visitor. Include the [close rear-side crossing](../motion_models/MASKED_FLOW_RESULTS.md) and report facing, gesture continuity and contact separately. |
| `beckon` | Face the visitor and repeatedly gesture for them to come closer. | Vary bearing as the visitor closes in. Check facing and whether the beckoning motion continues. |
| `approach_visitor` | Approach and follow, braking with relative speed to hold distance and facing. | Repeat the [static 2 m start](experiments/planner_approach_v1/README.md), then vary bearing, speed and stops. Plot separation and facing through settling and following. |
| `offer_handshake` | Extend the right hand naturally and hold it steady. | Vary visitor distance and orientation in front. Measure forward reach and wrist drift during the hold. |
| `retract_hand` | Withdraw the offered hand smoothly and stay standing. | Switch from the offer during extension and during the hold. Inspect the return path and final stance. |
| `invite_to_exhibit` | Turn partway toward the poster, keeping the visitor in view, and extend an inviting arm. | Start with the stand behind G1. Compare with the earlier side stands. Check torso orientation and arm direction against the target. |
| `lead_to_exhibit` | Lead straight to the presentation spot. Slow when the visitor lags, wait, turn partway back and beckon, then resume when they catch up. | Compare steady following with a pause and catch-up. Record the sequence, separation, speed, zone clearance and final position and heading. |
| `present_exhibit` | Stand partly turned toward both visitor and poster and alternate explanatory gestures naturally. | Move the visitor during the presentation. Inspect orientation, gesture changes and pointing error during explicit points. |
| `wave_goodbye` | Keep facing the departing visitor and wave gently. | Move the visitor away at changing bearings. Check facing and review the gesture alongside the greeting. |
| `wait_neutral` | Stand naturally and maintain the heading at entry. | Enter from different gestures, including [beckoning with the visitor behind](experiments/standing_visitor_mask_v3/README.md). Measure heading drift and each wrist's offset from neutral. |

## Proposed acceptance and evidence

All numbers below are drafts for this review. Existing experiments retain their original scoring.

- During visitor-facing behavior, target absolute torso heading error relative to visitor bearing
  ≤ 15°. During settled approach and following, target horizontal pelvis-to-visitor distance
  0.80–1.00 m. Report braking and overshoot separately.
- In neutral, target ≤ 3 cm error for each wrist. After leading, target ≤ 20 cm planar error
  from the presentation spot. During pointing, target ≤ 15° angular error to the poster target.
- Check every skill and transition for falls, collisions, entry into the exclusion zone and
  visible motion jumps. Review gesture quality and switch frames on video alongside measured
  joint and root trajectories. Report failures individually.
- Repeat each scenario at least three times. Save revision, configuration, checkpoint or planner
  settings, trial IDs, per-run metrics, pass counts and links to measured-motion videos in the
  [experiment report](README.md#experiment-folders). Include failed trials.
- Agree on scoring windows, aggregation, lag and resume distances, and how to judge smoothness
  before declaring acceptance. A successful isolated trial does not establish continuous operation.

## Proposed sequence of work

1. Confirm behavior and scoring, then build the poster scene and scripted visitor scenarios.
2. Agree on a common skill interface and test interruptions, model-to-model switches and both
   directions of the model/planner handoff in one session.
3. Review the eight standing and gesture skills individually.
4. Review approach and leading with moving visitors, including stops and restarts.
5. Run a continuous visit from neutral through greeting, beckoning, approach, offer, retraction,
   invitation, leading, presentation and goodbye, then return to neutral. Include a delayed
   visitor and review the full video and scores across every switch.
