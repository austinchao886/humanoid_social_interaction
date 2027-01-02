# Project status

Where the project stands now, for anyone starting a new chat or task. Rewrite this page when the
situation changes, and keep it to one page. Reasons and rejected approaches go in
[DECISIONS.md](DECISIONS.md); measurements stay in the experiment READMEs.

Last updated: 2027-01-01

## Current goal

Finish all ten skills and evaluate them with MuJoCo ground truth in a clear, roughly 10 × 10 m
space with [G1 facing the visitor and the stand behind G1](evaluation/experiments/reception_v1/README.md). The [first evaluation plan](evaluation/TEN_SKILLS_V1.md)
covers individual skills, interruptions and a continuous visit using multiple models and SONIC.

## What works in simulation

All results are MuJoCo with SONIC. Nothing here has been tested on the physical G1.

| Capability | Checkpoint or source | Evidence |
|---|---|---|
| Wave and beckon while the visitor moves or turns | `masked_wave_beckon_v1` (default) | 8 of 9 scenarios passed. The close rear-side crossing contacted the visitor. [Results](motion_models/MASKED_FLOW_RESULTS.md) |
| Wave goodbye as the visitor leaves | `standing_visitor_mask_v3` with the greeting wave | 12/12 waved, 6/12 stayed within 15°, 9/12 returned both wrists within 3 cm. [Results](evaluation/experiments/wave_goodbye_v1/README.md) |
| Offer a handshake, retract, return to neutral | `standing_visitor_mask_v3` | 9 of 9 offers and retractions with the visitor in front. Return to neutral can miss the 3 cm wrist target. [Results](evaluation/experiments/standing_visitor_mask_v3/README.md) |
| Invite a visitor to an exhibit, by direction | `invite_direction_v1` | 8 of 8 unseen geometries. [Results](evaluation/experiments/invite_direction_policy_v1/README.md) |
| Present from either side of a poster, then return to neutral | `present_exhibit_v1` (experimental) | [6 new stations and 4 early returns](evaluation/experiments/present_exhibit_v1/README.md). One 16 s schedule and a stationary visitor. |
| Walk from 2 m and stop near a stationary visitor in front | Native SONIC planner | [3/3 on open floor](evaluation/experiments/planner_approach_v1/README.md), [2/3 in the poster scene](evaluation/experiments/poster_visit_v1/README.md#planner). |
| Follow a slow visitor through stops and restarts | Rule-based controller and SONIC planner | [Six trials at a 0.26 m/s command cap](evaluation/experiments/planner_follow_v1/README.md) kept facing within 15°. Distance and facing met the targets on 96.5% of tracking samples. |
| Stand, approach with the planner, return to the model and wave | Planner and `standing_visitor_mask_v3` | 3 of 3 runs, same setup, with thin margins. [Results](evaluation/experiments/planner_handoff_v1/README.md) |
| Select a checkpoint and switch its skills by hand | Evaluation web console | Merged in #51. [Results](evaluation/experiments/manual_standing_console/README.md) |

## Known gaps

- **Learned approach.** No learned checkpoint reliably reaches and holds 0.80–1.00 m from the
  visitor. See [DECISIONS.md](DECISIONS.md#approaches-that-did-not-work).
- **Planner approach.** The [six-bearing trial](evaluation/experiments/planner_bearing_v1/README.md) passed
  the distance and facing checks through 18/18 slow 90° arcs and stops. The initial 135° turn can
  be abrupt. All twelve earlier stop/restart trials briefly left the band, reaching 0.72 m.
  Speeds above 0.16 m/s and moving handoffs remain untested.
  The earlier frontal test measured final facing with a stationary visitor in the poster scene.
- **Skill coverage.** Earlier layouts cover seven skills, with invitation pointing at 0/6 on side posters. `wait_neutral` and
  `approach_visitor` remain partial. The `wave_goodbye` trials brought simulation coverage to eight skills.
  `present_exhibit` brings it to nine. The [lead preview](evaluation/experiments/lead_exhibit_preview_v1/README.md)
  exercises the tenth on one route. The owner accepted the [three-skill preview](evaluation/experiments/exhibit_sequence_v1/README.md)
  for v1. [All ten skills](evaluation/experiments/full_reception_v1/README.md) ran continuously in 6/6 visits
  on one route with one checkpoint. Arm recovery after invitation was the sharpest switch.
  Station entry was within 20 cm in 5/6. Cross-checkpoint switching remains unverified.
- **ARDY demo.** The official demo is installed and generates motion on the CPU. GPU speed and
  motion quality are not verified (#54).
- **ARDY offline.** [GPU inference and MuJoCo replay](evaluation/experiments/ardy_turn_wave_v1/README.md) reached −41.71° torso yaw for a −45° target with seed 42, with no complete wave cycle. SONIC tracking remains untested for this fixed-turn clip.
- **ARDY.** [Partial forecasts](evaluation/experiments/ardy_partial_velocity_v1/README.md) at seed 42 gave the lowest torso error at 50% and the lowest roll at [O](evaluation/experiments/ardy_online_visitor_v1/README.md). No continuous wave. Live control remains untested.
- **ARDY with SONIC.** [Q25](evaluation/experiments/ardy_partial_velocity_v1/README.md) completed [three SONIC simulations](evaluation/experiments/ardy_sonic_tracking_v1/README.md) without falling. The arm lifted but lateral wrist excursions fell below the wave threshold. Live ARDY streaming remains untested.

## Reception evaluation

[Six reception trials](evaluation/experiments/reception_v1/README.md) covered seven skills
and passed safety. Wave covered twelve visitor poses but peaked at 18.04° facing error.
The planner missed its hold at 0.956 m. Both invitations turned left (88.43–88.64°).
Left forearm errors were 23.59–24.08°. The rear stand review now scores the measured
turn side. Only pointing failed on the repeat.

## Earlier front and side poster evaluations

[Six poster trials](evaluation/experiments/poster_visit_v1/README.md) passed the shared safety checks.
Each wave produced 11 cycles but exceeded 15° facing error at times. One planner run finished
at 0.957 m, outside the original hold band. [Phase two](evaluation/experiments/poster_skills_v1/README.md)
brings coverage to 7/10 skills. All 18 additional trials passed safety. Beckon facing and full offer
reach and stability each passed 6/6. Interrupted retractions continued forward
10–12 cm. Neutral settled 15/18 times, missing all three rear beckon returns.
Invitation turns passed 6/6 but poster pointing passed 0/6.

## Next steps

The remaining [sequence](evaluation/TEN_SKILLS_V1.md#proposed-sequence-of-work)
and skill acceptance thresholds await owner confirmation.
