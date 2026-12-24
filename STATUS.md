# Project status

Where the project stands now, for anyone starting a new chat or task. Rewrite this page when the
situation changes, and keep it to one page. Reasons and rejected approaches go in
[DECISIONS.md](DECISIONS.md); measurements stay in the experiment READMEs.

Last updated: 2026-12-24

## Current goal

Finish the current 10 skills and evaluate each of them with the current Evaluation system (owner,
2026-12-24).

## What works in simulation

All results are MuJoCo with SONIC. Nothing here has been tested on the physical G1.

| Capability | Checkpoint or source | Evidence |
|---|---|---|
| Wave and beckon while the visitor moves or turns | `masked_wave_beckon_v1` (default) | 8 of 9 scenarios passed. The close rear-side crossing contacted the visitor. [Results](motion_models/MASKED_FLOW_RESULTS.md) |
| Offer a handshake, retract, return to neutral | `standing_visitor_mask_v3` | 9 of 9 offers and retractions with the visitor in front. Return to neutral can miss the 3 cm wrist target. [Results](evaluation/experiments/standing_visitor_mask_v3/README.md) |
| Invite a visitor to an exhibit, by direction | `invite_direction_v1` | 8 of 8 unseen geometries. [Results](evaluation/experiments/invite_direction_policy_v1/README.md) |
| Walk from 2 m and stop near a stationary visitor in front | Native SONIC planner | 3 of 3 runs, with thin stopping margins. [Results](evaluation/experiments/planner_approach_v1/README.md) |
| Stand, approach with the planner, return to the model and wave | Planner and `standing_visitor_mask_v3` | 3 of 3 runs, same setup, with thin margins. [Results](evaluation/experiments/planner_handoff_v1/README.md) |
| Select a checkpoint and switch its skills by hand | Evaluation web console | Merged in #51. [Results](evaluation/experiments/manual_standing_console/README.md) |

## Known gaps

- **Learned approach.** No learned checkpoint reliably reaches and holds 0.80–1.00 m from the
  visitor. See [DECISIONS.md](DECISIONS.md#approaches-that-did-not-work).
- **Planner approach.** Only a stationary visitor directly in front has been tested. Moving
  visitors, other angles and final facing have not.
- **ARDY demo.** The official demo is installed and generates motion on the CPU. GPU speed and
  motion quality are not verified (#54).

## In progress

None recorded.

## Next steps

**Open.** The owner has not set a next step yet. Agents: ask the owner instead of inferring one.
