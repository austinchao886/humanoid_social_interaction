# Decisions and lessons

Why the project is the way it is, so a new chat does not reopen settled questions or repeat failed
attempts. Newest first within each section. Add a short entry with the date, the decision, the
reason and a link. When a decision is replaced, keep the entry and mark it
`Superseded by <date, title>`.

Rules that follow from a decision live in [AGENTS.md](AGENTS.md). The current state lives in
[STATUS.md](STATUS.md). The first entries were compiled on 2026-12-23 from pull requests and
experiment reports, so they cover only what was written down there.

## Decisions

### 2027-01-01 — Keep the invite, lead and present sequence for v1

The owner considers the [continuous MuJoCo sequence](evaluation/experiments/exhibit_sequence_v1/README.md)
acceptable for the first version. Retain both recorded handoffs. Replaying the measured-pose
warmup reduced wrist excursions in these runs and added about 2.7 seconds. No production
handoff setting was selected.

### 2027-01-01 — Let SONIC swing the arms while leading

For the [first lead preview](evaluation/experiments/lead_exhibit_preview_v1/README.md), the owner
chose a stop and partial turn when the visitor lags. Reserve the learned beckon for a persistent
delay. In a pilot, a distance threshold alone triggered a beckon while the visitor was catching
up, so the preview also checks forward motion before requesting the gesture.

### 2026-12-28 — Track the saved Q25 motion before streaming ARDY

The owner preferred [Q25](evaluation/experiments/ardy_partial_velocity_v1/README.md)
visually and selected its seed 42 trajectory for [Experiment R](evaluation/experiments/ardy_sonic_tracking_v1/README.md).
Reusing the recorded trajectory separates SONIC tracking from inference timing.

### 2026-12-28 — Use one presentation schedule at side stations

The first [presenter](evaluation/experiments/present_exhibit_v1/README.md) uses the 18 approved
captures, a fixed 16 s schedule and a copy of the 158-input decoder. The 86-input path and
existing standing weights stay frozen. A longer return when interrupted reduced peak wrist
travel during pointing on both sides. New gesture sequences and speech timing remain open.

### 2026-12-28: Share the greeting wave with goodbye

The owner chose to reuse the greeting motion for the first goodbye. Keep `wave_goodbye`
as a separate command so the reception sequence and trial records distinguish arrival
from departure. Both use the same learned wave, mask and timing. Switching between
these IDs keeps the wave in progress. [Departure trials and controls](evaluation/experiments/wave_goodbye_v1/README.md).

### 2026-12-28: Hold seed 42 fixed for the first causal ARDY comparison

The owner selected [L](evaluation/experiments/ardy_dynamic_visitor_v1/README.md)
as the visual baseline. [O](evaluation/experiments/ardy_online_visitor_v1/README.md)
keeps its seed and prompt to compare planning methods. Seed robustness remains open.

### 2026-12-28 — Follow a moving visitor with rules and the native planner

For this stage of `approach_visitor`, the owner chose a rule-based controller and the SONIC
planner to keep facing a visitor at about 0.90 m. The static approach latches its first stop,
so the [tracking trial](evaluation/experiments/planner_follow_v1/README.md) continues measuring
relative motion and can resume or reverse steps. The choice of a final deployment policy remains open.

### 2026-12-25: Start the ten skills with G1 between the poster and visitor

The owner chose a [reception layout](evaluation/experiments/reception_v1/README.md) so G1
greets arrivals facing outward and invites them toward the exhibit behind it. The visitor
can turn independently. Keep the earlier layouts as comparisons.

### 2026-12-25: Evaluate the ten skills with MuJoCo ground truth first

Use a semi-fixed, clear space with one poster stand, one G1 and one visitor. This isolates motion
and switching from camera tracking errors. Defer perception to a later phase with an elevated,
oblique exhibit camera and G1's ZED 2i. See the [scene plan](evaluation/TEN_SKILLS_V1.md#scene-and-observations).

### 2026-12-25: Keep multiple motion models alongside the SONIC planner

Preserve the existing gesture checkpoints and leave the model count open. The
[planner handoff](evaluation/experiments/planner_handoff_v1/README.md) worked in a limited static
case while [learned approaches](#learned-approach_visitor-policies) remain unreliable. This leaves
the final approach policy open. Evaluation scripts trials today. A future Brain would choose the
skill, target and switch time. See the [switching plan](evaluation/TEN_SKILLS_V1.md#motion-sources-and-switching).

### 2026-12-24: One Slack thread per topic, replies stay in the thread

The owner discusses and develops a topic in one thread and may come back to it days later. The bot
posts only in the thread, so the channel reads as a list of topics; messages that need the owner
mention them. A thread can hold a new task after its last one is merged or stopped. Finished
threads are marked with ✅ rather than deleted, because a deleted thread cannot be read by the bot
and Slack's free plan hides messages after 90 days, so conclusions belong in this file.

### 2026-12-23: Keep shared project memory in the repository

Codex chats, the Slack bot and the Claude reviewer share only this repository, not each other's
conversations. `STATUS.md` holds the current state and this file holds reasons. Codex's built-in
memories are not the shared source, because the other agents cannot read them and the owner does
not review them.

### 2026-12-22: Claude cleans up after a merge

Developer agents leave their worktrees and branches in place. Claude backs up files that exist only
there, then removes them. See [Cleanup after a merge](AGENTS.md#cleanup-after-a-merge) (#53, #55).

### 2026-12-10: Develop from Slack with a Codex developer and a Claude reviewer

This keeps work going while the owner is away. The owner decides when to merge (#45). Since
2026-12-15 the two agents post through separate Slack apps, and only the Codex app receives
messages (#49, #50).

### 2026-12-08: Change experiment code in the source, never in patch files

Changes stored as patch files were neither reviewed nor tested, and main could not reproduce their
results (#28).

### 2026-12-08: Data Collection does not import Motion Models

Captures that run a model start from Evaluation, which passes the model in as a hook (#31).

### 2026-12-04: Keep `masked_wave_beckon_v1` as the default checkpoint

It passed all 19 gesture segments, against 8 for the older MLP100 and 0 for the two-skill MLP
([results](motion_models/MASKED_FLOW_RESULTS.md)). Later checkpoints are separate candidates and
have not replaced it.

## Approaches that did not work

### 2026-12-25: Planar invitation direction alone missed the side poster targets

The unchanged invitation checkpoint turned correctly in all six [side poster trials](evaluation/experiments/poster_skills_v1/README.md)
but missed the draft 15° forearm target by at least 8°. The earlier semicircle results
do not establish pointing accuracy for targets 3.975 m away and 1.4 m high.
The cause and any model changes remain open.

### Learned `approach_visitor` policies

Fine-tuning on planner demonstrations and teacher takeovers was tried in several rounds. None met
the full distance and facing goal reliably:

| Attempt | Outcome |
|---|---|
| [Everyday encounters](evaluation/experiments/approach_daily_v1/README.md) | 0 of 12 passed |
| [Forward fit from standing](evaluation/experiments/approach_forward_v1/README.md) | Never entered the 0.80–1.00 m band in 12 trials |
| [Forward takeover](evaluation/experiments/approach_forward_takeover_v1/README.md) | All 8 runs stopped outside the band |
| [Midrange takeover](evaluation/experiments/approach_midrange_v1/README.md) | Best snapshot stopped at 1.07–1.32 m |
| [Terminal takeover](evaluation/experiments/approach_terminal_v1/README.md) | 1 of 8 held the band, 0 of 8 passed in full |
| [Random distances](evaluation/experiments/approach_ranges_v1/README.md) | 0 of 8 passed |
| [Startup weighting](evaluation/experiments/mixed_startup_v1/README.md) | Stepped forward, but stopped at 1.20 m and 1.91 m |

The native SONIC planner later passed 3 of 3 runs from 2 m to a stationary visitor in front
([report](evaluation/experiments/planner_approach_v1/README.md)). Whether the planner replaces the
learned approach is not recorded as an owner decision.

### Publishing only new reference windows during a left yield

Skipping the repeated cached window removed the heading resets, but all four runs then contacted the
visitor ([report](evaluation/experiments/approach_cache_resend_v1/README.md)). Preserving the heading
on cached windows reduced facing error in all four matched pairs without contact, though one start
still yielded too little ([report](evaluation/experiments/approach_cached_heading_v1/README.md)).

### A 0.45 s braking horizon for the planner approach

G1 stopped too early in all three runs. The 0.25 s horizon passed 3 of 3
([report](evaluation/experiments/planner_approach_v1/README.md)).
