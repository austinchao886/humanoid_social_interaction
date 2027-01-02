# Interactive G1 evaluation

## Before running a trial

On the Linux workstation host, start from the workspace root. A manual or scripted trial needs:

- A compatible checkpoint on disk. The default is `motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt`.
- The pinned SONIC image from [the Docker profile](../docker/config/config.yaml), its vendor runtime files, and Docker GPU access (default GPU 1; select another with `EVALUATION_GPU`). H.264 export uses the local `social-motion/kimodo:1aece8c-workspace-v2` image.
- For gesture-only trials that use the posture classifier, provision the gesture scoring data. The [wave and beckon manifest](../data_collection/data/datasets/wave_greet_beckon_recovery_v2/manifest.jsonl) is tracked in Git. Provision the episode metadata and trajectory arrays it references under `data_collection/data/processed/multi_skill/wave_greet_beckon_recovery_v2/`. Before MuJoCo or SONIC starts, the gesture worker reads the metadata and prepares its posture reference from the single-skill, non-recovery episodes. Both skills need usable training and validation examples. If data is missing, the worker reports the path. Listing scenarios and rendering a saved trajectory work independently of this dataset.
- A standing clip. The default directory is `evaluation/assets/standing/greet26-v1-front`, which Git ignores; provision the complete `greet26-v1-front` clip directory there. For a different clip, export `EVALUATION_STAND_CLIP=/absolute/path/to/clip` in the host shell before launching the console or scripted trial. Point it to the complete clip directory. The launcher checks for `body_pos.csv` before creating a scripted trial.

When the default standing clip or SONIC vendor directory is absent from a task worktree, the launcher uses the corresponding files from `HUMANOID_MAIN_CHECKOUT` (default `~/Documents/humanoid_motion_ws`) as read-only mounts. Use a main checkout provisioned at the same SONIC gitlink, or explicitly set `EVALUATION_STAND_CLIP` and `APPROACH_VENDOR`.

## Check the poster scene

For the [shared ten-skill reception layout](experiments/reception_v1/README.md), run on the
simulation host from the workspace root.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/reception_v1/wave.yaml
```

In the overhead video, check that G1 starts between the stand and the visitor.
The visitor turns through four orientations at each of three stops in front of G1.
Expect a target of [−3.975, 0, 1.4] m in `visit_metrics.json` and inspect `safety_passed`.

For the earlier front stand comparison, run either scripted trial.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_visit_v1/wave.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_visit_v1/planner.yaml
```

Check the printed trial directory for `ground_truth.csv`, `visit_metrics.json`, skill scores
and an H.264 video showing both the measured G1 and the field from above. The single wave
uses the default checkpoint from the worktree or the read-only main checkout and skips
the switch classifier and its dataset. See the [visit protocol](experiments/poster_visit_v1/README.md)
for expected visitor motion, scoring limits and repeat counts.

For [phase two](experiments/poster_skills_v1/README.md), use the same host setup.
For example, run from the workspace root:

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/poster_skills_v1/hands.yaml
```

The scripted standing and invitation trials mount the selected checkpoint read-only
from the worktree or main checkout. Expect the same trace and dual-view video plus
`handshake_scores.json` or `invite_metrics.json`. Standing scores include neutral
heading drift from entry and right wrist reach at and after a retraction request.

## Open the Web console

```bash
bash evaluation/run_files/evaluate.sh --serve
```

Open [the console](http://127.0.0.1:8767) on that workstation. From a Mac, keep
an SSH tunnel to the workstation open and visit the same URL:

```bash
ssh -S none -o ExitOnForwardFailure=yes -N -L 127.0.0.1:8767:127.0.0.1:8767 adcspublicrobot-codex
```

1. Select a checkpoint and press **開始試跑**. Evaluation probes each checkpoint with the existing Motion Models loaders. Select `standing_visitor_mask_v3/checkpoint.pt` for six skills and an initial `wait_neutral` hold. The default `masked_wave_beckon_v1` starts with a wave and offers three commands for two learned gestures. When using an external vendor checkout, export `APPROACH_VENDOR=/absolute/path/to/GR00T-WholeBodyControl` before launching the console. Discovery and simulation use the same vendor checkout.
2. Wait for **操作中**. Hold **W/S** for world +X/−X and **A/D** for +Y/−Y. **Q/E** turn the visitor left/right independently of position. The on-screen buttons work the same way. For an exact pose, enter x and y in metres and world yaw in degrees; zero faces +X. Use **套用位置與朝向**. Keyboard shortcuts operate outside text fields.
3. Use the visible skill buttons or number keys. **1** selects `wave_greet`, **2** selects `beckon` and **6** selects `wave_goodbye`. Standing checkpoints also provide **3** for `offer_handshake`, **4** for `retract_hand` and **5** for `wait_neutral`. To inspect beckon → neutral, let G1 settle, press **2**, wait for the measured gesture, then press **5** mid-motion. The skill indicator shows the model's accepted command.
4. Press **結束並儲存**. Standing trials link the H.264 video (`handshake_sequence.mp4`), per-segment scores (`handshake_scores.json`) and measured full-body trajectory. The scores include the preceding skill and both wrists' settling time for returns to neutral. Gesture-only trials link the gesture video, wrist plot, CSV, scores and trajectory. Reopen saved runs in **試跑紀錄**. Closing the tab releases movement keys and leaves the current trial available to resume or stop.

### Review a departure

On the simulation host, run this from the workspace root with `standing_visitor_mask_v3` available.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/wave_goodbye_v1/turn.yaml
```

In `handshake_sequence.mp4`, check that the active command changes from `wait_neutral` to
`wave_goodbye` at 3.4 s and back at 12.4 s. In `handshake_scores.json`, inspect the
wave's mean and peak facing error and the final neutral segment's wrist settling time.
[All paths, greeting control and direct ID change](experiments/wave_goodbye_v1/README.md).

## Run a scripted scenario

From the workstation host, list the presets or run one with the configured checkpoint.

```bash
bash evaluation/run_files/evaluate.sh --list-scenarios
bash evaluation/run_files/evaluate.sh --scenario wave_left
```

| Scenario | Visitor in G1 world coordinates (metres) | Skill commands |
| --- | --- | --- |
| `front` | Fixed at (2, 0), facing G1 | Wave → beckon → wave at 0, 12, 24 s |
| `wave_left`, `wave_right` | Fixed at (1.7, +0.85) or (1.7, −0.85), world yaw 180° | Wave for 16 s |
| `beckon_left`, `beckon_right` | Same left and right positions and yaw | Beckon for 16 s |
| `turn_in_place` (default) | Fixed at (2, 0), turns from 180° to 0° at 6–8 s and back at 18–20 s | Same 36 s sequence as `front` |
| `turn_in_place_legacy` | Fixed at (2, 0), follows the archived 180° → 90° → 0° → 180° → 0° sequence | Same 36 s sequence as `front` |

Set the default checkpoint, scene and scenario in `evaluation/config/config.yaml`. To override the checkpoint for one run, add `--checkpoint motion_models/outputs/<run>/checkpoint.pt`. Each file in `evaluation/config/scenarios/` defines one duration, skill schedule and visitor pose timeline. The legacy turn preset follows the original benchmark’s recorded post-step timestamps.

The runner prints its output directory under `evaluation/outputs/<scenario>_<timestamp>/`. It saves the resolved inputs in `scenario.yaml`, the measured trajectory in `executed_trajectory.npz`, the wrist results in `wrist_scores.json` and the video in `wave_beckon.mp4`. An existing self-contained scripted settings file can also be run with `--config PATH`.

## Export videos from saved trajectories

From the workstation host, run `evaluation/run_files/render.sh` with a completed trial directory and a new MP4 path. Input paths are relative to the workspace root or absolute paths within it. The exporter uses the simulation image for offline rendering and writes a browser-playable H.264 video at 25 fps.

```bash
trial=evaluation/outputs/turn_in_place_20261205T070022482449413Z
bash evaluation/run_files/render.sh "$trial" evaluation/outputs/full.mp4
bash evaluation/run_files/render.sh "$trial" evaluation/outputs/switch.mp4 --start-s 10 --end-s 14
```

The clip includes the start and excludes the end. Captions show the original simulation clock. Single-trial videos show the measured G1 and a second view of the visitor.

To compare checkpoints, supply a second completed trial. Both recordings must have matching simulation timestamps and requested skills at every tick. Pick runs with the same visitor scenario for a controlled comparison. Each panel shows its own measured pose, the common command and any recorded active skill. A physical gesture can begin later than its command.

```bash
runs=motion_models/outputs/masked_benchmark
left="$runs/legacy-turn_in_place-20261204T225001351032"
right="$runs/candidate-turn_in_place-20261204T225001350072"
bash evaluation/run_files/render.sh "$left" evaluation/outputs/comparison.mp4 \
    --compare "$right" --label "MLP100" --compare-label "masked_wave_beckon_v1"
```

The same clip options apply to a comparison. Completed open-floor G1 runs from the original benchmark are also supported. Their recorded base and named joints are displayed in the Evaluation G1 scene.

## Experiment folders

`evaluation/experiments/<name>/` holds one experiment's settings, results, evidence and a README naming the commit and command that produced them. Code an experiment needs is changed in the source in the same PR, never stored as a patch file; see [Experiment code changes](../AGENTS.md#experiment-code-changes). Existing `.patch` files there are historical records.

## Measure a near-visitor Teacher handover

From the root of the materialized terminal-approach workspace on the simulation host, run `bash evaluation/run_files/test_teacher_turn.sh torso30_replay paced left 1`. The launcher creates a fresh output directory. Use `right` for the other placement, `baseline` for the current Teacher and a new repeat number for each fresh simulation. In the pinned SONIC environment run `python -m evaluation.scripts.assess_torso_turn_probe evaluation/outputs/torso30_replay` to score the completed runs. Acceptance requires 2 s of uninterrupted torso alignment within 15°, horizontal distance in 0.80–1.00 m throughout, and zero visitor contact. See the [runtime prerequisites, replay and results](experiments/torso30_teacher_v1/README.md).

## Following a moving visitor with the SONIC planner

Run either command from the workspace root on the simulation host. Each launches a fresh isolated MuJoCo trial.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_follow_v1/visit.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_follow_v1/near.yaml
```

The first trial starts near 2 m. The second starts close to the 0.90 m target. Setting both
`visitor` and `tracking_start_s` in a single-skill `planner_approach` trial enables feedback
through stops and restarts. The scenario drives the visitor. Only measured state reaches the controller.
Scoring starts at the configured time, with safety monitored from the start of the trial.
Open `planner_approach.mp4` for the synchronized views and `planner_metrics.json` for coverage and
excursions. The [experiment report](experiments/planner_follow_v1/README.md) explains the tracking
criteria. Omit both fields for the original static approach. Planner handoff still uses the static route.

### Changing bearing at the first 0.90 m crossing

From the workspace root on the simulation host, run a visitor arriving from G1's left rear.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_bearing_v1/left135.yaml
```

The `visitor.approach_arc` scenario starts relative to the measured torso and pelvis. It supplies
its own visitor poses and tracking start, so omit visitor keyframes and `tracking_start_s`.
The visitor walks toward G1's initial position, then moves around the pelvis position measured
at the first 0.90 m crossing. The pivot stays fixed. See the `arc` and `hold` sections of
`planner_metrics.json` for separate results and the [six-bearing report](experiments/planner_bearing_v1/README.md)
for the remaining commands and paired videos.

## Terminal approach from 2 m

For the native SONIC planner without a checkpoint, run this from the workstation host at the workspace root. Use the pinned SONIC image and standing clip described above. Gesture datasets are not required.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_approach_v1/config.yaml
```

Each invocation starts a fresh isolated MuJoCo simulation and prints a separate `evaluation/outputs/planner_approach_<timestamp>/` directory. Read `planner_metrics.json` for the pass result and braking evidence. See the [static planner experiment](experiments/planner_approach_v1/README.md) for the three-repeat procedure, scoring and artifacts.

The [terminal approach evaluation](experiments/approach_terminal_v1/README.md) compares the step-1200 parent and two independently archived snapshots against a stationary visitor. The report provides the host rollout command, packet audit, synchronized MuJoCo replay and distance/facing curves.

The [midrange takeover benchmark](experiments/approach_midrange_v1/README.md) compares the step-400 parent with independent fine-tuned rollouts from 2 m, including measured gaps, torso facing, footfalls and a synchronized replay.

The [forward-step takeover experiment](experiments/approach_forward_takeover_v1/README.md) compares actual alternating foot landings, distance and facing on independent teacher-free rollouts. The report includes a synchronized MuJoCo replay.

## Standing-start approach experiment

The [frontal approach study](experiments/approach_forward_v1/README.md) compares six independent checkpoint and warmup configurations against the original MuJoCo benchmark. It includes the measured distance and facing curves, replay and reproduction commands.

## Everyday approach evaluation

The [everyday approach study](experiments/approach_daily_v1/README.md) documents the pinned simulation runtime and host commands for stationary, mutual-approach, hold and follow trials. It includes the distance and facing thresholds and the individual run results.

## Left-yield tracking experiment

The [left-yield tracking study](experiments/approach_left_tracking_v1/README.md) documents its pinned evaluation runtime, the A/B simulation command, and how to reproduce the side-by-side replays and measured lateral and facing curves.

## Diagnose approach pelvis yaw

The [paired pelvis-yaw study](experiments/approach_pelvis_yaw_v1/README.md) traces the network prediction, the outgoing SONIC windows, the native target and the measured body. It gives the experimental runtime prerequisites, launch commands and measured results for two held-out left passages.

## Held-out approach pilot

From the Linux GPU host in the workspace root, use the trained experimental checkpoint:

```sh
bash evaluation/run_files/evaluate.sh --pilot-route g:incoming --checkpoint motion_models/outputs/approach_pilot_v1/checkpoint.pt
```

The visitor starts relative to the measured robot pose after warmup. Family g
starts at 0.90 m and family h at 1.80 m. Run hold, incoming, away and reverse for
each family. The tracker streams references predicted from live observations.
The measured 200 Hz trace and `pilot_metrics.json` are saved under the trial
directory. A stability stop preserves the physical prefix and records failure.
Review distance, turn drift, reaction direction and contact before testing
transitions. Use `EVALUATION_STAND_CLIP` and `APPROACH_VENDOR` to locate the
installed assets from a separate worktree.

For a reference-path diagnostic, use the saved probe YAML with `--config`, for
example `bash evaluation/run_files/evaluate.sh --config evaluation/outputs/approach_pilot_assessment/pilot_g_away_VS3wjVL0.yaml`.
The YAML contains a `paired_probe` episode NPZ and its exact `pilot` scenario
from episode metadata. After the standard checkpoint warmup, validated recorded
joint targets and root orientations drive the streamed windows. Joint velocity
is differentiated on the measured timestamps. The experiment report distinguishes
these open-loop diagnostic trials from learned behavior scores.

## Evaluate a checkpoint on the yielding routes

From the workspace root on the Linux GPU host, select one of the same three
visitor routes used in Data Collection.

```sh
bash evaluation/run_files/evaluate.sh --yield-route pass_left --checkpoint motion_models/outputs/approach_pilot_v1/checkpoint.pt
```

Repeat with `retreat_stop` and `pass_right`. The checkpoint receives the normal
masked Observation and supplies the motion references. The evaluation runner
uses the measured pelvis, torso, visitor and collision geometry to score the
trial with the same function as the demonstration. See `pilot_metrics.json`,
`pilot_trajectory.npz` and `approach.mp4` in the printed trial directory.
The [trial report](../data_collection/docs/approach_yield.md) compares the
original pilot checkpoint with the demonstration controller.

## Score a first step after correction training

From the Linux GPU workspace root, run the normal yielding trial with the learned
checkpoint. The evaluation uses model references for the whole route.

```sh
bash evaluation/run_files/evaluate.sh --yield-route pass_left --checkpoint motion_models/outputs/approach_takeover_v1/final.pt
```

Repeat with `retreat_stop` and `pass_right`. `first_step.json` scores a touchdown
after at least 40 ms airborne, directed foot placement and directed pelvis travel
during the route's first-response window. The same check rejects visitor contact
before the end of the window and excessive initial drift. `pilot_metrics.json`
scores the entire route. For an older measured trace, run the following inside
the SONIC container from the workspace root.

```sh
python -m evaluation.scripts.first_step pass_left evaluation/outputs/TRIAL/pilot_trajectory.npz
```

## Diagnose changes between motion references and measured joints

From the Linux workspace root, copy `evaluation/config/config.yaml` to a local
YAML file and set `record_motion_signals: true` there. Run the usual simulation
entry point with the file and an explicit checkpoint.

```sh
bash evaluation/run_files/evaluate.sh --config /path/to/signals.yaml --yield-route retreat_stop --checkpoint motion_models/outputs/approach_left_brake_v1/final.pt
```

A completed pilot writes `motion_signals.npz`. It contains the 50 Hz requested
reference, overlapping replans at the same future frame, and native SONIC target
and measured angles matched to the 200 Hz physics trace by joint configuration.
From the workspace root inside the SONIC Python environment, run the following
on a contact-free interval (times in seconds).

```sh
python -m evaluation.scripts.reference_smoothness evaluation/outputs/TRIAL/motion_signals.npz 10 13.8
```

The same command accepts an original paired dataset episode. It reports RMS
angle oscillation in degrees across leg or arm joints in the 1–5 and 6–18 Hz
bands. Compare the same physical phase, excluding visitor contact.

## Compare replan intervals from a measured start

From the Linux GPU workspace root, create an experiment YAML by copying the
defaults and adding the paired-start settings. The following example records
a live left-yield trial through the decision at 4.60 s (tick 230 at 50 Hz).

```sh
mkdir -p evaluation/outputs/replan_inputs
cp evaluation/config/config.yaml evaluation/outputs/replan_inputs/capture.yaml
cat >> evaluation/outputs/replan_inputs/capture.yaml <<'YAML'
paired_start:
  fork_tick: 230
  replan_ticks: 10
YAML
bash evaluation/run_files/evaluate.sh --config evaluation/outputs/replan_inputs/capture.yaml --yield-route pass_left --checkpoint motion_models/outputs/approach_left_brake_v1/final.pt
```

Copy this YAML to a second file and add `source: evaluation/outputs/TRIAL/prefix.npz`
under `paired_start`, replacing TRIAL with the recorded output ID. Run the same
command using the second file, once at `replan_ticks: 10` and once at 20.
Repeat the 10-tick branch as a same-period control. Use a fresh capture for
each route and independent starting state. Retreat uses fork tick 130 (2.60 s).
Both branches keep the 50 Hz observation clock and the 10-tick publication
interval. The 20-tick branch skips the inference at the fork and reuses the
previous plan, then predicts ten ticks later and every twenty ticks thereafter.

The replay drives the native tracker with the recorded warmup and measured
prefix at 200 Hz. MuJoCo and the policy resume closed loop at the fork.
`fork.json` verifies the physics and policy fingerprint and records the
latest DDS joint command. `fork_plan.npz` retains the first published plan.
Each process starts its own native SONIC session. Internal native state and
DDS scheduling can vary even with identical measured history.

For a retreat, align native and learned trajectories by the visitor schedule.
In the SONIC Python environment at the workspace root, use either a native
`physics.npz` or a trial's `pilot_trajectory.npz`.

```sh
python -m evaluation.scripts.retreat_timing evaluation/outputs/TRIAL/pilot_trajectory.npz --walk-start 2.5 --walk-end 8.0 --csv /tmp/retreat.csv
```

This reports when the pelvis first sustains 3 cm of backward displacement,
average backward speed during both halves of visitor motion, the last
sustained quiet period along the visitor's course and the actual horizontal gap.
See the [checkpoint comparison](REPLAN_COMPARISON.md) for route outcomes and plots.

## Test facing and braking with a fixed approach checkpoint

From the Linux GPU workspace root, run the opt-in feedback preset on each route.

```sh
for route in pass_left retreat_stop pass_right; do
  bash evaluation/run_files/evaluate.sh --yield-route "$route" --approach-feedback \
    --checkpoint motion_models/outputs/approach_left_brake_v1/final.pt
done
```

The operator chooses the route. Its entry in `feedback_routes` selects a
0.4 s model period for left yielding and 0.2 s for retreat and right yielding.
The same existing tracker receives a trajectory every 0.2 s. Lateral feedback
adjusts the waist yaw and pelvis yaw reference from live visitor bearing and
measured torso yaw. Retreat feedback uses measured relative radial velocity
to project the gap and blend the learned gait toward the checkpoint standing
pose. A bounded alternating joint correction helps close a remaining gap
after visitor motion stops. Near the target, a standing hold dampens the gait. Recovery requires a persistent low-speed miss. Parameters are in `approach_feedback_settings`.
The runner can combine this preset with a matching paired-start YAML.

A completed trial writes `approach.mp4`, `pilot_metrics.json` and the measured
`pilot_trajectory.npz`. The assessment uses the horizontal pelvis-to-visitor
distance and the measured torso yaw error to the visitor. See the
[measured outcomes and curves](APPROACH_FACING_STOP.md).

From the workspace root inside the SONIC runtime, export the 200 Hz time series
with `python -m evaluation.scripts.approach_tracking evaluation/outputs/TRIAL/pilot_trajectory.npz /tmp/tracking.csv`.
The signed yaw error wraps to ±180° and is positive when the visitor lies to the torso's left.

## Native approach fine-tuning experiment

The [native planner study](experiments/approach_native_round1/README.md) compares the original
and fine-tuned approach policies on six held-out MuJoCo routes and links their measured curves.
The reproducible verification entry point is `python -m evaluation.scripts.prepare_native_round1`
from the materialized workspace root in the pinned SONIC environment. It records step evidence,
then calls Data Collection to publish the selection and Motion Models to build the training inputs.

## Random-distance approach benchmark

From the materialized workspace root on the simulation host, run `bash evaluation/run_files/evaluate_range_fit.sh evaluation/experiments/approach_ranges_v1` with the published candidate checkpoint installed and the SONIC vendor and standing clip configured. This starts eight independent MuJoCo trials and creates a fresh output bundle. In the pinned SONIC environment run `python -m evaluation.scripts.assess_range_fit evaluation/outputs/approach_ranges_v1_heldout` to verify the measured distances, torso headings, contacts and actual robot travel. See the [source runtime, results and videos](experiments/approach_ranges_v1/README.md).

## Score an approach between two gestures

The three-skill [pilot runtime](https://github.com/austinchao886/humanoid_social_interaction/pull/5) accepts timed
`wave_greet`, `approach_visitor` and `beckon` entries with a checkpoint trained on all three.
The main workspace ships a two-gesture model. To score an existing trial, run this command
from the workspace root in the SONIC environment: `python -m evaluation.scripts.inspect_trial evaluation/outputs/TRIAL`.

In `wrist_scores.json`, each approach segment reports the final horizontal pelvis-to-visitor
distance, its range over the final 2 seconds, and the final and maximum absolute torso facing
errors. The distance-and-facing check requires every sample in that window to be within
0.80–1.00 m and 15°. The next command's first sample belongs to the next segment. An
incomplete hold or missing torso measurements receives a status and a null verdict. Older
pilot trials can supply measured yaw through their adjacent 200 Hz `pilot_trajectory.npz`.
Switches involving approach have no two-gesture posture latency. This check measures
spacing and facing; collision, fall and gait checks use their respective trial metrics.

See the [mixed three-skill trial](experiments/mixed_warm_v1/README.md) for the scheduled sequence, measured stopping distance, torso facing and full replay.

## Collect a demonstration that starts from a learner checkpoint

Data Collection owns approach captures but loads no models. For a takeover or
correction capture, run this from the workspace root on the Linux GPU host:

```sh
bash evaluation/run_files/collect_with_model.sh ROUTE TAKEOVER_CHECKPOINT [brake|third_step]
```

It runs `data_collection/run_files/collect_approach.sh` with
`evaluation.scripts.collect_with_model` as the collector. That module passes the
Motion Models learner ([takeover_learner.py](scripts/takeover_learner.py)) and the
checkpoint's observation recorder ([native_observation_stream.py](scripts/native_observation_stream.py))
to Data Collection's `collect()`. The capture directory and the follow-up
`finish_approach.sh` step are unchanged. `python -m evaluation.scripts.verify_forward_intervention`
checks a packaged takeover collection against the learner checkpoint.

From the provisioned workspace root on the simulation host, use `bash evaluation/run_files/collect_with_model.sh handshake_sequence motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt`. The capture runs the normal isolated MuJoCo trial with a learned wave and a measured right-arm demonstration. Its fresh output directory contains `handshake_sequence.mp4` (1×), `synchronized.npz` (50 Hz observations, reference and measured state), `published_windows.npz` and `handshake_scores.json`. [Scenario, evidence and array semantics](experiments/handshake_sequence_v1/README.md).

### Standing handshake collection and closed-loop test

Start at the workspace root on the provisioned simulation host. Prepare the source directories using the Data Collection README. The capture uses the published `masked_wave_beckon_v1` checkpoint for gestures and each group's seven recorded right-arm joints for the standing handshake teacher.

```bash
for source in data_collection/data/raw/standing_hands/near_*; do
    python3 -m evaluation.scripts.standing_hand_collection "$source" || break
done
while read -r group; do
    python3 -m evaluation.scripts.standing_hand_collection "data_collection/data/raw/standing_hands/$group" --raised || break
done < evaluation/experiments/standing_hand_skills_v1/raised_groups.txt
```

The 12 follow-up sessions use two wave-to-offer transitions at different command times. They enter the same right-arm track 68% through the reach-to-hold interval, matching the raised wrist. Each completed group has a `run.json` pointer to the synchronized recording. Completed groups are skipped on retry. After dataset admission and training, run a checkpoint-only evaluation with the normal launcher.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_hand_skills_v1/nominal.yaml
```

The trial directory includes a full-speed video, the actual published reference windows and measured G1/visitor tracks. Additional switch schedules and measurement definitions are in [the experiment](experiments/standing_hand_skills_v1/README.md).

### Wave, beckon and handshake transitions

After preparing the standing hand sources, collect the additional timed handoffs on the simulation host, from the workspace root:

```bash
while read -r group; do
    python3 -m evaluation.scripts.standing_hand_collection "data_collection/data/raw/standing_hands/$group" --gesture-switches || exit 1
done < evaluation/experiments/standing_hand_skills_v1/raised_groups.txt
```

Each session includes two beckon-to-offer transitions. Offers can lead directly to either gesture. The last offer leads to retraction and neutral. After packaging and fitting, use the standard evaluator:

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_gesture_switches_v2/beckon_first.yaml
```

The [experiment report](experiments/standing_gesture_switches_v2/README.md) includes the four evaluation schedules, checkpoint comparison and videos.

### Evaluate visitor-independent standing skills

From the workspace root on the provisioned Linux host, after fitting or provisioning the [masked standing checkpoint](../motion_models/README.md#standing-handshake-candidate):

```bash
for scenario in handshake_80cm handshake_120cm handshake_160cm chain_wave_first chain_beckon_first neutral_moving neutral_front; do
    bash evaluation/run_files/evaluate.sh --config "evaluation/experiments/standing_visitor_mask_v3/$scenario.yaml" || break
done
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_hand_skills_v1/early.yaml \
    --checkpoint motion_models/outputs/standing_visitor_mask_v3/checkpoint.pt
```

Each run writes a full-speed video, measured trajectory and segment scores to a fresh trial directory. To translate the visitor, supply `visitor.position_keyframes_m` as increasing `[time_s, world_x_m, world_y_m]` rows starting at time zero and `position_xy_m`. The runner interpolates linearly and holds the last point. See the [test settings, scoring definitions and videos](experiments/standing_visitor_mask_v3/README.md).

To measure rotation on switching from a side-facing gesture into a standing skill, run the same checkpoint against the left and right schedules from the provisioned workspace root on the Linux host.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/left.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/standing_heading_hold/right.yaml
```

Each standing segment in `handshake_scores.json` reports measured torso drift relative to the beginning of the uninterrupted standing sequence. Compare the peak with the last half-second mean to distinguish a transient from a sustained rotation. [Measured comparisons](experiments/standing_heading_hold/README.md).

From the provisioned workspace root on the host, run `bash evaluation/run_files/evaluate.sh --config evaluation/experiments/mixed_startup_v1/stand.yaml` or use `sequence.yaml` in the same directory. With `record_footfalls: true`, the launcher saves each live physics step and scores forward landings within each accepted approach segment in `wrist_scores.json`. See the [two-trial comparison](experiments/mixed_startup_v1/README.md).

### Preview the exhibit invitation demonstrations

From the provisioned workspace root on the Linux simulation host, run one direction at a time.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_exhibit_demo_v1/right.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_exhibit_demo_v1/left.yaml
```

The trial streams a named demonstration reference into SONIC at the simulation clock. Open the reported `invite_to_exhibit.mp4` for measured full-body and foot views. Each directory also contains the actual physics trajectory and `invite_metrics.json` with foot contact, rear placement and arm direction. [Demonstration sources and results](experiments/invite_exhibit_demo_v1/README.md).

To preview the quarter turn with the exhibit directly behind G1, run `bash evaluation/run_files/evaluate.sh --config evaluation/experiments/invite_rear_90_v1/right.yaml` from the same host workspace root. Use `left.yaml` for the opposite turn. Both scenarios use the same scene. The video displays the measured torso angle from entry. [Rear exhibit videos and measurements](experiments/invite_rear_90_v1/README.md).

For an exhibit-centered invitation sweep, prepare the [semicircle cases](experiments/invite_semicircle_v1/README.md) with the measured turn collection in the pinned simulation environment. From the repository root on the simulation host run `bash evaluation/run_files/collect_invite_semicircle.sh evaluation/outputs/invite_semicircle_v1 right`, then repeat with `left`. Each case records a measured movie, physics foot contacts, and synchronized pre-step observations and SONIC targets.

Other single-skill demonstrations can use the same `demonstration_reference` setting with their own recorded skill ID. From the provisioned host workspace root run `bash evaluation/run_files/evaluate.sh --config path/to/scenario.yaml`. The generic review writes `demonstration.mp4`. An `invite_to_exhibit` review additionally requires a left/right turn side and `record_footfalls: true`, and writes the existing `invite_to_exhibit.mp4` and `invite_metrics.json`. Capture-only runs end after recording.

### Evaluate a learned exhibit presentation

Start at the workspace root on the simulation host with the [trained presentation
checkpoint](../motion_models/README.md#train-the-fixed-exhibit-presentation) and the provisioned
reception scene. Generate the ten XML and YAML pairs and run a full example.

```bash
python3 -m evaluation.scripts.presentation_trials --output evaluation/outputs/present_exhibit_v1/cases
EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config evaluation/outputs/present_exhibit_v1/cases/left_middle.yaml
```

These scripted trials use `standing_hand_policy`, `capture_only` and `record_footfalls`.
From the same workspace root in the SONIC container with EGL and writable outputs,
set `trial` to the reported trial directory under `evaluation/outputs` and run

```bash
python3 -m evaluation.scripts.review_presentation "$trial" --video "$trial/review.mp4"
```

Expect `handshake_scores.json`, `presentation_metrics.json` and a two-view rendering of
measured poses. Omit `--video` to rescore without rendering. The [experiment](experiments/present_exhibit_v1/README.md)
lists the unseen stations, interrupt times and matching clips.

### Evaluate a learned exhibit invitation

In the pinned SONIC Python environment, from the workspace root, generate the ten scene/config pairs. This writes geometry and scoring targets under `evaluation/outputs/invite_direction_cases/`. The runner reads the exhibit from the scene and gives its planar position to the policy at skill entry.

```bash
python -m evaluation.scripts.invite_direction_trials
```

On the provisioned Linux host, from the same workspace root with the candidate installed, run a single checkpoint trial or the whole sweep.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/outputs/invite_direction_cases/left_225_85.yaml
for config in evaluation/outputs/invite_direction_cases/*.yaml; do
    bash evaluation/run_files/evaluate.sh --config "$config" || exit 1
done
```

Each trial writes a measured full-body and foot-view movie, a 200 Hz contact trace and `invite_metrics.json`. An empty `failures` array means the trial met every demonstration acceptance threshold. [Angles, radii and measured results](experiments/invite_direction_policy_v1/README.md).

### Run a complete ten-skill reception

At the workspace root on the provisioned Linux host, place the `present_exhibit_v1` checkpoint
at `motion_models/outputs/present_exhibit_v1/checkpoint.pt` and run

```bash
EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config evaluation/experiments/full_reception_v1/steady.yaml
```

Use `delayed.yaml` in the same directory to make the visitor pause during leading. The
`reception` option selects the scripted opening and the measured approach and arrival
conditions. After goodbye, `trial.json` should reach phase `end` and `visit_metrics.json`
should report `safety_passed`. Follow the [replay and measurement instructions](experiments/full_reception_v1/README.md)
to verify the recorded controller changes and inspect the transitions.

### Invite, lead and present in one session

On the provisioned Linux host at the workspace root, use the `present_exhibit_v1` checkpoint
at the path below. Run the full sequence with

```bash
EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config evaluation/experiments/exhibit_sequence_v1/steady.yaml
```

The `exhibit_sequence` option selects the standing handoff. Use `direct.yaml` to shorten it
or `beckon.yaml` for a delayed visitor. The final skill waits for measured settling at the
station. Check `trial.json` for the `finish` phase after presentation, the actual native
motion sequence and the contact checks in `visit_metrics.json`. Follow the
[replay instructions](experiments/exhibit_sequence_v1/README.md) to render both views.

### Lead to the exhibit with an optional beckon

From the provisioned Linux host workspace root, place the experimental `present_exhibit_v1`
checkpoint in `motion_models/outputs/present_exhibit_v1/checkpoint.pt` and run

```bash
EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config evaluation/experiments/lead_exhibit_preview_v1/beckon.yaml
```

Use `steady.yaml` or `pause.yaml` for the other two visitors. In the printed trial directory,
check `trial.json` for the requested phases, actual native modes, final position and heading.
Check `visit_metrics.json` for contacts and exclusion events. For a completed long wait expect
a return to `planner_motion` after `streamed` and an `arrive` phase. For the two other cases,
expect planner control throughout. These capture-only trials write measured physics for
[separate video rendering and review](experiments/lead_exhibit_preview_v1/README.md).

### Static visitor planner handoff

From the workspace root on the simulation host, run
`bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_handoff_v1/config.yaml`
with the provisioned visitor-masked standing checkpoint. It uses one isolated,
scripted session to stream standing references, approach with the native planner
and stream a standing wave. Check `handoff_metrics.json` for each run's result
and `planner_handoff.mp4` for measured motion. The
[experiment notes](experiments/planner_handoff_v1/README.md) specify the
repeat procedure, source evidence and acceptance measurements.

## Offline G1 kinematic replay

From the Linux host workspace root with the configured simulation image
available locally, run the following with an unused output folder.

```bash
bash evaluation/run_files/kinematic_replay.sh \
  --trajectory motion_models/outputs/ardy_turn_wave_v1/run02/motion.npz \
  --output evaluation/outputs/ardy_turn_wave_v1/run02
```

The isolated renderer uses EGL on EVALUATION_GPU (default 0), mounts the
workspace read-only except evaluation/outputs and starts no tracking process.
Use workspace paths. It reads [named poses](../motion_models/README.md#offline-ardy-inference)
at uniform sample times. Joint velocities are optional. An adjacent
constraints.json enables target heading comparisons. The visitor is placed
outside the camera views. See the [experiment](experiments/ardy_turn_wave_v1/README.md)
for metrics and limitations.

Kinematic replay scores both wrists. The original `wave` and
`commanded_turn_wave` keys still refer to the right wrist. For the left wrist,
read `left_wave` and `commanded_turn_left_wave`. The scorer mirrors the
left lateral coordinate to compare peaks in the same anatomical direction.
The saved torso-frame wrist coordinates retain their physical signs. Compare
both arms before interpreting a score as compliance with a hand instruction.

When constraints.json includes visitor_xy_m, the overhead view shows the visitor
and the close-up omits it to keep the hands visible. The compass shows commanded
heading in gold and torso heading in cyan. See [K/L/M](experiments/ardy_dynamic_visitor_v1/README.md)
for motion scores, reproduction commands and limitations.

### Compare causal visitor replay

Follow the [L/O commands](experiments/ardy_online_visitor_v1/README.md) from the
host workspace root. Kinematic replay also saves torso_roll_deg and torso_pitch_deg
in kinematics.npz. With both replay directories present, run the comparison
with the existing ARDY Python environment.

```bash
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion motion_models/outputs/ardy_online_visitor_v1/run03 \
  --replay evaluation/outputs/ardy_online_visitor_v1/run03
```

The command checks the visitor samples, update coverage and command bearings
and writes comparison.json in the replay directory.

### Compare velocity prediction

After [generating and replaying L/O/P](experiments/ardy_velocity_visitor_v1/README.md),
run from the Linux host workspace root with the ARDY environment.

```bash
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion motion_models/outputs/ardy_velocity_visitor_v1/run02 \
  --replay evaluation/outputs/ardy_velocity_visitor_v1/run02 --include-prediction
```

This checks that P updates on the same frames as O and reconstructs every
logged forecast from sampled visitor positions. In comparison.json, timing
refers to O and prediction_timing refers to P.

### Compare partial velocity forecasts

After [generating and replaying the five runs](experiments/ardy_partial_velocity_v1/README.md),
run from the Linux host workspace root using the ARDY environment.

```bash
~/.local/share/humanoid_motion_ws/ardy/bin/python -m evaluation.scripts.compare_ardy_online \
  --motion motion_models/outputs/ardy_partial_velocity_v1/run02 \
  --replay evaluation/outputs/ardy_partial_velocity_v1/run02 --partial
```

The partial mode uses O as the reference timeline. It audits Q25, Q50, Q75
and P against the specified velocity fractions and writes comparison.json,
including pelvis MAE and final torso heading. Timing keys are timing for O,
Q25_timing, Q50_timing, Q75_timing and prediction_timing for P.

### Track a saved ARDY reference in MuJoCo

[Experiment R](experiments/ardy_sonic_tracking_v1/README.md) prepares the
Q25 input and 50 Hz demonstration. From the Linux host workspace root with
those files in place, run one isolated trial with:

```bash
EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh --config evaluation/experiments/ardy_sonic_tracking_v1/R.yaml
```

Expect trial.json, footfall_trace.npz, executed_trajectory.npz and
demonstration.mp4 under the printed trial directory. Repeat twice, then
pass those three directories to the [comparison command](experiments/ardy_sonic_tracking_v1/README.md#reproduction).
It renders recorded poses and checks the trial hash, time grid and visitor
path before producing comparison scores and plots.
