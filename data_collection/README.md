# Humanoid Motion — Data Collection

Canonical skills live in `data/skills.json`. Collections use Dataset Contract v1.
The old workspace is a preserved source, not the destination for new data.

For existing data, use the validation commands below to check a collection or dataset selection, then choose an episode for replay. The files in [configs/](configs/README.md) preserve collection recipes from the original workspace.

## Structure

- `data/raw/`: byte-preserved Kimodo and PICO inputs, including unlabeled recordings.
- `data/processed/<skill-or-multi_skill>/<collection>/`: validated core trajectories,
  per-episode metadata and typed annotations; source-specific settings under provenance.
- Every direct child under each `data/processed/<skill-or-multi_skill>/` category
  is a Collection with collection.json, manifest.jsonl and episodes/. Reference,
  measured and paired data share this layout; record_type describes their semantics.
- `data/datasets/`: rebuilt selections pointing to converted files with new hashes;
  split definitions are separate from collections.
- `configs/`: canonical original recipes; generation/capture has not been run.
- `contracts/dataset/1.0.0/`: core contract and recognized annotation profiles.
- `scripts/validation/`: read-only numerical, metadata, path and hash checks.
- `scripts/validation/validate_selection.py`: read-only selected-file and group/split checks.
- `tests/`: synthetic fixtures, no real robot or simulation launch.
- `docs/migration/`: source hashes, migration report and original tooling snapshot.

## Semantics

Skills are `skill_id` values registered in skills.json; no legacy_intents registry
field is used. One collection contains episodes. An episode is a full recording,
with many frames. Dataset selections reference episodes rather than duplicate arrays.

Measured trajectories contain actual executed physical state. Recovery paired data
instead uses measured pre-step observation with its contemporaneous reference as
core paired inputs/targets. Its post-step execution remains separately named and
sample-stage documented in exact annotations. Raw model predictions and SONIC inputs
remain distinct. No reference, visitor height or group ID is invented.

Visitor position/velocity is 2D world XY. Robot root remains 3D pelvis body-origin,
quaternion wxyz. Linear velocity is world-frame; angular velocity pelvis-local.
Original physical timestamp intervals are retained, time starts at zero and the
original offset is recorded. A nominal 50Hz declaration does not imply resampling.

Unknown groups are null: those episodes may pass storage validation but must not be
used for training until grouping is resolved. Model-required optional fields and
quality acceptance must also be checked by the consuming Motion Models pipeline.

## Collect an approach_visitor demonstration

From the workspace root on the Linux GPU host, run:

```sh
bash data_collection/run_files/collect_approach.sh
# Replace run-ID with the directory name printed by the collector.
bash data_collection/run_files/finish_approach.sh run-ID approach_visitor_v1
```

Use the pinned SONIC image, the installed SONIC checkout with its planner and
TensorRT engines, and a standing clip. The default clip is the one scripted
evaluation uses, `evaluation/assets/standing/greet26-v1-front` (Git ignores it;
see [evaluation/README.md](../evaluation/README.md)). Set
`EVALUATION_STAND_CLIP` or `APPROACH_VENDOR` for other locations.
Both commands use an isolated loopback container on GPU 1 by default
(`EVALUATION_GPU` overrides it). Each acquisition creates a new raw run. For
a new accepted collection, choose an unused collection ID.

The settings in `config/config.yaml` specify the route and teacher gains. The
teacher uses visitor position and velocity to drive the native SONIC planner.
During acquisition the G1 moves under MuJoCo physics. The 200 Hz trace retains
the full robot pose and simulated visitor. Each 50 Hz native packet contains
the measured joint angles and contemporaneous planner reference. Preparation
matches all 29 angles to a unique physical substep and checks packet sequence,
coverage, active planner and elapsed time. The skill mask belongs to Motion Models.

The finishing command writes the measured replay, distance CSV/plot, metrics and
validation report under `data/raw/approach_visitor/run-ID/`. Horizontal distance
is measured from the G1 pelvis to the visitor center. The collection under
`data/processed/approach_visitor/` is published after the behavior gates and
the Dataset Contract v1 training validator pass. Raw runs and collections are
local data artifacts. This single route supplies one episode in one group.

**Recorded run `run-iO2rzcMJ`.** The G1 started at 2.000 m. During the stationary
visitor's turn (10–12.5 s), separation was 0.899–0.901 m and pelvis drift was
1.8 mm. While the visitor walked away at 0.20 m/s (14–20 s), separation was
0.854–1.012 m. The run ended at 0.865 m with 13.1° maximum torso-facing error
over the whole run and zero visitor contacts. The validator accepted one episode
with 1,300 paired samples and zero warnings. Three earlier tuning runs were
excluded for distance, idle or facing errors.

### Turn toward stationary and incoming visitors

From the Linux GPU host in the workspace root, select an optional route:

```sh
bash data_collection/run_files/collect_approach.sh incoming_right
bash data_collection/run_files/finish_approach.sh run-ID approach_incoming_right_v1
```

Choose `static_left`, `static_right`, `incoming_left` or `incoming_right`.
Omitting the route selects the original `turn_follow` demonstration. Bearings and
initial visitor headings are relative to G1's torso at the end of standing
initialization. Incoming visitors walk in a straight line with a small course
offset toward the starting robot location. The settings snapshot includes the
selected route, visitor speed, walk interval and teacher parameters.

The teacher sends zero translational speed while turning until the measured torso
faces within 12° for ten consecutive control ticks. For a closing visitor it
projects relative velocity onto the line of sight to anticipate the gap, then
commands a slower forward step, idle or a backward step. The facing command
continues to point toward the visitor. Each route has its own episode and group ID.

| Recorded route | Initial bearing | Visitor speed | Start of translation | Final gap | Largest measured retreat |
|---|---:|---:|---:|---:|---:|
| `static_left` · `run-dHEYDxoP` | +65° | 0 | 1.40 s | 0.915 m | — |
| `static_right` · `run-yHJRk3vg` | −55° | 0 | 1.56 s | 0.917 m | — |
| `incoming_left` · `run-LDk49lB4` | +50° | 0.10 m/s | 1.18 s | 0.865 m | 0.625 m |
| `incoming_right` · `run-t4JC2B0S` | −55° | 0.15 m/s | 1.72 s | 0.985 m | 0.840 m |

The translation times mark release of the first walking command. During the turn,
maximum measured pelvis displacement ranged from 2.0 to 5.0 cm. For incoming
visitors, the fraction of physics samples within 0.80–1.00 m after first entering
the band and before the visitor stopped was 100% (left) and 96.1% (right). Retreat
is the largest drop in cumulative measured pelvis travel projected onto torso
forward during the visitor walk. All four runs ended in band, with zero visitor
contacts. After turn release, the largest 95th-percentile facing error was 10.7°
and the single largest error was 15.2°. Each accepted episode spans 23 s with
1,150 aligned planner packets. Two earlier incoming runs were excluded, one for
contact and one for spending too little of its tracking interval in band.

### Matched approach pilot

The `approach_pilot` families in `config/config.yaml` fix distance, bearing, speed
and split before recording. Families a–e train, f validates, and g–h are held
out for closed-loop testing. Each tests hold, incoming, away and reversal. For
the revised teacher the visitor ramps up and down and pauses before reversing.
The raw settings distinguish these clips from early constant-speed captures.

From the workspace root on the Linux GPU host:

```sh
bash data_collection/run_files/collect_approach.sh pilot_c_reverse
bash data_collection/run_files/finish_approach.sh run-ID pilot_c_reverse_NEW_ID
```

The paired collection's metadata gives the route family as its group ID.
`pilot_metrics.py` measures turn drift, facing, contact, distance and actual signed
movement from physics. Admission requires a final two seconds inside 0.80–1.00 m,
at least 75% in that band in the tracking interval, minimum distance at least
0.75 m, the requested motion response, and zero visitor contacts. Evaluation uses
these same checks on learned physical trajectories. To build a fresh selection,
run `python3 -m data_collection.scripts.select_approach_pilot OUTPUT COLLECTION...`
with the accepted collection directories. It includes the original gesture
selection, validates grouping and hashes, then publishes the manifest.

## Collect a retreat or side-step demonstration

From the workspace root on the Linux GPU host, run the existing collector with
`retreat_stop`, `pass_left` or `pass_right`. It prints a fresh capture directory.
Supply that run ID and a new collection name to render and validate it.

```sh
bash data_collection/run_files/collect_approach.sh retreat_stop
bash data_collection/run_files/finish_approach.sh run-ID approach_retreat_stop_v1
```

All three recipes start at 0.94 m. The visitor approaches at 0.085 m/s and
either stops or accelerates toward 0.26 m/s on a straight course offset by
±9°. The demonstration controller uses measured relative position and velocity.
Inside 0.90 m it requests a backstep. A sustained predicted loss of clearance
in the visitor's path triggers a lateral step toward the nearer edge. It
keeps facing the visitor and holds the selected side while they pass. The
distance can increase once the visitor walks past. A short dip during slow
backward walking gets a longer recovery interval before triggering a side-step.

`data_collection/config/config.yaml` owns the visitor geometry and response
parameters. The capture's `metrics.json`, `distance.csv`, `distance.png` and
`replay.capture.mp4` describe the measured MuJoCo trajectory. An accepted
collection requires the physical behavior checks, uniquely matched native
references, and Dataset Contract v1 training validation. The pass checks use
the G1 collision geometry and visitor proxy radius to measure clearance from
the visitor's entire straight lane. See the [measured trials](docs/approach_yield.md).

## Collect a correction from a stalled model

From the Linux GPU workspace root, pass the experimental learner as the second
argument. Provision it inside the worktree used by the simulation. Data Collection
loads no models, so a capture that runs a learner checkpoint starts from
Evaluation's `collect_with_model.sh`. It takes the same arguments as
`collect_approach.sh` and supplies the Motion Models policy to the collector.

```sh
learner=motion_models/outputs/approach_yield_fit_v1_step2400/fixed_step.pt
bash evaluation/run_files/collect_with_model.sh pass_left "$learner"
bash data_collection/run_files/finish_approach.sh run-ID correction_pass_left_new
```

Use `retreat_stop`, `pass_left` or `pass_right`. The model controls the tracker
from its normal streaming warmup. A shadow copy of the yielding teacher observes
the evolving robot. It requests an intervention after 0.20 s of desired motion
with less than 0.035 m of pelvis progress in the requested direction. The
tracker switches to native planner mode in the same physics session. The
visitor continues on its original clock.

The raw capture preserves the whole approach to the switch, native motion names,
measured joints, target packets and the exact learner digest. The paired
correction retains 0.60 s of pre-request history and 2.60 s of planner labels.
A contiguous planner suffix, exact joint-to-physics alignment, zero visitor
contact and a directed teacher step are required. The metadata field
`provenance.parameters.behavior.first_teacher_frame` is the first confirmed
expert-target index in the packaged episode. Supervised future knots must all
fall on or after this index. The existing `group_id` keeps route repeats together.

## Replay one episode in MuJoCo

Edit `collection` and `episode` at the top of `run_files/replay.sh`. Use a path
relative to `data/processed/` and an episode ID from its manifest. In the `sonic_tracker`
container, list the available IDs from the workspace root:

```sh
cd data_collection/run_files
./replay.sh --list
```

With MuJoCo running and the simulated G1 standing, enable streaming manually
in the SONIC terminal. In the replay shell, run one of the following:

```sh
./replay.sh                        # Play the episode selected in replay.sh
./replay.sh --episode 000-reverse  # Override the selection for one run
```

Replay validates the collection and reads the selected episode in memory.
For measured recordings the measured joint motion becomes the new tracking
target. For paired recordings select `--source measured` or `--source reference`.
Replay samples the recorded timestamps at 50 Hz and publishes protocol-v1
windows with final-pose padding for SONIC's encoder. One publisher owns the
pose port per run. Before another episode toggle streaming off and on manually
to reset the controller's frame index. Terminal output reports sent frames.

## Inspect and validate a collection

From this workspace root:

```sh
python3 -m data_collection.scripts.validation.validate_dataset --registry data_collection/data/skills.json validate data_collection/data/processed/wave_greet/wave_fast16_v1
python3 -m data_collection.scripts.validation.validate_selection data_collection/data/datasets/wave_greet_beckon_v1 --for-training
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s data_collection/tests -q
```

CLI validation writes JSON to stdout and preserves the input trajectories.

## Read measured episodes from another module

Other modules read selected episodes through
`data_collection.scripts.dataset_episodes.single_skill_measured_episodes(dataset_id)`.
It yields each unmixed, non-recovery episode with its split, skill, timestamps,
joint names and measured joint positions. Select joints by name; the reader does
not promise a column order.

## Archived v1 migration tools

The tag `data-collection-before-migration-cleanup` contains the four historical
converters, their tests and the migration instructions. Read the original guide
from the workspace root:

```sh
git show data-collection-before-migration-cleanup:data_collection/scripts/processing/README.md
```

Migration reports and provenance remain in `docs/migration/`.

## Existing generation/capture tools

The exact previous tools, entrypoints and documentation are preserved in
`docs/migration/original_tooling.tar.gz`. They depend on the existing Kimodo/SONIC
runtime, old exporter and simulation runner. They are source references, not installed
as active v1 producers. Blindly running them would reintroduce old layouts and labels.
Their runtime integration must be ported alongside Robot Control / Execution Backend;
this data migration does not claim that hardware collection, generation, preview
services or training pipelines were executed or ported. Original source remains
available in socialnav_humanoid_ws. New data must pass v1 validation before admission.

Edited motions and cycles are Reference Episodes in normal Collections. The arm
Collection explicitly uses 14 arm joints; the Beckon reference uses 29 joints.
No missing leg joints, measured execution or neutral hold durations are fabricated.
See docs/migration/collection_normalization_report.json for the latest changes.

## Near-visitor Teacher handover in simulation

The optional `HandoverFrame.near_turn` command is for a stationary visitor already near the target distance. Evaluation starts it at the recorded 12 s handoff. It uses the torso bearing and converts navigation commands into the native planner's initial pelvis frame. The evaluation launcher accepts `paced` to use the adjusted Teacher and `baseline` to use the original Teacher. See the [experiment and measured range](../evaluation/experiments/torso30_teacher_v1/README.md).

## Terminal approach from 2 m

Terminal approach demonstrations start with the step-1200 learner 2 m from a stationary visitor. From the reconstructed workspace root on the simulation host, run `bash evaluation/run_files/collect_with_model.sh terminal_stall motion_models/outputs/approach_midrange_v1/final.pt`. Finish each successful handoff using `bash data_collection/run_files/finish_approach.sh RUN_ID terminal_stall_ID`. The [terminal approach experiment](../evaluation/experiments/approach_terminal_v1/README.md) specifies the 1.05–1.32 m handoff and post-capture checks.

The [midrange intervention experiment](../evaluation/experiments/approach_midrange_v1/README.md) documents admission of measured two- and three-step takeovers, including distance, learner speed and teacher facing.

The [forward-stall intervention experiment](../evaluation/experiments/approach_forward_takeover_v1/README.md) documents the simulated learner-to-Native-Teacher capture, paired trajectory admission and source checks.

For a braking demonstration, run these commands from the Linux workspace root.
Use the capture ID printed by the first command.

```sh
bash evaluation/run_files/collect_with_model.sh retreat_stop motion_models/outputs/approach_takeover_v1/final.pt brake
bash data_collection/run_files/finish_approach.sh run-ID brake_new
```

The visitor must have started moving. Transfer requires at least 5 cm of actual
backward travel, 0.08 m/s filtered backward speed and a gap within 0.16 m of
0.90 m. The expert continues through the visitor's stop. The last two seconds
must stay within 0.80–1.00 m, with at most 5 cm of pelvis drift and a 95th
percentile speed of at most 0.06 m/s (0.4-second velocity average). Visitor
contact disqualifies the clip. Only confirmed native planner targets are labels.

## Range-randomized approach demonstrations

The [range-fit experiment](../evaluation/experiments/approach_ranges_v1/README.md) contains the selected native route configurations and eight measured recordings indexed by the [training and validation manifest](data/datasets/approach_ranges_v1/manifest.jsonl). From the materialized terminal-approach workspace on the simulation host, run `bash data_collection/run_files/collect_approach.sh ranges_0_hold` after installing the published route settings. Verify and package the result with `bash data_collection/run_files/finish_approach.sh run-ID ranges_0_hold`. The report lists the terminal conditions, packet matching checks and replay prerequisites.

### Standing handshake training data

From the workspace root on the provisioned Linux host, extract the 48 accepted near groups from the original visitor-welcome archive. The archive includes the original trial manifest, split assignments and measured right arm.

```bash
bash data_collection/run_files/standing_hands_data.sh extract /path/to/welcome-trajectories.tar.gz
```

After Evaluation has replayed each source and supplied its synchronized trial recording, package the measured state and corresponding pre-SONIC reference through Dataset Contract v1. This host entry point uses the configured image on CPU.

```bash
bash data_collection/run_files/standing_hands_data.sh package standing_hands_v1
```

The collection lives under `data/processed/multi_skill/` and the selection under `data/datasets/`. Admission checks reference/state alignment, visitor contact, file hashes, 60 captures across 48 source groups, their original 36/6/6 group split and schema validation. Use a fresh selection name when collecting a new realization.

For the gesture-switch supplement, prepare the base and raised-entry recordings above, then acquire the additional sessions through Evaluation. To admit both the original captures and the 12 supplemental captures with their original group assignments, run from the workspace root on the simulation host:

```bash
bash data_collection/run_files/standing_hands_data.sh package standing_gesture_switches_v2 --gesture-switches
```

The [mixed_startup_v1 manifest](data/datasets/mixed_startup_v1/dataset.json) reuses the three-skill pilot split and adds ten existing expert-takeover recordings to training. From the workspace root, validate the published selection with `python3 -m data_collection.scripts.validation.validate_selection data_collection/data/datasets/mixed_startup_v1 --for-training`. When a new recording needs model inference, run `bash evaluation/run_files/collect_with_model.sh ROUTE CHECKPOINT` from the host workspace root.

### Compose an exhibit invitation reference

The exhibit invitation preview uses a short measured turn from `turn_steps_teacher_v1` and a two-arm gesture aimed at a fixed exhibit. Data Collection authors the named reference clip. Evaluation tracks it through SONIC and records the free MuJoCo response. From the workspace root inside the pinned SONIC image with the original collection provisioned, this command writes a new reference file.

```bash
python -m data_collection.scripts.invite_reference right evaluation/experiments/invite_exhibit_demo_v1/right.xml /tmp/invite_right.npz
```

The [review package](../evaluation/experiments/invite_exhibit_demo_v1/README.md) contains both generated references and the host commands to preview them.

For a quarter turn toward a rear exhibit, run `python -m data_collection.scripts.invite_reference right evaluation/experiments/invite_rear_90_v1/rear.xml /tmp/invite_rear_right.npz --turn-deg 90` in the same environment. Use `left` to mirror the turn with the same exhibit position. [Rear exhibit results](../evaluation/experiments/invite_rear_90_v1/README.md).

### Store exhibit-centered invitation captures

The semicircle collection stores paired SONIC reference targets and measured pre-step G1 state. Each episode retains its original turn group, the turn-side choice, and the exhibit position and height. Robot and visitor positions share a world frame centered at the exhibit. From the workspace root in the provisioned Python environment, package the Evaluation report into a fresh collection and validate it.

```bash
python -m data_collection.scripts.package_invite_semicircle evaluation/outputs/invite_semicircle_review.json evaluation/outputs data_collection/data/processed/invite_to_exhibit/invite_semicircle_v1
python -m data_collection.scripts.validation.validate_dataset --registry data_collection/data/skills.json validate data_collection/data/processed/invite_to_exhibit/invite_semicircle_v1
```

See the [semicircle experiment](../evaluation/experiments/invite_semicircle_v1/README.md) for geometry, capture commands and admission criteria.
