# Motion Models

## Current model: Masked Flow + IntentArm

The default Sim Evaluation checkpoint is `motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt`.
It contains both the whole-body model and the arm network for `wave_greet` and `beckon`.
[Live inference](scripts/masked_inference.py) also accepts `wave_goodbye` whenever the
checkpoint supports `wave_greet`. Both commands use the same 86 inputs, mask, slot 77
value and arm timing. The accepted ID stays distinct in `active_skill`. A direct ID
change keeps the same plan history and phase. The standing policy supplies the same
previous-wave flag on entry to `wait_neutral` from either ID. Training labels and weights
are unchanged. See the [MuJoCo comparison](../evaluation/experiments/wave_goodbye_v1/README.md).
Run these commands from the workspace root.

| Task | Where to run | Command |
|---|---|---|
| Train a fresh checkpoint | Linux host | `bash motion_models/run_files/train_masked_flow.sh` |
| Predict references for one recorded episode | SONIC container | `bash motion_models/run_files/infer_masked_flow.sh "$checkpoint" "$episode" "$output"` |
| Evaluate the default checkpoint in simulation | Linux host | `bash evaluation/run_files/evaluate.sh --scenario turn_in_place` |
| Select a checkpoint interactively | Linux host | `bash evaluation/run_files/evaluate.sh --serve` |

The active training configuration is [config/config.yaml](config/config.yaml). To run inference or evaluation after cloning, provision the checkpoint at the default path above or select another compatible checkpoint. Git ignores the trained weights.

Training starts from the MLP100 initialization weights named by `prior` in
[config/config.yaml](config/config.yaml): `motion_models/priors/mlp100_initial_pose.pt`, which Git
ignores. Provision that file before training; the launcher checks it against `prior_sha256` and
stops before starting Docker when it is missing or different. Set `MOTION_PRIOR=/path/to/weights.pt`
to train from other weights; the checksum is then skipped and the run records the file's sha256. Offline inference uses the trained checkpoint and the
episode's matching JSON metadata. Choose a new output filename for each prediction.

Example inside the SONIC container:

```bash
checkpoint=motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt
episode=data_collection/data/processed/multi_skill/wave_greet_beckon_recovery_v2/episodes/intent26-wb-08-c-normal.npz
output=motion_models/outputs/offline_wb_08.npz
bash motion_models/run_files/infer_masked_flow.sh "$checkpoint" "$episode" "$output"
```

A successful prediction prints the reference-frame and replan counts. The new NPZ contains `time_s`, `joint_names`, the per-frame `sonic_reference`, and the planned windows in `future_references` with their `future_start_frames`.

The model architecture, historical benchmark commands and results are documented in [Masked Flow](MASKED_FLOW.md).

## Configure the 86-slot observation

Edit `observation_masks` in [config/config.yaml](config/config.yaml) to select the groups for each skill.
The whole-body Flow encoder always receives seven 86-slot frames. Indices below start at zero.

| Group | Slots | wave_greet | beckon | approach_visitor |
|---|---|---|---|---|
| `robot_state` (joints and pelvis) | 0–66 | yes | yes | yes |
| `visitor_bearing` or `visitor_relative_xy` | 67–68 | bearing | bearing | XY in metres |
| Visitor heading | 69–70 | masked | masked | masked |
| `visitor_velocity_xy` | 71–72 | masked | masked | m/s |
| `current_skill` | 77 | 0 | 1 | 2 |
| `gesture_timing` (wave clock, previous skill, phases, blend, startup) | 73–76, 78–85 | yes | yes | masked |
| Information-bearing slots | | 79 | 79 | 72 |

The two position groups are mutually exclusive. Bearing has a fixed length of 2 for compatibility.
XY and velocity use the pelvis heading as their axes. Velocity is the backward difference of
the visitor's **world** positions over measured time, then rotated into these axes. The first
frame starts at zero. G1's own velocity is in `robot_state`. Unselected slots equal their
checkpoint normalization mean, so they normalize to zero. The gesture layout also has three fixed marker
slots (73, 76, 85); the counts exclude those constants.

When the active mask changes, the history starts at the switch and pads missing frames with
the first new observation. Gesture-to-gesture switches keep their history when the masks match.
Training saves the selected skills' masks in the checkpoint. Existing v1 checkpoints retain
their original gesture masks. The approach mask defines inputs for data and testing. The
delivered checkpoint and training selection cover wave and beckon.

Inside the SONIC container, run `python3 -m unittest discover -s motion_models/tests -v` from
the workspace root to verify channel visibility and the normalized 7×86 input on skill switches.

## Archived baseline

The Git tag `motion-models-before-baseline-cleanup` contains the first-generation
MLP, its shell entry points, and the historical benchmark and scoring scripts.
For their original commands, run
`git show motion-models-before-baseline-cleanup:motion_models/MASKED_FLOW.md`.

## Terminal approach from 2 m

The [terminal approach fit](../evaluation/experiments/approach_terminal_v1/README.md) fine-tunes the step-1200 midrange checkpoint on verified expert windows. It archives separate validation-selected and fixed-horizon weights. From the reconstructed workspace root on the host, run `MOTION_PRIOR="$PWD/motion_models/outputs/approach_midrange_v1/final.pt" bash motion_models/run_files/train_masked_flow.sh approach_terminal_v1 --config motion_models/config/approach_terminal_v1.yaml --save-final` into a fresh model output directory.

The [midrange approach fit](../evaluation/experiments/approach_midrange_v1/README.md) records new expert-only windows, the independent checkpoints and the host training command.

The [forward-step fine-tuning experiment](../evaluation/experiments/approach_forward_takeover_v1/README.md) records the validated intervention selection, independent candidate weights and training command.

## Experimental approach fine-tuning

The [standing-start experiment](../evaluation/experiments/approach_forward_v1/README.md) records the training inputs, checkpoint hashes and MuJoCo results for supervised forward-approach candidates. Its recipe uses the isolated approach-capable runtime.

## Three-skill approach pilot

From the Linux GPU host in the workspace root, after provisioning the collections
listed in the `approach_three_skill_pilot_v1` manifest, run:

```sh
bash motion_models/run_files/train_masked_flow.sh approach_pilot_rerun --profile approach_pilot
```

`MOTION_PRIOR` can point a worktree to the installed initialization checkpoint.
The pilot uses the same 86-slot input and each skill's configured mask. For
planner demonstrations the target is the paired joint reference plus native
pelvis orientation converted from wxyz to roll, pitch and yaw. Gesture annotations
still supply the original SONIC target. The pilot samples skills equally and
selects the checkpoint by mean per-skill validation joint MAE. The whole-body
network supplies locomotion arm swing; IntentArm supplies gestural arms.

The [pilot results](APPROACH_PILOT_RESULTS.md) list the fixed checkpoint, held-out trials, and recorded-reference diagnostic.

## Train the first-step correction experiment

From the Linux GPU workspace root, provision the collections in
`data_collection/data/datasets/approach_takeover_v1/manifest.jsonl` and the prior
checkpoint from the preceding three-demonstration fit. Choose a fresh output ID.

```sh
MOTION_PRIOR="$PWD/motion_models/outputs/approach_yield_fit_v1_step2400/fixed_step.pt" \
  bash motion_models/run_files/train_masked_flow.sh approach_takeover_rerun --profile approach_takeover --save-final
```

The profile fine-tunes approach only using the existing 86-slot mask. Native
planner targets supervise each future knot. Observations preceding the switch
supply the trajectory that led to the stall. Nine correction episodes supply
gradient updates. Three pilot family-f episodes form the validation split.
The runner saves the lowest validation error checkpoint at `checkpoint.pt`
and the requested fixed-horizon snapshot at `final.pt`. See the
[first-step experiment](APPROACH_TAKEOVER_RESULTS.md) for the physical results.

## Fine-tune left yielding and retreat stopping

From the Linux GPU workspace root, provision the collections in the
`approach_left_brake_v1` selection and the previous takeover checkpoint.

```sh
MOTION_PRIOR="$PWD/motion_models/outputs/approach_takeover_v1/final.pt" \
  bash motion_models/run_files/train_masked_flow.sh approach_left_brake_rerun --profile approach_left_brake --save-final
```

This profile retains the original three full routes and nine earlier corrections,
adds four left-start and four retreat-braking corrections, and holds out three
pilot family-f episodes. Use the fixed 2,400-step snapshot for the primary
comparison. See the [measured outcomes](APPROACH_LEFT_BRAKE_RESULTS.md).

## Adjust an approach reference during evaluation

The optional `ApproachFeedback` processor accepts the frozen policy reference,
measured pelvis pose/velocity, visitor position and torso yaw at each 50 Hz tick.
It returns the same timed reference type and publication cadence. Lateral mode
retains the policy's leg positions. Retreat mode scales motion amplitude and adds
a small terminal stepping correction when the visitor stops outside the desired
distance. The [evaluation entry point](../evaluation/README.md#test-facing-and-braking-with-a-fixed-approach-checkpoint)
selects the period and mode and records the resulting physical motion.

## Random-distance approach candidate

From the materialized step-1200 simulation workspace on the host, run `MOTION_PRIOR="$PWD/motion_models/outputs/approach_terminal_v1/final.pt" bash motion_models/run_files/train_masked_flow.sh approach_ranges_v1 --config motion_models/config/approach_ranges_v1.yaml --save-final` with a fresh output directory and the [validated selection and source assets](../evaluation/experiments/approach_ranges_v1/README.md). The independent output includes the validation-selected checkpoint, final update and selection log.

The [mixed three-skill training and rollout](../evaluation/experiments/mixed_warm_v1/README.md) warm-started from masked_wave_beckon_v1. Both gestures produced measurable cycles. Approach finished at 1.961 m in the one stationary-visitor trial.

### Standing handshake candidate

From the workspace root on the provisioned Linux host, fit the three standing skills to the paired `standing_hands_v1` dataset selection. Supply the gesture checkpoint at `motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt`.

```bash
bash motion_models/run_files/train_standing_hands.sh standing_hands_v1
```

The trainer runs on CPU inside the configured SONIC image. The output contains one checkpoint holding the frozen gesture network and fitted whole-body decoder, plus training, validation and held-out test metrics. The base captures contribute the held offer and the measured retract/neutral targets. During the first two seconds of a wave-to-offer, training and offline scoring use the raised-entry teacher captures. The held-out groups are scored after validation chooses a checkpoint. [Training settings](config/standing_hands_v1.yaml) give the dataset, gesture prior and optimization budget. At inference the decoder uses the selected skill, whether the previous skill was wave, elapsed time, pelvis-relative visitor position, current and switch-time measured joints/velocities and the last reference at the switch. It publishes the existing timed, named trajectory interface.

From the workspace root on the simulation host, train the same 86/158-dimensional standing policy with the gesture-switch supplement:

```bash
bash motion_models/run_files/train_standing_hands.sh standing_gesture_switches_v2 --config motion_models/config/standing_gesture_switches_v2.yaml
```

The fit uses the frozen `masked_wave_beckon_v1` gesture prior and the grouped `standing_gesture_switches_v2` selection. See [the experiment](../evaluation/experiments/standing_gesture_switches_v2/README.md) for the transition tests.

For a 158-input standing decoder independent of visitor XY, run from the same workspace root:

```bash
bash motion_models/run_files/train_standing_hands.sh standing_visitor_mask_v3 --config motion_models/config/standing_visitor_mask_v3.yaml
```

This candidate uses the v2 selection, split, gesture prior and optimizer settings. For offer, retract and neutral, slots 156 and 157 (zero-based) are zero before normalization in fitting, validation, testing and rollout. The fitted checkpoint records the mask and selects it at load time. Older standing checkpoints retain their original XY inputs. Wave and beckon keep their 86-input gesture policy. When entering any of the three XY-masked standing skills, inference latches the measured pelvis world yaw and waist yaw. Consecutive standing commands share that heading. The previous reference yaw is expressed relative to the latched pelvis heading for the decoder. Returning to wave or beckon resumes visitor tracking through the existing handoff. [Heading-hold evaluation](../evaluation/experiments/standing_heading_hold/README.md). See the [closed-loop evaluation](../evaluation/experiments/standing_visitor_mask_v3/README.md).

From the provisioned workspace root on the host, run `bash motion_models/run_files/train_masked_flow.sh mixed_startup_v1 --prior-profile mixed_startup_v1 --config motion_models/config/mixed_startup_v1.yaml --device cpu --save-final` with a fresh output directory. The launcher verifies the mixed_warm_v1 prior listed in `motion_models/config/config.yaml`. The resulting training log includes the observed pool sizes and the seven per-batch quotas. Evaluation uses the independent step-1800 `final.pt`.

### Fit an exhibit-direction invitation

On the provisioned Linux host, start at the workspace root with the v3 checkpoint, the 28 admitted semicircle episodes, and the original v2 standing rehearsal selection installed at the paths in the training configuration.

```bash
bash motion_models/run_files/train_standing_hands.sh invite_direction_v1 --invite
```

The trainer requires 28 distinct invitation episodes by default. A configuration for a smaller collection can set `expected_episodes` to its admitted count. The trainer selects the update count on a held-out source group, refits the same v3 decoder on all 28 invitations with three-skill rehearsal, and writes `checkpoint.pt` and `training.json` under `motion_models/outputs/invite_direction_v1/`. It checks every saved field outside the standing decoder against v3. The 86-slot gesture branch stays frozen.

The invitation reuses all 158 slots. Indices 0–2 hold the invitation tag and the normalized planar exhibit direction in the **entry pelvis frame**. At inference, index 3 encodes the turn side derived from that direction (an exact rear tie turns right). The demonstrations supply the recorded turn side during fitting, including both valid choices directly behind G1. Slots 4–7 encode time since the skill switch. Slots 8–155 carry the existing measured joints, velocities, switch state and preceding reference with bounded standardized amplitudes. Slots 156–157 stay zero. The pelvis target yaw is learned relative to entry, so the step, waist and arm trajectories come from the decoder. See the [configuration](config/invite_direction_v1.yaml) and [closed-loop results](../evaluation/experiments/invite_direction_policy_v1/README.md).

### Train the fixed exhibit presentation

From the workspace root on the simulation host, provision the invitation checkpoint,
the three collections in [the training settings](config/present_exhibit_v1.yaml) and the
processed episodes named in their manifests. Use an unused output name.

```bash
bash motion_models/run_files/train_standing_hands.sh present_exhibit_v1 --present
```

The offline SONIC trainer checks 18 synchronized 50 Hz episodes against the
[cue schedule](scripts/presentation.py). It fine-tunes a copy of the 158-input decoder,
rehearsing the prior's predictions on the four older standing skills. It verifies every
original parameter after saving. Expect `checkpoint.pt` and `training.json` under
`motion_models/outputs/present_exhibit_v1/`. The standing format advances to version 4.
Only `present_exhibit` selects `present_weights`. The 86-input path stays frozen.

For this skill, slots 0–3 contain the tag, planar unit direction in the entry pelvis
frame and arm side. Slots 4–7 encode cue index, progress within the cue, overall
progress and cue duration. Slots 8–155 keep the current and entry joint states and
entry reference. Normalized state values are limited to ±6 and scaled by 0.02.
Visitor XY in slots 156–157 stays zero. The room setup places G1 between the visitor
and exhibit directions. The policy holds pelvis heading, allows waist motion during
presentation and restores the entry waist target on return. The clock holds the last cue
after 16 s. See [measured neutral handoffs](../evaluation/experiments/present_exhibit_v1/README.md).

## ARDY interactive demo

Run from the workspace root on the Linux host. The launcher is independent
of the simulation runner and uses no motion_models config. Setup needs Git,
Python 3 with venv, a C++17 toolchain, make, network access and an NVIDIA
driver supporting CUDA 11.8. It uses a private uv installation to provision
Python 3.11 and PyTorch under ~/.local/share/humanoid_motion_ws/ardy.
Set ARDY_ENV to an absolute path for a different dedicated environment
during both setup and launch.
If the default Hugging Face hub is read-only, the launcher uses
~/.cache/humanoid_motion_ws/hub under the default XDG settings. Set
HF_HUB_CACHE explicitly to select another writable model cache.

```bash
bash motion_models/run_files/setup_ardy.sh
bash motion_models/run_files/ardy_demo.sh --help
```

Obtain [Llama 3 access](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
and sign in if the host has no authorized Hugging Face session.
Choose a free GPU with room for the text encoder (about 16 GB) plus the
motion model. Replace 0 below with its index.

```bash
"${ARDY_ENV:-$HOME/.local/share/humanoid_motion_ws/ardy}/bin/hf" auth login
CUDA_VISIBLE_DEVICES=0 bash motion_models/run_files/ardy_demo.sh --no-compile
```

PyTorch is the default. Use --compile only after separately installing
upstream TensorRT dependencies on a compatible system. The upstream server
binds all interfaces on port 2333. Use a trusted network with restricted
inbound access. SSH forwarding alone does not restrict the remote listener.
On the Mac run the following with the workstation SSH alias.

```bash
ssh -N -L 2333:localhost:2333 adcspublicrobot-codex
```

Open http://localhost:2333. In Model, select ARDY-G1-RP-25FPS-Horizon52
and click Load Model. Enter "A person waves their right hand repeatedly."
in Prompt Text, click Update Text Prompt and press Space. Confirm playback
advances, switch to "A person stands still." and inspect the transition.
Use IO to export the motion and check that it reloads. Repeat with
ARDY-G1-RP-25FPS-Horizon8. This checks generated motion only. Stop the
server with Ctrl+C.

## Offline ARDY inference

From the Linux host workspace root, after the ARDY demo setup, select a free GPU
and an unused output directory. No browser or running demo is required.

```bash
CUDA_VISIBLE_DEVICES=0 bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_turn_wave_v1/experiment.yaml \
  --output motion_models/outputs/ardy_turn_wave_v1/run02
```

This uses the installed upstream package. Rerun setup if its pinned checkout
changes. The G1 25 Hz checkpoints support a fixed XY target at the origin and
a piecewise linear heading schedule in seconds and degrees (left positive).
Times start at zero. The final value holds after the final key. Intermediate
angles interpolate numerically, so use continuous unwrapped degrees.

The result is motion.npz with time_s [T], root_pose_wxyz_m [T,7] (world XYZ
in meters then unit quaternion WXYZ), joint_names [29], joint_pos_rad and
joint_vel_rad_s [T,29] in converter XML order. Velocities are finite differences.
World axes are +X forward, +Y left, +Z up. The model manifest, resolved YAML
and sampled constraints.json stay beside the motion. See the
[replay procedure](../evaluation/experiments/ardy_turn_wave_v1/README.md).

Omit `fixed_root_heading` for text-only generation with initial yaw zero.
No constraints.json is written in that case. Pass several YAML paths after
`--config` to reuse one checkpoint and reset the seed for each case. Use
distinct file stems. Each stem becomes a subdirectory of the output path.
See [the three wave cases](../evaluation/experiments/ardy_wave_controls_v1/README.md).

For [moving-visitor trials](../evaluation/experiments/ardy_dynamic_visitor_v1/README.md),
replace fixed_root_heading with visitor_xy_m, a list of [seconds, world X meters,
world Y meters] from time zero. Interpolate positions at 25 Hz and compute yaw
from the fixed origin (+X forward, +Y left). The entire path is known offline.
The sampled XY pairs are saved alongside heading_deg in constraints.json.

### Causal visitor generation

From the Linux host workspace root with the ARDY environment and cached weights,
run the [L/O comparison](../evaluation/experiments/ardy_online_visitor_v1/README.md)
or generate O alone into a fresh directory.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_online_visitor_v1/O.yaml \
  --output motion_models/outputs/ardy_online_visitor_v1/single
```

With visitor_xy_m, optional online_stride_frames commits a positive token multiple
up to the model horizon. Each update holds the current bearing constant. The
simulator samples the visitor trace and saves the reference in constraints.json.
The planner gets one observation per update. Its commands and synchronized
generation costs are in updates.json. O produces 250 poses and 21 updates.
Without the stride the original full-path inference is unchanged.

### Velocity prediction

For the same online sampling interval, set `predict_velocity: true` to
extrapolate world XY from the latest two observations. The initial window
holds the measured position. No future stop or speed change is supplied.
The default remains a constant bearing. A predicted point at the fixed root
has no bearing and raises an error.

From the Linux host workspace root with cached weights, run into a fresh path.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_velocity_visitor_v1/P.yaml \
  --output motion_models/outputs/ardy_velocity_visitor_v1/single
```

Expect 250 poses and 21 updates in updates.json. Each forecast_deg contains
52 headings from the current frame through 51 frames ahead.

With `predict_velocity: true`, optional `velocity_scale` in [0, 1] multiplies
world XY velocity before conversion to bearings. The default is 1. From the
Linux host workspace root with cached weights, run a half-speed forecast into
a fresh output directory.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/ardy_partial_velocity_v1/Q50.yaml \
  --output motion_models/outputs/ardy_partial_velocity_v1/single
```

Expect 21 updates with 52 predicted headings each. The simulated visitor
continues at the original speed regardless of this scale.

### ARDY demonstration export

On the Linux host from the workspace root, with the ARDY environment and a
saved 25 Hz Q25 folder (see [Experiment R](../evaluation/experiments/ardy_sonic_tracking_v1/README.md)):

```bash
e=evaluation/outputs/ardy_sonic_tracking_v1
~/.local/share/humanoid_motion_ws/ardy/bin/python -m motion_models.scripts.ardy_reference \
  "$e/Q25/motion.npz" "$e/reference.npz" --skill wave_greet
```

The destination must be new. The converter retains named joint order, linearly
interpolates positions and rates, and uses SLERP on world pelvis quaternions.
The last 20 ms sample holds the last pose with zero joint rates. Expect 500
rows for 10 seconds. The tracker receives orientation and joints only.
Evaluation verifies the converted reference against the original via resample().
