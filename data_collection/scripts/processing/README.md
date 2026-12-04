# Wave collection converter

`convert_wave_smoke.py` supports three explicitly selected collections:

| --collection | Expected input |
|---|---|
| wave_smoke_v1 (default) | two episodes: 000-continue and 000-reverse |
| wave_fast12_v1 | 30 distinct episodes, source wave_hz = 12/13.8 |
| wave_fast16_v1 | 30 distinct episodes, source wave_hz = 16/13.8 | Python 3.10+ standard library only. It does not
import a simulator, tracker or model and does not regenerate reference actions.

The two real smoke episodes were previously migrated with user approval. This
fast12/fast16 extension has only been exercised with synthetic fixtures. Tests generate
source collections in temporary directories; they never point to real source data.

## Explicit invocation (only after approving real-data conversion)

```sh
python3 -m data_collection.scripts.processing.convert_wave_smoke \
  --source PATH_TO_OLD_WAVE_SMOKE \
  --destination PATH_TO_NEW_NONEXISTENT_COLLECTION \
  --registry data_collection/data/skills.json
```

There is no implicit source/destination and no overwrite option. Source and destination
cannot overlap. The destination parent must exist. The complete output is built in
a sibling temporary directory, validated, then renamed into place. On failure the
staging directory is cleaned up and no final collection is created. Source files
are never rewritten; their hashes are checked again before committing the output.

## Output

```
collection.json
manifest.jsonl
robot.json
wave_annotations.json
episodes/ID.npz
episodes/ID.json
episodes/ID.annotations.npz
conversion_report.json
```

Every NPZ source field must have an explicit disposition. New/unknown fields stop
conversion. Core arrays use float32, with max-absolute rounding error recorded per
field and tolerance abs(error) <= 1e-6 + 1e-6*abs(original). Time remains float64.
Annotation arrays retain their original NPY payload bytes exactly. Optional source
`shoulder_height_wave_mask` is retained when present; it is not fabricated when absent.

| Original | Destination |
|---|---|
| joint_pos_rad / joint_vel_rad_s | measured_joint_pos_rad / measured_joint_vel_rad_s |
| root_pose_wxyz_m first 3 / last 4 | measured_root_position_m / measured_root_quat_wxyz |
| root_velocity first 3 / last 3 | measured_root_lin_vel_m_s (world) / measured_root_ang_vel_rad_s (pelvis) |
| left/right_wrist_xyz_torso_m | wrist_position_m, left then right, torso frame |
| elbows_xyz_torso_m | elbow_position_m, left then right, torso frame |
| visitor_xy_world_m / visitor_velocity_world_m_s | visitor_position_xy_m / visitor_velocity_xy_m_s, [T,1,2], world XY |
| visitor_yaw_world_rad | visitor_yaw_rad, [T,1], world yaw |
| foot_contact | foot_contact + foot_names [left,right] |
| time_s | subtract first timestamp, retain original offset in provenance |
| nominal_fps | timing.nominal_hz |
| intent_id | skill_schedule using canonical wave_greet; no legacy aliases in new metadata |
| remaining supported arrays | byte-preserved annotations NPZ, defined by wave_annotations.json |
| per-episode JSON | normalized source metadata retained under provenance; quality also exposed at top level |

Input pose is the pelvis free-joint body origin, not the center of mass. Quaternion
is wxyz, pelvis orientation in world. Input angular velocity is pelvis-local; linear
velocity is world-frame. The converter does not rotate velocities into a common
frame or normalize input quaternions to hide errors. Output root quaternion must
pass the validator. Visitor IDs are explicitly episode-local actor indices, not
invented persistent human identities. No Z coordinate is added.

Actual physics timestamps may be nonuniform. Their differences are preserved;
`timing.sampling_mode=measured_timestamps` explicitly distinguishes this from uniform
sampling. Nominal 50Hz is not a uniform-grid certificate. Training consumers needing
uniform sampling must request a separately documented resampling step. Skill schedule
ends at final normalized timestamp plus one nominal interval. Original capture clock
is recoverable by adding the recorded offset.

Both episodes keep source group visitor-0; grouping policy makes only a within-source
claim. It does not certify independence from other collections or pick train/val/test.
Source historical split settings remain provenance, not an active Dataset split.

Output collection record_type is measured. No reference or control-command array is
invented. Extra field frame/unit/axis meanings are defined in the annotation schema,
which is copied into output and hash-pinned from episode metadata. The validator
checks annotation schema identity, hash, field whitelist, shapes, dtypes, finite
values and payload hashes. This extends the not-yet-admitted v1 draft; no existing
migrated collections have been relabeled as complying.

Run fixture-only tests:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s data_collection/tests -v
```

## Fast12/fast16 behavior (converter 1.1.0)

Select the collection explicitly using `--collection wave_fast12_v1` or
`--collection wave_fast16_v1`. No default fast source or destination is configured.
A destination may not already exist. Identity, shape, dtype, hash, group and timing
checks run before output is committed. Original episode IDs and collection IDs are
preserved. `fork-*` group IDs must match scene branch_group/group_index; a group must
have one scene seed and one source split. Matching group seeds/indexes across fast12
and fast16 must stay in the same split when building a Dataset. This converter does
not construct or certify a cross-collection Dataset split.

Fast input lacks left wrist, elbows, hand-up and hand-forward projections. These
fields are not synthesized. No bilateral `wrist_position_m` or `elbow_position_m`
core array is emitted. Existing right_wrist_xyz_torso_m is kept byte-for-byte in
annotations. The separate wave_fast_annotations.json profile defines it; that profile
omits unrecorded hand projections. The previous smoke annotation profile is unchanged
so previously migrated smoke episodes remain valid. The core Contract v1 is unchanged.
Unknown source arrays still stop conversion rather than being dropped.

Output retains raw source scene seeds, source group/split provenance, frequency,
quality, and per-field coverage/error reports. No fast real-data conversion is part
of implementation or test execution; it requires separate user authorization.

## Full historical migration completed

The authorized full migration has now admitted all 14 historical collections (765
episodes) using convert_collection.py; previously migrated smoke was retained.
Use docs/migration reports for exact results. General converter selects only audited
source_<collection>_annotations.json profiles and rejects unknown source fields.
Multi-skill schedules are converted from actual applied times and per-frame labels.
Recovery preserves pre-step observations, applied SONIC references and post-step
execution separately. Unresolved grouping is explicit null, not guessed.

Raw sources and intermediate reference assets are copied with SHA256 verification.
Dataset selections are rebuilt with new hashes; source split assignments are retained,
while unresolved groups block training admission. Original producer tools are archived,
not installed as active v1 exporters. The full migration command preserves old files
and reports the verified source inventory. New capture/runtime integration is separate.
