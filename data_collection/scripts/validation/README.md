# Dataset Contract v1

Contract: `contracts/dataset/1.0.0/contract.json`. Python 3.10+, standard library only.
The metadata schemas use the documented JSON Schema subset implemented here: type,
required, properties, additionalProperties, items, minItems, minLength, pattern,
enum, exclusiveMinimum and date-time. This tool is not a general JSON Schema engine.

Run from the workspace root:

```sh
python3 -m data_collection.scripts.validation.validate_dataset --registry data_collection/data/skills.json validate PATH_TO_COLLECTION
python3 -m data_collection.scripts.validation.validate_dataset --registry data_collection/data/skills.json validate PATH_TO_COLLECTION --for-training
python3 -m data_collection.scripts.validation.validate_dataset --registry data_collection/data/skills.json audit PATH_TO_OLD_DATA_COLLECTION > /tmp/dataset-audit.json
python3 -m unittest discover -s data_collection/tests -v
```

All commands read source data only. JSON reports go to stdout. Validation exits 1 on
failure; inventory success does not mean source collections conform. The tool never
writes validation status into episodes, migrates files, converts arrays or infers labels.
The caller may capture a successful report with timestamp and hash as admission evidence.
`validation.status=pending` permits first validation; a stale `passed` claim never bypasses checks.

## Data layout

A collection has `collection.json`, `manifest.jsonl`, a referenced robot-spec JSON,
and `episodes/ID.npz` + `episodes/ID.json`. Manifest paths and robot-spec paths are
relative to the collection root and must remain inside it. Contract and registry
are supplied explicitly, verified against collection ID/version/SHA256, and inherited
by every episode. Existing collections and dataset selections identify the published 1.0.0 contract by version and SHA256. It represents visitor position and velocity in 2D. Publish revised rules as a new contract version so earlier collections remain verifiable.
SHA256 always refers to exact file bytes, not reserialized JSON.

The robot spec contains `robot_model`, ordered unique `joint_names`, and optionally
`description_sha256`. Skill IDs must exist in the registry. There is no legacy alias
support. Multi-skill episodes declare registered skills on a continuous skill schedule,
covering [0, last time + nominal dt); `multi_skill` is a storage category, not a skill ID.

Arrays are C-order numeric NPY arrays in NPZ, no objects or pickle. Time is float64
seconds; motion/state arrays float32; masks bool; identifiers Unicode arrays. Shapes,
units, optional dependencies and required arrays are in the contract. Variable episode
lengths are supported, at least two frames. For `timing.sampling_mode=uniform` (the default), intervals must agree with declared
nominal Hz within 5% or 1 microsecond, whichever is larger. `measured_timestamps`
preserves actual monotonic physical timestamps, with nominal Hz only descriptive;
consumers requiring a uniform grid must reject or explicitly resample this mode.
Async multi-stream input must be explicitly aligned before this v1 representation. No fixed 50 Hz or 29-joint assumption is imposed.

`measured` requires measured joint positions; `reference` requires reference joint
positions; `paired` requires both plus recorded alignment evidence. The latter asserts
reference at time t paired with measured state at time t, not pre/post-step equality.
Evidence is checked for presence; its physical truth must be reviewed from acquisition
provenance. Controller commands are not reference joint positions and have no field in
v1. To store command logs, publish a typed extension/new contract rather than relabel them.

World/body coordinates are not guessed: each spatial array needs a `frames` entry
with `frame_id` and `axes` describing handedness/axis conventions. Root quaternions
are wxyz, root orientation in the declared frame, norm tolerance 0.02. Left/right
order for wrist/elbow arrays is fixed. Optional visitor arrays use a stable visitor-ID
axis [T,N,...]. Visitor position and linear velocity are planar world XY arrays
[T,N,2], named visitor_position_xy_m and visitor_velocity_xy_m_s. Yaw is
visitor_yaw_rad [T,N], measured about world +Z from +X toward +Y. No visitor Z
coordinate is stored or fabricated. Robot root position remains 3D.
Optional root, visitor and contact fields are not prerequisites for generic storage,
but a training/tracker consumer must declare any additional requirements separately.

Optional float arrays may use NaN only with an element-wise `FIELD_valid` mask false
at missing entries. Infinity is forbidden. Required core arrays must be fully valid.
Unknown arrays/metadata fields are rejected. Quality indicators can be stored in
`quality`; unsupported numeric arrays require a new contract definition, not silent drop.

Unresolved grouping uses `group_id: null`. Storage validation may pass with a warning;
`--for-training` rejects it. `grouping_policy` must explain the relation being kept
together. Actual cross-split group leakage is a future Dataset-selection validation
concern; this collection validator does not certify splits or model suitability.

## Legacy audit limitations

Audit inspects every processed manifest episode, records NPZ schemas, file hashes,
finite numeric data, monotonic time, missing skill/group labels, and paired array
presence. A conversion candidate is not a v1 pass and not a quality pass. No assertions
are made that the old root/reference fields have the new semantics. Raw sources do
not conform to the processed-episode contract; they remain provenance inputs.

## Optional annotations

Episode metadata may reference an annotations NPZ and a schema via `annotations`: path,
sha256, schema_path, schema_sha256. Paths are collection-relative and contained;
payload and schema hashes are checked. The shipped smoke/fast profiles and audited source_*_annotations.json profiles
are recognized by exact content hash. The smoke profile remains unchanged. Exact allowed fields, shapes, dtypes, frames and units are
versioned in that profile; unknown/missing required fields fail validation. Row-wise
annotations align with core time_s. Static fields are explicitly shaped. The optional
shoulder-height mask is not required for wave_smoke. Real datasets have not been converted.
