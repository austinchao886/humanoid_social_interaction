# Data Collection migration result

Destination: `/home/adcs-public-robot/Documents/humanoid_motion_ws/data_collection`

- 14 collections, 765 episodes now pass Dataset Contract v1 storage validation.
- 579 measured episodes; 186 paired recovery episodes. The prior 2-episode smoke collection was preserved and revalidated.
- 640 raw files copied byte-for-byte, including unlabeled material. Intermediate reference libraries retained as resources.
- 3 Dataset selections rebuilt with new file hashes and existing split assignments.
- wave_greet_v1 is blocked from training: 60 initial episodes have unresolved grouping.
- Other two selections passed reference and split checks; model requirements remain separate.
- 12,776 annotation members checked against exact original bytes; canonical per-frame skill labels checked separately by conversion/validation.
- All 4,038 original files retain their original hashes and file set.
- 62 synthetic tests pass. No generation, simulation, real-robot control or training was started.

## Collections

| Collection | Episodes | Type | Unresolved groups |
|---|---:|---|---:|
| beckon_bilateral_v1 | 30 | measured | 0 |
| beckon_smoke_v1 | 1 | measured | 0 |
| beckon_to_wave_v1 | 18 | measured | 0 |
| turn_steps_teacher_v1 | 94 | measured | 0 |
| wave_beckon_handoff_smoke_v1 | 1 | measured | 0 |
| wave_greet_beckon_recovery_v2 | 186 | paired | 0 |
| wave_to_beckon_v1 | 18 | measured | 0 |
| wave_fast12_v1 | 30 | measured | 0 |
| wave_fast16_v1 | 30 | measured | 0 |
| wave_initial_v1 | 60 | measured | 60 |
| wave_lift_v1 | 25 | measured | 0 |
| wave_routes_v1 | 240 | measured | 0 |
| wave_smoke_v1 | 2 | measured | 0 |
| wave_wide_v1 | 30 | measured | 0 |

## Code and workflow boundary

New conversion, contract validation and Dataset selection validation tools are active.
Original collection/generation/PICO/preview scripts and their docs are preserved in
`docs/migration/original_tooling.tar.gz` (1,438 archive entries). They have **not** been
ported into active v1 producers: they depend on the old Kimodo/SONIC runtime and old
exporters. This migration completes the data transfer and source preservation; it
does not claim runtime integration of those workflows. Keep using the original
workspace for workflows not yet integrated. Future captures must be converted and
validated before admission into the new processed directory.

Recovery core measured state is pre-step observation; reference is the same decision
index. Post-step execution and physics time remain separate annotations. No reference,
visitor height, missing limb measurements or group IDs were fabricated.

Reports: `docs/migration/migration_report.json`, `verification_report.json`, and
`source_inventory.json` in the destination module.
