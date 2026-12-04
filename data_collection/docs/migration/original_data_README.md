# Wave/beckon data

Skill vocabulary: skills.json. Exact Action Names are annotations for future text conditioning.

- raw/: original sources. All PICO recordings are preserved.
- processed/wave_greet/: individual greeting-wave collections.
- processed/beckon/: individual beckon collections.
- processed/multi_skill/: transitions, supporting turns and paired recovery collections.
- datasets/: selection manifests only, referencing processed episodes.

Dataset selections (do not sum these as independent unique sources):
- wave_greet_v1: 300 episodes, 240 train / 30 val / 30 test.
- wave_greet_beckon_v1: 96 episodes, 72 train / 24 val.
- wave_greet_beckon_recovery_v2: 186 episodes, 144 train / 42 val.
  G1 selects 96 normal episodes; G2 includes all 186 normal/recovery episodes.

Raw/trajectory arrays retain original bytes; legacy intent IDs are preserved for existing readers.
Regenerate prepared caches before new training. See ../docs/data-lifecycle.md and
../docs/data-layout-migration-20261130.json for rules and verification.
