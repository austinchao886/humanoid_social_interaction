# Exhibit-centered semicircle invitation collection

28 admitted seven-second MuJoCo + SONIC demonstrations from 4 original turn groups. Each measured episode includes the G1 state before a control tick and the reference frame delivered for the same tick. Each trial ran through the public Evaluation launcher. The collection contains no model fit or checkpoint.

[Coverage diagram](coverage.png) · [Measured motion across the arc](semicircle_invitations.mp4) · [All completed trial scores](review.json) · [Collection manifest](collection_manifest.jsonl).

## Geometry

The exhibit is the origin in the published world frame, at height 0.89 m. Nominal G1 starts lie on the radius 1.16 m semicircle from −90° to +90° in steps of 15°. Position angle is measured from world +X toward +Y. G1 initially faces +X and a stationary visitor 0.90 m ahead, facing it. A start at zero places the exhibit directly behind G1. That start has explicit left and right turn labels. Positions on opposite sides of the semicircle use opposite turns. Each target torso rotation is half the entry-to-exhibit bearing, or 45° to 90°.

Each simulation uses a translated local origin at the nominal G1 start. Packaging applies the inverse translation to both measured pelvis and visitor coordinates. Quaternions and velocities use the same axes throughout. Episode provenance records the nominal station, target turn, turn side and actual exhibit coordinates. After initialization the measured pelvis can differ from the nominal station.

## Measured results

| Absolute station angle | Target torso turn | Left turn, measured range | Left clips | Right turn, measured range | Right clips |
|---:|---:|---:|---:|---:|---:|
| 0° | 90° | 89.4–90.3° | 2 | 88.2–89.5° | 2 |
| 15° | 82.5° | 85.4–85.8° | 2 | 84.2–87.0° | 2 |
| 30° | 75° | 77.8–78.0° | 2 | 73.4–78.5° | 2 |
| 45° | 67.5° | 68.3–69.1° | 2 | 69.6–71.4° | 2 |
| 60° | 60° | 56.3–57.1° | 2 | 59.5–63.5° | 2 |
| 75° | 52.5° | 51.9–53.8° | 2 | 50.5–51.2° | 2 |
| 90° | 45° | 47.1–47.9° | 2 | 46.5–47.6° | 2 |

45 completed physics trials were scored. 13 failed one or more gates. Passing repeats of the same case ID were counted once, in acquisition order. Start-up failures have no motion and are excluded from the physics counts. The measured mean entry positions deviated from the nominal radius by at most 3.2 cm and from the station angle by at most 1.5°. The manifest includes independent source groups; mirrored or retargeted references from the same source stay in one group.

A capture must have 1,400 physics samples, zero visitor contacts, pelvis height at least 0.65 m and the correct signed torso turn within 5°. The exhibit arm must have at least 150° elbow opening and point its forearm within 15° of the exhibit. The other elbow must be at most 120° open and its forearm within 45°. The rear foot must have one airborne interval of at least 40 ms and finish at least 5 cm behind its entry position. The pivot ankle may travel at most 8 cm horizontally and must contact the ground at least 98% of the time. Both feet must remain in contact and torso yaw span at most 2° during the final 0.5 s.

## Source and limitations

The input is a 92-frame window of a measured turn step. The primary source was episode 0-row-0075 (fork-07), with additional windows from 0-row-0052 (fork-03), 0-row-0087 (fork-45) and 0-row-0081 (fork-23). The arm pose is authored by inverse kinematics. The first intermediate-angle trials showed an inverse-kinematics branch change at some source poses and under-rotation during tracking. The adjusted commands and original results are identifiable by the SHA-256 digest and per-trial settings. Unstable recovery steps failed the gait gates.

This sweep covers one exhibit radius and height with a settled visitor-facing start. It does not test live handoff from walking, visitor motion, policy performance at unseen angles or automatic turn-direction selection at the center. A future consumer can compute exhibit-relative bearings from the stored root pose and exhibit origin, and use the explicit side at the ambiguous center. No dataset split has been assigned. Fresh reference generation reproduced the SHA-256 of all 28 admitted references. All 41 Evaluation and 54 Data Collection tests passed, and both original side and rear references reproduced every array on the left and the right. The published collection passed its [independent contract validation](collection_validation.json) with 28 episodes and 9,800 aligned frames.

## Reproduction

Implementation revision `cbb5553`. From the workspace root in the pinned SONIC Python environment with the source collection and vendor assets mounted, prepare the review settings. The [recipe](recipe.json) includes the final settings used for each selected case. The report preserves previous attempts.

```bash
python -m evaluation.scripts.invite_semicircle
```

From the provisioned Linux simulation host workspace root, collect both directions. Each call uses an isolated free-floating G1 simulation.

```bash
bash evaluation/run_files/collect_invite_semicircle.sh evaluation/outputs/invite_semicircle_v1 right
bash evaluation/run_files/collect_invite_semicircle.sh evaluation/outputs/invite_semicircle_v1 left
```

From the workspace root, audit all complete trials and package accepted synchronized captures into a fresh destination. The plot command uses Matplotlib. The package command checks the Dataset Contract v1 schema and every episode file.

```bash
python -m evaluation.scripts.score_invite_semicircle --report evaluation/outputs/invite_semicircle_review.json
python -m evaluation.scripts.plot_invite_semicircle evaluation/outputs/invite_semicircle_review.json evaluation/outputs/invite_semicircle.png
python -m data_collection.scripts.package_invite_semicircle evaluation/outputs/invite_semicircle_review.json evaluation/outputs data_collection/data/processed/invite_to_exhibit/invite_semicircle_v1
```
