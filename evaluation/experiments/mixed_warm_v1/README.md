# Three skills from the wave and beckon checkpoint

One G1 used a single checkpoint for a 38 s MuJoCo + SONIC trial. The simulator accepted wave at 0 s, approach at 9 s and beckon at 29 s. The measured wrists completed three wave cycles and four beckon cycles in the scored intervals. During approach the distance to the stationary visitor changed from 1.963 to 1.961 m, reaching a minimum of 1.948 m. The final 100 samples covered 1.960–1.965 m with a maximum absolute torso error of 14.77°. Facing passed the 15° criterion. Distance missed the 0.80–1.00 m band.

[Full 1× replay](three_skills.mp4) · [Measured distance and facing](distance_and_facing.png) · [Scores and accepted commands](summary.json) · [Trial settings](scenario.yaml)

## Training

The prior was `masked_wave_beckon_v1` (SHA-256 `15f345503c75213cd2cca09f8dc5446b896741e5e5edbd2413dfa2f6dcd6d1be`). The selection was `approach_three_skill_pilot_v1` from the three-skill pilot, manifest SHA-256 `9b0eb009d543740b6cbb9010ea6ce33ac69725c413a2fa0252a6c03e8e880527`. All 186 original gesture manifest entries matched the original rows and splits. The trainer admitted 72 gesture and 28 approach episodes for training, plus 24 gesture and three approach episodes for validation.

The CPU trainer used seed 26 and the existing skill-balanced `approach_pilot` profile. It selected step 1400 of 1400 using the mean of the three per-skill validation joint MAEs (0.05992 rad). The candidate SHA-256 is `464603a08d577192abad5eb07c6d57a527b2641e0dd263b42a79496d83f2ff6a`. Both weight files are stored separately under `motion_models/outputs/` on the provisioned simulation host. This trial measured one stationary visitor and one sequence of externally scheduled commands.

## Reproduce on the provisioned simulation host

From a checkout containing this experiment, materialize the pinned three-skill runtime and the measured-segment scorer in a fresh worktree. The small experiment patch selects the existing direct model pelvis yaw for the approach segment. Both gestures use the pilot's original heading behavior. The pilot replans and publishes every 0.2 s. The visitor stands at world XY (2.0, 0.0) m throughout.

```bash
set -euo pipefail
source_root="$(git rev-parse --show-toplevel)"
recipe="$source_root/evaluation/experiments/mixed_warm_v1"
runtime="$(dirname "$source_root")/.worktrees/humanoid-mixed-warm-repro"
git -C "$source_root" worktree add --detach "$runtime" 3f27fd44c9af455445f5b1670ccc07dea6907eeb
cd "$runtime"
git diff fa20e716^ fa20e716 -- evaluation/scripts evaluation/tests | git apply --3way
git apply --unidiff-zero "$recipe/model-heading.patch"
```

Set `assets` to the workspace that contains the original processed episodes, gesture checkpoint and built vendor checkout. Set `standing` to its provisioned `greet26-v1-front` standing clip. From the new runtime directory on the host, run the same training entry point and evaluation launcher. The trainer requires a fresh output directory for each run.

```bash
: "${assets:?set assets to the provisioned workspace}"
: "${standing:?set standing to the standing clip directory}"
cp -al "$assets/data_collection/data/processed" data_collection/data/processed
mkdir -p motion_models/outputs
MOTION_PRIOR="$assets/motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt" \
  bash motion_models/run_files/train_masked_flow.sh mixed_warm_v1 --profile approach_pilot --device cpu
APPROACH_VENDOR="$assets/third_party/GR00T-WholeBodyControl" EVALUATION_STAND_CLIP="$standing" \
  bash evaluation/run_files/evaluate.sh --config "$recipe/scenario.yaml"
```

The launcher writes the trial and measured scores under `evaluation/outputs/`. The recorded replay has 950 frames at 25 fps. Scoring used all 1,900 samples at 50 Hz. The terminal hold ends just before the beckon command at 29 s.
