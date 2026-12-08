# Learning to take the first step toward a visitor

The independent mixed_startup_v1 candidate stepped forward in both simulated trials. From standing it advanced six times and ended at 1.177 m. After waving it advanced once and ended at 1.875 m. Both trials missed the 0.80–1.00 m stopping band. The mixed_warm_v1 baseline had zero forward landings in the archived runs on these schedules.

| Scenario | First forward landing after approach | Forward landings | Closest distance | Final distance | Distance during final 2 s | Worst torso error during final 2 s |
|---|---|---:|---:|---:|---|---:|
| Standing start | Left, 2.455 s, +26.3 cm | 6 | 1.096 m | 1.177 m | 1.155–1.177 m | 1.9° |
| Wave → approach → beckon | Left, 3.195 s, +12.5 cm | 1 | 1.872 m | 1.875 m | 1.875–1.886 m | 6.7° |

G1 accepted wave at 0 s, approach at 9 s and beckon at 29 s. The second trial's first forward landing occurred at 12.195 s on that clock. Measured wrists completed three wave cycles and four beckon cycles. The stationary visitor was at world XY (2, 0) m. Both runs used seed 26, one unmodified candidate checkpoint throughout, model-predicted pelvis yaw during approach and 0.2 s replanning and publication. The approach segment lasted 20 s in each trial. The two baseline end distances were 1.959 and 1.961 m. Each condition has one candidate run. The intervention changes the composition of training batches, adds previously recorded supervision and changes the learning rate and training horizon together.

[Full standing replay](standing.mp4) · [Full three-skill replay](sequence.mp4) · [Distance and pelvis displacement](distance_and_steps.png) · [Scores, events and trial IDs](results.json)

## Selection and supervision

The [Data Collection selection](../../../data_collection/data/datasets/mixed_startup_v1/dataset.json) preserves all 221 original pilot rows and their splits and adds ten verified, train-only takeover recordings from approach_terminal_v1. Its 231 rows cover 46 collections. The trainer admitted 72 gesture and 38 approach recordings for training, plus the same 27 validation recordings. All 11,329 validation windows matched the baseline validation tensors exactly. Each of the ten takeover trajectories passed the source file checks, and every supervised future knot was verified against the recorded expert targets after handoff.

Each batch of 96 drew 16 wave, 16 beckon, 16 frontal startup, 16 forward takeover, eight midrange takeover, four terminal takeover and 20 other approach windows. The 854 frontal startup windows consist of 122 measured histories at 0.36–2.8 s in approach_visitor_v1, plus 732 existing slow-history variants that retain the same future targets. This raises their share from 0.193% to 16.67%. The ten takeover recordings supply 1,055 forward, 1,033 midrange and 316 terminal windows. The existing flow and gesture losses were used. The scored weights were the prespecified final step, 1800, with a flow learning rate of 0.00005. Baseline SHA-256 is `464603a08d577192abad5eb07c6d57a527b2641e0dd263b42a79496d83f2ff6a`. Candidate SHA-256 is `15ebcff211984fdc995c7c7d69d963b498dc64f60f26b90bdbfafea4622c6358`. [Training configuration](../../../motion_models/config/mixed_startup_v1.yaml) · [Verified pools, slots and digests](../../../motion_models/experiments/mixed_startup_v1/sampling.json)

## Reproduce on the provisioned host

Use a fresh runtime and provision the original processed data plus the ten takeover collections. Set `assets` to the provisioned workspace, `takeover_assets` to the terminal experiment's Data Collection workspace and `standing` to its usual greet26-v1-front bootstrap clip. The following commands run on the host, starting in this review checkout. The trainer runs in the PyTorch image and Evaluation runs in the pinned SONIC image.

```bash
set -euo pipefail
source_root="$(git rev-parse --show-toplevel)"
report="$source_root/evaluation/experiments/mixed_startup_v1"
runtime="$(dirname "$source_root")/.worktrees/humanoid-mixed-startup-repro"
git -C "$source_root" worktree add --detach "$runtime" 3f27fd44c9af455445f5b1670ccc07dea6907eeb
cd "$runtime"
git diff fa20e716^ fa20e716 -- evaluation/scripts evaluation/tests | git apply --3way
git apply --unidiff-zero "$source_root/evaluation/experiments/mixed_warm_v1/model-heading.patch"
git apply --unidiff-zero "$source_root/motion_models/experiments/mixed_startup_v1/training.patch"
git apply --unidiff-zero "$report/footfall-recording.patch"
cp -a "$source_root/data_collection/data/datasets/mixed_startup_v1" data_collection/data/datasets/
cp "$source_root/motion_models/config/mixed_startup_v1.yaml" motion_models/config/
cp -al "$assets/data_collection/data/processed" data_collection/data/processed
for id in forward_stall_{02,05,06,07} midrange_stall_{20,26,28,29} terminal_stall_{03,04}; do
  rel="data_collection/data/processed/approach_visitor/$id"
  if [[ ! -d "$rel" ]]; then cp -al "$takeover_assets/$rel" "$rel"; fi
done
mkdir -p motion_models/outputs
MOTION_PRIOR="$assets/motion_models/outputs/mixed_warm_v1/checkpoint.pt" \
  bash motion_models/run_files/train_masked_flow.sh mixed_startup_v1 \
    --config motion_models/config/mixed_startup_v1.yaml --device cpu --save-final
export APPROACH_VENDOR="$assets/third_party/GR00T-WholeBodyControl" EVALUATION_STAND_CLIP="$standing"
bash evaluation/run_files/evaluate.sh --config "$report/stand.yaml"
bash evaluation/run_files/evaluate.sh --config "$report/sequence.yaml"
```

The launcher writes a measured 200 Hz footfall trace and the standard 50 Hz trial recording in each output directory. Scope the footfall trace to accepted approach ticks and subtract the command start time before using the project's [forward landing scorer](https://github.com/austinchao886/humanoid_social_interaction/blob/64408fc362c2f2ac968f4df99ac9a945edaa6141/evaluation/scripts/forward_landings.py). A forward landing requires at least 40 ms airborne and 3 cm toward the visitor. The 50 Hz segment scorer uses the final two seconds before the next command, including 100 samples. Neither approach segment recorded contact with the visitor. The original reference streams and all model parameters are independent of the footfall observer.
