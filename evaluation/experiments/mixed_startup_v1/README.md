# First forward step in the three-skill policy

The mixed_startup_v1 candidate starts from mixed_warm_v1 and uses the same weights for all three intentions. The experiment tests a stationary visitor at world XY (2.0, 0.0) m with G1 starting from the workspace standing clip. Each approach lasts 20 s. In the switched trial wave starts at 0 s, approach at 9 s and beckon at 29 s. Inference, replanning and publication use the same settings in both trials (seed 26, new reference every 0.2 s, model-predicted pelvis yaw during approach).

| Start | First landing after approach command | Forward landings | Final distance | Worst torso error in final 2 s | Visitor contact samples |
|---|---|---:|---:|---:|---:|
| Standing | Left, 2.510 s, 25.9 cm | 7 | 1.201 m | 14.1° | 0 |
| Wave → approach → beckon | Left, 2.800 s, 17.1 cm | 1 | 1.910 m | 13.1° | 0 |

Both trials use measured 200 Hz poses to detect at least 40 ms airborne and at least 3 cm of forward travel by the landing foot. The forward distance in this table measures the landing foot's travel since its last support. Stopping distance uses the final measured pelvis-to-visitor distance before the next command or end of trial. The terminal gate requires every sample of the final 2 s in 0.80–1.00 m with torso error at most 15°. Both trials met the facing threshold and missed the distance band. Measured wrists completed three wave cycles and four beckon cycles in the switched trial.

[Standing replay](standing.mp4) · [Full three-skill replay](sequence.mp4) · [Measured distance, pelvis advance, facing and touchdown times](distance_and_steps.png) · [Standing scores](standing_scores.json) · [Three-skill scores](sequence_scores.json)

## Repeats and limitations

The two replays above use source `e10e2428d4d2ddf85c7e79ebb59331e867064e77` on main `747570a`. The trial IDs are `scripted_20261208T234843248569Z` and `scripted_20261208T235004053812Z`. An earlier pass through the source entry points (`84694b6`, before bringing in the merged collection refactor) recorded one left forward landing in each condition and ended at 1.871 m from standing and 1.855 m after waving. Those trial IDs were `scripted_20261208T234531953070Z` and `scripted_20261208T234652726387Z`. The archived mixed_warm_v1 runs recorded zero forward landings and ended at 1.959 m and 1.961 m on these schedules. A fixed training seed reproduced the checkpoint byte for byte. Repeating the simulator did not reproduce each footfall. Results apply to this starting pose and stationary visitor.

## Training and data

[Selection and split](../../../data_collection/data/datasets/mixed_startup_v1/dataset.json) · [Training settings](../../../motion_models/config/mixed_startup_v1.yaml) · [Pool sizes, quotas and checkpoint digests](../../../motion_models/experiments/mixed_startup_v1/sampling.json)

The selection retains the 221 pilot manifest rows and adds ten previously recorded, train-only Teacher takeovers. The selection validator passed all 231 rows from 46 collections. Training admitted 110 recordings and used 27 for validation. All 11,329 validation histories, targets and conditions matched the pilot validation tensors. The trainer samples 16 wave, 16 beckon, 20 general approach, 16 slow-start, 16 forward takeover, eight midrange takeover and four terminal takeover windows per batch. The 854 slow-start windows comprise 122 measured anchors and 732 augmented histories with the same targets. The flow and gesture loss coefficients are unchanged. Flow learning rate is 0.00005. The prespecified candidate is the final step, 1800. The training recipe changes several factors together.

## Run from the provisioned workspace root

Run on the simulation host. Training reads the checksum-verified mixed_warm_v1 prior from `motion_models/config/config.yaml` and requires a fresh output directory. With the candidate already installed, start at Evaluation. The default standing clip is `evaluation/assets/standing/greet26-v1-front`.

```bash
python3 -m data_collection.scripts.validation.validate_selection data_collection/data/datasets/mixed_startup_v1 --for-training
bash motion_models/run_files/train_masked_flow.sh mixed_startup_v1 --prior-profile mixed_startup_v1 --config motion_models/config/mixed_startup_v1.yaml --device cpu --save-final
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/mixed_startup_v1/stand.yaml
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/mixed_startup_v1/sequence.yaml
```

Each Evaluation command prints a fresh trial directory containing the H.264 replay, measured 200 Hz footfall trace, 50 Hz executed trajectory and segment scores. In the SONIC environment, pass the two printed directories to `python -m evaluation.scripts.plot_startup_trials STANDING_TRIAL SWITCHED_TRIAL distance_and_steps.png` to regenerate the comparison.
