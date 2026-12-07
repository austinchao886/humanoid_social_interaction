# Facing a stationary visitor after the 12 s handover

From the same recorded G1 stance the current Native Teacher passed 0 of 4 runs. The adjusted Teacher passed its first calibration pair and four fresh confirmation runs, two on each side. Each simulation used the fixed terminal step-1200 checkpoint, then ran the native planner for 10 s. The visitor was stationary at 0.950 m, either +30° or −30° relative to the measured torso. Distances are horizontal from the pelvis. Torso heading error is the wrapped difference between the measured visitor bearing and measured torso yaw.

| Teacher | Side | Passed | Distance across all samples (m) | Longest simultaneous hold per run (s) | Final distance per run (m) |
| --- | --- | --- | --- | --- | --- |
| Current | Left | 0/2 | 0.950–1.027 | 0.00, 0.00 | 1.009, 1.016 |
| Current | Right | 0/2 | 0.818–1.042 | 3.67, 3.55 | 0.827, 0.885 |
| Adjusted | Left | 3/3 | 0.875–0.959 | 9.555, 9.480, 9.455 | 0.881, 0.915, 0.915 |
| Adjusted | Right | 3/3 | 0.946–0.998 | 9.560, 9.570, 9.570 | 0.992, 0.983, 0.993 |

A pass requires every 200 Hz distance sample between 0.80 and 1.00 m inclusive, zero visitor contact, and a continuous interval of at least 2.0 s with absolute torso error at most 15°. The adjusted Teacher maintained alignment through the final sample on every run. In the final two seconds the worst absolute error across repeats was 5.44° on the left and 10.64° on the right. No contact was recorded in these ten baseline/adjusted runs. The smallest margin to the 1.00 m limit was about 2 mm. Only this recorded stance and these two stationary visitor placements have been measured.

The [synchronized 10 s replay](teacher_replay.mp4) shows repeat 1 for all four conditions, with current Teacher above, adjusted Teacher below, visitor left/right by column. The [distance and torso heading plot](distance_heading.png) includes every baseline and adjusted repeat. The [per-trial metrics](metrics.json) also include all intermediate calibration runs.

## Change to the Teacher

At planner handover the native planner defines heading zero using G1's pelvis orientation. The adjusted Teacher rotates world movement and facing vectors into that frame. At this near-target handoff it asks for a 0.22 m/s step toward the visitor for 0.40 s, then selects the native idle gait. It continues updating the facing direction toward the visitor with a lead of 0.32 times measured torso error, capped at 0.24 rad. The embedded native planner controls posture and foot placement. This option is scoped to the near-visitor handoff probe. Existing collection, inference and model training defaults are unchanged.

Correcting the frame alone let all four trials align for about eight seconds, but all four exceeded 1.00 m. A predictive radial correction passed 1/4. Pivoting in idle passed 0/2. A stronger 0.31 m/s settling step passed 0/2 and both trials went inside 0.80 m. A shorter 0.24 s step passed 1/2. The 0.40 s setting was frozen after one calibration pair and then passed two additional fresh starts per side. Real-time native packet timing can vary across repeated starts.

## Reproduction

On the experiment host, start from the [materialized PR 21 runtime and assets](https://github.com/austinchao886/humanoid_social_interaction/blob/93aaf30b1bdb3aa5e4291ecb4caa5ce36705dd3d/evaluation/experiments/approach_terminal_v1/README.md). Overlay this PR's `data_collection/scripts/near_visitor_teacher.py`, three `evaluation/scripts/*torso_turn_probe.py` modules and `evaluation/run_files/test_teacher_turn.sh` on that workspace. Use its SONIC vendor checkout and bootstrap stand clip via `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP`. Supply its existing final checkpoint, the original `final_static_front_1.log` and referenced trial folder `evaluation/outputs/scripted_20261207T161928356200Z`. Run at the workspace root on the host:

```bash
bundle=torso30_replay
for variant in baseline paced; do
  for side in left right; do
    for repeat in 1 2 3; do
      bash evaluation/run_files/test_teacher_turn.sh "$bundle" "$variant" "$side" "$repeat" || exit 1
    done
  done
done
```

From the same root inside the pinned SONIC Python environment with a writable output bundle:

```bash
python -m evaluation.scripts.assess_torso_turn_probe evaluation/outputs/torso30_replay
python -m evaluation.scripts.render_torso_turn_probe evaluation/outputs/torso30_replay baseline paced
```

The prefix uses the archived 200 Hz generalized poses, with generalized velocities reconstructed by MuJoCo position differencing. From 2 s onward the verifier checks the replayed step-1200 joint reference and raw yaw forecasts against the original arrays. At control tick 600 the physics state is restored once more and simulation then runs freely. The assessor checks the shared initial-state digest, native telemetry, fixed visitor placement, clock coverage, pelvis height, distance, torso error and contacts. Native controller internal timing is reconstructed on each startup.

Checkpoint SHA-256 `c06fd4209b580e5a5c53c685693da894d0b1c5059b9a757f994f7adc48cbab61`. Original dataset selection SHA-256 `d7a516543eff0767fe044ecda0da9c0bfc8f4fa724f4b66e68c53366d9013039`. No training or dataset generation was performed. The host stores raw simulation traces, calibration scripts and native logs under `evaluation/outputs/torso30_teacher_1TCwYyfX/`.
