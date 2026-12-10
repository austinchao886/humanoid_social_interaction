# Standing greeting with a demonstrated handshake

[Full 16 s measured replay at 1×](handshake_sequence.mp4) · [Aligned arrays and trial settings](synchronized_capture.zip) · [Measured results](handshake_scores.json)

From the workspace root on the provisioned simulation host:

```bash
bash evaluation/run_files/collect_with_model.sh handshake_sequence motion_models/outputs/masked_wave_beckon_v1/checkpoint.pt
```

The trial uses a fixed visitor at (0.95, 0.0) m and one uninterrupted SONIC session. The simulation starts from `evaluation/assets/standing/greet26-v1-front`. The target is an offered hand held out for the visitor. The visitor is represented by a stationary proxy. The 400-frame H.264 replay shows measured G1 poses at 25 fps over the entire 16 s live schedule.

| Time | Selected intention | Command source |
|---|---|---|
| 0–3.4 s | wait_neutral | Hold the final standing reference. The wave model accumulates live history and advances its learned gesture clock. |
| 3.4–8 s | wave_greet | masked_wave_beckon_v1 with measured G1 and visitor input |
| 8–12 s | offer_handshake | Tracked right-arm demonstration starting in the elevated reach, with the rest of the body returning to standing |
| 12–14 s | retract_hand | The same demonstration's measured lowering motion |
| 14–16 s | wait_neutral | Return to the initial standing reference |

The source clip is the frontal `sonic-approach-right-hand-ik-v1` demonstration from `handshake-rollouts.tar.gz` (archive SHA-256 `8bc7d4373f5ca20dfb72a9b871f6abc3be8f299a7541294e67730f937efcea8b`). The [fixture](right_arm_demo.csv) contains the seven measured right-arm joint positions from `next26-handshake-v3-front/greet26-v1-front/episodes/0000.npz`, rows 488–800 inclusive at 50 Hz in the named order from the episode's model metadata. It excludes locomotion. [Scenario settings](scenario.yaml) specify the source intervals and verify the fixture digest. Across each change of source, a one-second quintic blend uses the previously published reference at matching frame indices. Only the wave runs through the checkpoint, including its preparatory history. Its SHA-256 is `15f345503c75213cd2cca09f8dc5446b896741e5e5edbd2413dfa2f6dcd6d1be`.

## Measurements

The first pass used the recorded reach from near the lowered arm and started the wave model at the wave command. The second prepared the wave during the initial hold and entered the recorded reach later. Each configuration was run once, with the same checkpoint and seed 26.

| Measured quantity | First pass | Delivered replay |
|---|---:|---:|
| Wave command to sustained 5 cm wrist rise | 3.92 s | 0.62 s |
| Complete wave cycles | 3 | 3 |
| Wrist dip below its final offered height during the reach | 11.3 cm | 0.15 cm |
| Wrist advance from standing to offered pose | 21.1 cm | 21.1 cm |
| Wrist travel backward from offered pose to retracted pose | 22.8 cm | 22.8 cm |
| Visitor contact on measured control ticks | 0 | 0 |

Wrist measurements use the torso frame. Rise must persist for 100 ms. Held poses average the final half second of each phase. In the delivered replay the final wrist position was 3.5 mm from its starting hold. The right-front and side views show the four handoffs. These measurements describe this simulated sequence with one visitor pose.

Delivered trial `scripted_20261209T004039919932Z` used source `7a685a1dd6191c952ce45a50480805fa51c50e7e`. Initial trial `scripted_20261209T003741856217Z` used `69f33f476665a93ef8b4b72f9b67bb69327f88b7`. Both trials were scored with `04383ea`.

## Synchronized recording

- `synchronized.npz` contains 800 control ticks at 50 Hz. `physics_time_s` timestamps the measured input state. `observation86` holds the unnormalized masked input for the selected source. On wave ticks it exactly matches the checkpoint's observation. Demo and hold ticks encode measured robot state, visitor-relative XY and visitor velocity with the shared encoder. Unused slots contain the checkpoint mean, and the actual intention is the separate `skill` string. `wave_input_ticks` and `wave_input86` preserve all 400 inputs actually observed by the wave model, including 170 while standing.
- `reference_frame` identifies the current 50 Hz frame in SONIC's most recent publication. `target32` stores 29 joint positions followed by world pelvis roll, pitch and yaw. The original quaternion and joint velocities are also recorded. `measured32` uses the same order immediately before stepping. `response32` is measured exactly 20 ms later at `response_physics_time_s`.
- `published_windows.npz` preserves each of the 80 live look-ahead packets by publication tick, first frame, length, named joint positions, joint velocities and world pelvis quaternion (wxyz). Indexing those windows reproduces every per-tick target. `executed_trajectory.npz` includes measured simulator qpos, wrist tracks, visitor pose, skill labels and DDS LowCmd. `trial.json` records the measured sample count, checkpoint digest and settings.
