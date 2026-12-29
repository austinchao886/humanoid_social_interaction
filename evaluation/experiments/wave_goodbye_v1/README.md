# Wave goodbye in the reception scene

`wave_goodbye` uses the existing greeting wave and remains a distinct accepted command.
Across 12 departures, G1 completed eight cycles each time. Six runs stayed within
the draft 15° heading target throughout the wave. In nine runs both wrists settled
within 3 cm of the initial neutral pose. The [draft checks](../../TEN_SKILLS_V1.md)
remain open for review.

## Results

Each row summarizes three independent MuJoCo + SONIC starts with
`standing_visitor_mask_v3`. The visitor starts at (1.25, 0) m, facing G1.
At 3.4 s G1 switches from `wait_neutral` to `wave_goodbye` and the visitor turns.
The visitor walks from 4.4 to 12.4 s and stops as G1 returns to `wait_neutral`
for the last 4.6 s. The turn case changes course at 8.4 s.

| Path | Mean absolute error | Worst error | Frames within 15° | Runs always within 15° | Wrists settled | Settle time on success |
|---|---:|---:|---:|---:|---:|---:|
| [Straight](straight.yaml) | 5.23° | 12.28° | 100% | 3/3 | 1/3 | 2.34 s |
| [Diagonal left](left.yaml) | 7.56° | 18.24° | 88.1% | 0/3 | 3/3 | 0.98–1.00 s |
| [Diagonal right](right.yaml) | 4.94° | 12.19° | 100% | 3/3 | 2/3 | 0.96–0.98 s |
| [Left then right](turn.yaml) | 6.33° | 17.60° | 93.6% | 0/3 | 3/3 | 0.94–1.10 s |

- Across all 5,400 wave ticks, mean absolute torso error was 6.01° and 95.43% of
  ticks were within 15°. Each left and changing-course trial exceeded 15° at times.
  Right wrist lift took 0.62–0.64 s. The median wave period was 0.86 s in every run.
- The right wrist missed recovery in `straight_1`, `straight_3` and `right_2`.
  Final half-second mean positions were 4.75, 5.27 and 3.52 cm from baseline respectively.
  The largest measured joint step around a return was 0.0491 rad per 20 ms.
  Torso drift from neutral entry peaked at 7.58°. Smoothness needs visual review.
- All 21 runs including controls passed the reception simulation checks. There were
  no falls, visitor or stand contacts, non-foot floor contacts or exclusion zone entries.
  Across the full 200 Hz traces the largest joint and pelvis steps were 0.0194 rad
  and 1.108 mm per 5 ms. No physical robot or continuous reception sequence was tested.

### Controls

| Schedule | Observations across three runs |
|---|---|
| [Greet only during the same change of course](greet.yaml) | Eight cycles per wave, 0.86 s median period, peak error up to 18.08°. Both wrists settled in 1.02–1.12 s. |
| [Greet to goodbye at 8.4 s](handoff.yaml) | Eight cycles across both IDs. Peak-to-peak gaps spanning the ID change were 0.86, 0.86 and 0.88 s. Both wrists settled in 0.96–1.16 s. Peak error reached 17.70°. |
| [Goodbye from startup, default gesture checkpoint](single.yaml) | `masked_wave_beckon_v1` accepted goodbye on all 850 ticks per trial. The standard 5–17 s scoring window counted 12 cycles each time. Peak error reached 17.39° over 0–17 s. No neutral segment. |

All requested and accepted IDs matched at 50 Hz. Standing captures also matched
`wave_model_active` to the wave intervals and retained the greeting's value in slot 77.
[Matched-input tests](../../../motion_models/tests/test_observations.py) compare
86-slot observations, poses and planned windows exactly. Independent simulations
can differ as measured state evolves.

### How to read the measurements

[Per-run results](results.csv) include every trial ID. Heading is the shortest
absolute difference between measured torso yaw and the bearing from measured pelvis
XY to visitor XY. Use the 50 Hz executed samples while either wave command is active,
including lift. The visitor's own yaw is independent. `visit_metrics.json` covers
the full run at 200 Hz, including neutral, so its peaks can differ.

[Standing scores](../../scripts/score_standing_hands.py) use the final 0.5 s of
the first neutral hold as a torso-frame baseline. Lift starts at the first sustained
100 ms rise of at least 5 cm. Settling starts after the last sample outside 3 cm for
either wrist and requires at least 0.3 s remaining. Blank settle times on returns
indicate a miss. Blank transition fields for `single` are inapplicable. Switch steps
are the largest absolute measured change of any joint in the scorer's window
from six 20 ms intervals before the switch through ten after it.

For `handoff`, apply [wave_scores](../../scripts/inspect_trial.py) once to
`time_s`, `right_wrist_xyz_torso_m[:, 1]` and `right_wrist_height_above_shoulder_m`
from `executed_trajectory.npz` over the joint interval [3.4, 12.4) s. Separate
per-ID windows lose the peak just before the boundary because prominence needs
samples on both sides. The peaks bracketing 8.4 s were 8.36/9.22, 8.34/9.20 and
8.34/9.22 s. The CSV uses the continuous signal for cycle counts and periods.

## Reproduce

Run from the workspace root on the [provisioned Linux host](../../README.md#before-running-a-trial).
The tested source and YAML match commit `a7c3517b7149010958c48e7ac300770baa01657f` on
`eff3fff550d04fbfe52ff3497123e7dde972978a`. The isolated runner logged a Git worktree
lookup failure because the host Git directory was outside its mount. Each command
exited zero. The host base and SHA-256 of all changed source, tests and scenarios
were checked independently. The vendor revision was `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`.

```bash
for test_case in straight left right turn greet handoff single; do
    for repeat in 1 2 3; do
        EVALUATION_GPU=0 bash evaluation/run_files/evaluate.sh \
            --config "evaluation/experiments/wave_goodbye_v1/$test_case.yaml" || exit 1
    done
done
```

| Existing checkpoint under `motion_models/outputs` | SHA-256 |
|---|---|
| `standing_visitor_mask_v3/checkpoint.pt` | `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367` |
| `masked_wave_beckon_v1/checkpoint.pt` | `15f345503c75213cd2cca09f8dc5446b896741e5e5edbd2413dfa2f6dcd6d1be` |

## Review on the GPU host

The server archive is `/home/adcs-public-robot/Documents/humanoid_experiment_evidence/wave_goodbye_v1/`.
Use `<case>_<repeat>/` from the CSV, for example `straight_1/handshake_sequence.mp4`.
Each folder contains the measured dual-view video, settings, trace, scores, log and
trajectory. For `single` use `wave_beckon.mp4` and `wrist_scores.json`.

- `goodbye_routes.mp4` shows the first take for each departure at 1× with measured
  positions, headings and wrist errors. The straight departure includes a recovery miss.
- `greet_vs_goodbye.mp4` compares `greet_1`, `turn_1` and `handoff_1` frame by frame
  at 1×, with the measured lateral right wrist position. Watch 8.4 s and 12.4 s.
- Run `sha256sum -c SHA256SUMS` in the archive. The manifest SHA-256 is
  `31bfb693dba03b34965dddc88dc26794f9a4ffb61bb9620bf9e162cf1cb99580`.
