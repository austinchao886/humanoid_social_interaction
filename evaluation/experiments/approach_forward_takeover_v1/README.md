# Forward steps after a Native Teacher intervention

G1 took three consecutive forward steps on two of four autonomous runs with the validation-selected checkpoint. It took two on every run with the fixed-horizon checkpoint. All eight runs stopped outside the 0.80–1.00 m target band. Four new teacher interventions reached and held the band. The parent candidate and original project baseline are preserved.

| Model | Consecutive forward steps per run | Final distance per run (m) | Facing P95 per run (degrees) |
| --- | --- | --- | --- |
| Parent, archived PR #18 trials | 2, 1 | 1.804, 1.923 | 29.3, 16.2 |
| Fine-tuned, validation-selected step 400 | 0, 3, 3, 1 | 1.987, 1.474, 1.451, 1.790 | 7.5, 14.5, 12.4, 19.7 |
| Fine-tuned, fixed horizon step 1200 | 2, 2, 2, 2 | 1.547, 1.621, 1.457, 1.754 | 20.9, 7.7, 8.0, 8.7 |

All trials use a stationary visitor starting 2 m directly ahead, the same scene, 86-dimensional observation, learned pelvis yaw, 0.4 s decisions and 0.2 s reference publications. The learner and expert share a continuous MuJoCo simulation during capture. Autonomous evaluation starts each run independently and never enables the teacher. The receiver kept 40 cached suffixes and recorded zero skill-phase heading resets on every scored rollout. The closest separation across autonomous candidates was 1.372 m. All eight ran the full 16 seconds without contact. These trials cover one frontal geometry; independent native startup produces different measured trajectories. The two additional runs of each checkpoint were added after the initial pair to check repeatability.

[Measured distance and facing curves for all runs](distance_facing.png) · [Teacher takeover and autonomous replay](teacher_and_autonomous.mp4) · [All landings, times, checks and checkpoint hashes](summary.json)

The left replay panel shows the first admitted demonstration and marks control ownership at the first confirmed native planner packet. The right panel shows validation-selected autonomous run 2, one of the two runs that took three steps. Its landings were at 1.90, 2.93 and 4.43 s. Final separation was 1.474 m. Validation-selected run 1 produced zero qualifying forward steps.

## Capture and training

Data Collection monitors the actual pelvis–visitor distance for the learner from [the forward-fit experiment](https://github.com/austinchao886/humanoid_social_interaction/blob/bea1d65e5c11535b2c1451429e2f79a13090bc36/evaluation/experiments/approach_forward_v1/README.md). Transfer is armed only after at least 5 cm of net approach and a 0.32 s trailing closing speed of at least 0.06 m/s. The planner takes over when that speed falls to 0.035 m/s or below while at least 5 cm of net travel remains and the gap exceeds 1.25 m. These thresholds apply during demonstration capture.

| Capture | Net learner travel at request (m) | First confirmed teacher packet (s) | Final distance (m) | Expert training windows |
| --- | ---: | ---: | ---: | ---: |
| 02 | 0.057 | 1.225 | 0.879 | 291 |
| 05 | 0.090 | 1.340 | 0.893 | 260 |
| 06 | 0.092 | 1.640 | 0.916 | 268 |
| 07 | 0.247 | 3.155 | 0.947 | 236 |

Four of seven independent capture attempts met the trigger. Three did not advance and slow as specified and yielded no admitted episode. Each admitted teacher advanced at least 10 cm in 1.5 s, and held the distance band for the final two seconds with drift ≤5 cm, smoothed-speed P95 ≤0.06 m/s and zero visitor contacts. Data Collection paired native commands with uniquely matched measured joints, timestamps and real learner history before transfer. An independent reconstruction checked the 86 inputs and 32 joint/pelvis targets against the synchronous packet capture, as well as source hashes, native modes and split membership. [Admission evidence](admission.json)

The selection adds 1,055 overlapping expert windows from these four recordings to the previous four training episodes. Two distinct route groups from the previous selection supply validation. All four intervention recordings share a training group. Every supervised knot is at or after the first confirmed planner frame. For each new trajectory the training interval ends 2.5 s after first arrival in band. The full measured recordings through settling remain archived. The parent configuration's train-only slower-history augmentation still applies to its original frontal demonstration. The two snapshots come from one training run with 3,374 training windows, 781 validation windows in the loader, seed 26, batch size 96, learning rate 0.00005 and 1,200 updates. The trainer selects the step-400 snapshot by held-out joint prediction error. These candidates have only been evaluated for `approach_visitor`. [Training configuration](../../../motion_models/config/forward_takeover.yaml) · [Selection manifest](../../../data_collection/data/datasets/approach_forward_takeover_v1/manifest.jsonl)

## Assessment

The step counter reconstructs floor contacts by running forward kinematics and contact detection on the recorded 200 Hz poses. A forward landing requires a supported liftoff, at least 40 ms airborne and at least 3 cm of foot placement advance along the initial approach direction. A continuous sequence alternates feet within two seconds. A non-forward landing after qualifying airborne time ends the sequence. The same definition applies to captures and candidates. A sequence of two or three measures actual footfalls separately from the distance that the robot covers. The daily pilot scores distance occupancy and torso-to-visitor facing from 7 s onward; the facing threshold is P95 ≤15°. The overall goal requires three steps, the pilot checks and a settled final two seconds within 0.80–1.00 m.

## Reproduction

Materialize the pinned PR #18 runtime, vendor executable and standing clip using the upstream recipe above. This PR's data verifier, test, evaluation scripts, selection and training config are in the workspace source, together with the collector change from the original [collection.patch](https://github.com/austinchao886/humanoid_social_interaction/blob/64408fc/evaluation/experiments/approach_forward_takeover_v1/collection.patch). Provision the four recorded collection and raw directories listed in the admission evidence, and their six upstream source collections. Candidate weights and large recordings are stored in the module-owned output directories on the experiment host.

For a new capture, run these commands from the Linux workspace root with the PR #18 vendor and standing clip environment. Each capture uses a fresh raw directory. Use its printed ID and a fresh collection name for conversion.

```bash
parent=motion_models/outputs/approach_forward_slow_start/checkpoint.pt
bash data_collection/run_files/collect_approach.sh forward_stall "$parent"
bash data_collection/run_files/finish_approach.sh "$run_id" "$collection_id"
```

To verify an archived admission, run the following from the runtime root in the pinned SONIC Python environment.

```bash
python -m data_collection.scripts.verify_forward_intervention \
  data_collection/data/processed/approach_visitor/forward_stall_02 motion_models/outputs/approach_forward_slow_start/checkpoint.pt
python -m data_collection.scripts.validation.validate_selection data_collection/data/datasets/approach_forward_takeover_v1 --for-training
```

To reproduce the fit on the exact archived selection, use a runtime with a fresh output directory. Run on the host:

```bash
models=motion_models/outputs
MOTION_PRIOR="$PWD/$models/approach_forward_slow_start/checkpoint.pt" bash motion_models/run_files/train_masked_flow.sh \
  approach_forward_takeover_v1 --config motion_models/config/forward_takeover.yaml --save-final
out=evaluation/outputs/approach_forward_takeover_replay
for variant in selected final; do
  file=checkpoint.pt
  if [ "$variant" = final ]; then file=final.pt; fi
  for part in "$variant" "${variant}_confirm"; do
    for repeat in 1 2; do
      python3 -B -m evaluation.scripts.run_forward_fit "$out" "$part" "$models/approach_forward_takeover_v1/$file" "$repeat" || exit 1
    done
  done
done
```

Copy this report's `admission.json` into the replay bundle. From the pinned SONIC environment run `python -m evaluation.scripts.assess_forward_takeover evaluation/outputs/approach_forward_takeover_replay evaluation/outputs/approach_forward_v1` with the archived parent trials available under the parent bundle's outputs directory. The assessor reconstructs landings, scores the raw physics trajectories, checks the native packets, and writes per-run metrics, a combined CSV plus the figure. To render aligned footage, supply the resulting summary, one raw capture directory, one scripted trial directory, and a fresh MP4 path to `python -m evaluation.scripts.render_forward_takeover`.

The experiment host archive is `evaluation/outputs/approach_forward_takeover_v1/`. Each trial ID in the results links its native log, physics trace and replay under `evaluation/outputs/`. The two new checkpoint files live in `motion_models/outputs/approach_forward_takeover_v1/`. Their parent SHA-256 is `c2cead8399e4deb49315b640572b898d3f3e81e25d14d741a2642f2bd51f5b4c`. The original reference checkpoint retains SHA-256 `a42772ca48c22d7ed1ed364a282757390573f918d30d261b29a0a2bd93e6791d`. Verification covered 42 Data Collection, 4 Motion Model and 20 Evaluation tests.
