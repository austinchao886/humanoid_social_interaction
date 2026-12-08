# First steps after native teacher interventions

The fixed-horizon checkpoint passed the first-step check on both retreat repeats and one of two right-yield repeats. Left yielding passed zero of two. All six fixed-horizon trials missed the full-route gates. The validation-selected checkpoint passed one full right-yield trial and missed all three early-step checks.

## Acquisition and training

The 2,400-step checkpoint from the three-demonstration fit controlled the simulated G1 from its usual streaming warmup. The reactive teacher observed each state and requested a transfer after at least 0.20 s of retreat or lateral demand with less than 0.035 m of progress. Robot, visitor and simulation clocks continued through native mode switching. Packet motion names confirmed each transfer. Three repetitions per route produced nine accepted paired corrections. All nine passed training-mode Dataset Contract validation and had zero visitor contacts through the end of the retained segment.

The delay from request to the first confirmed planner target ranged from 30 to 105 ms. Across 5-ms physics substeps surrounding each switch, the largest pelvis translation was 0.14 mm. Each package includes 0.60 s of pre-request context and 2.60 s of confirmed expert targets. All 679 training windows have planner targets at all 12 future knots. The nine correction clips alone supplied gradient updates. Three earlier family-f validation episodes supplied the selection score. The approach mask, 7 × 86 inputs and SONIC streaming interface match the prior fit.

Fine-tuning used seed 26, stride 1, batch size 96, flow learning rate 0.00006 and 2,400 updates. The default validation procedure selected step 100. A fixed 2,400-step checkpoint was retained to compare with the prior experiment at the planned update budget. Both experiment checkpoints advertise approach only.

## Independent MuJoCo tests

Every evaluation used model-generated references for the whole route. Retreat scoring begins at visitor movement (2.50 s); lateral scoring begins at visitor acceleration (4.50 s). Windows end one second after the previously measured demonstration response at 3.80, 6.12 and 6.60 s respectively. Passing requires all four conditions: no more than 0.10 m initial hold drift, no visitor contact through the window, at least 0.05 m backward or 0.10 m lateral pelvis travel, and a foot that lands at least 0.03 m in the intended direction after at least 40 ms airborne. Foot placement uses floor contacts reconstructed from the measured MuJoCo poses. The prior model scored 0/3; the original demonstrations scored 3/3. The full-route gates use their existing thresholds.

| Route | Checkpoint / repeat | First step | Pelvis (cm) | Directed landing (cm) | Closest gap (m) | Final gap (m) | Full route |
|---|---|---|---:|---:|---:|---:|---|
| retreat_stop | 2,400 / 1 | Pass | 16.4 | 11.2 | 0.940 | 1.179 | Fail |
| retreat_stop | 2,400 / 2 | Pass | 18.2 | 13.8 | 0.757 | 0.761 | Fail |
| retreat_stop | 100 / 1 | Fail | 2.1 | 0.0 | 0.807 | 1.976 | Fail |
| pass_left | 2,400 / 1 | Fail | 0.8 | 0.0 | 0.317 | 0.655 | Fail |
| pass_left | 2,400 / 2 | Fail | 3.2 | 0.0 | 0.319 | 1.060 | Fail |
| pass_left | 100 / 1 | Fail | 2.3 | 0.8 | 0.373 | 1.625 | Fail |
| pass_right | 2,400 / 1 | Pass | 20.9 | 5.9 | 0.718 | 2.374 | Fail |
| pass_right | 2,400 / 2 | Fail | 9.8 | 5.8 | 0.646 | 2.570 | Fail |
| pass_right | 100 / 1 | Fail | 2.8 | -2.1 | 0.810 | 1.527 | Pass |

![Pelvis travel during the first response window](first_step_progress.png)

Both fixed-horizon left runs contacted the visitor. The second right trial did make a 5.8 cm foot placement, but its 9.8 cm pelvis travel was below the 10 cm gate. Both right trials missed the 0.75 m minimum gap. Retreat started in both trials but ended at 1.179 m and 0.761 m. The step-100 right trial ultimately cleared the lane after missing the early-step window. These are repeated trials on the same three visitor paths, with no test of unseen paths, hardware, or gesture switching.

## Evidence and reproduction

Run the [collection](../data_collection/README.md#collect-a-correction-from-a-stalled-model), [training](README.md#train-the-first-step-correction-experiment), and [closed-loop evaluation](../evaluation/README.md#score-a-first-step-after-correction-training) commands with the experimental weights provisioned. The exact selection is in [the training manifest](../data_collection/data/datasets/approach_takeover_v1/manifest.jsonl). The workstation evidence is under `motion_models/outputs/approach_takeover_assessment/`, including `first_steps.mp4`, `pair_audit.json`, `scores.json` and the measured trajectory CSVs. The video uses the first repeat for all three panels. The controller in the middle panel changes only after the native motion trace confirms transfer.

| Route | Captures | Fixed-horizon evaluation directories | Validation-selected evaluation |
|---|---|---|---|
| retreat_stop | run-OIz9SWdA, run-SH4BLlWS, run-PHu8UEBH | retreat_stop_20261207T025156613485Z, retreat_stop_20261207T025303576304Z | retreat_stop_20261207T025410902382Z |
| pass_left | run-qooILxs6, run-L79r15BT, run-PbLKgPxu | pass_left_20261207T025156618436Z, pass_left_20261207T025307668764Z | pass_left_20261207T025418690002Z |
| pass_right | run-pi6iKszH, run-SYdrpl1J, run-9LqaYNDU | pass_right_20261207T025156618614Z, pass_right_20261207T025309106506Z | pass_right_20261207T025420280606Z |

| Artifact | SHA-256 |
|---|---|
| Prior checkpoint | `682abcf9105f0063cc40b82e1890eb110acf37bbb5be158e0d397bdabc2c8d3e` |
| Manifest | `02031362acc2bf8396693ff2ab3c2dc59dd63056714421fd8322ad2d1dc3c8a7` |
| final.pt | `b29bb5b34afc418e966f734ec9a0c0e9bd6389a285cc9373981fe1e214eb0ee8` |
| checkpoint.pt | `5b40bd2deb30346985a8de42be582567043af8ae6be6f354e1f5dc3e89c6ef1c` |
