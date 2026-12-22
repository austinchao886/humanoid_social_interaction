# Manual standing policy in the Evaluation Web console

[Browser view after a manual return to neutral](console.png) · [7.16 s of the measured beckon-to-neutral handoff](beckon_to_neutral.mp4) · [standing trial scores](standing_scores.json)

The browser exercise used the regular Evaluation service, an SSH port forward, Chrome and the native MuJoCo + SONIC worker. Select a checkpoint and follow the [console controls and startup instructions](../../README.md#open-the-web-console) to repeat the trial. The compiled SONIC vendor tree and standing bootstrap clip must be available to the workspace. The console also accepts the same `APPROACH_VENDOR` and `EVALUATION_STAND_CLIP` overrides as the scripted runner.

| Checkpoint | Browser operation | Observed result |
|---|---|---|
| `standing_visitor_mask_v3` | Start in neutral, set visitor XY/yaw, hold A and E, then apply a frontal pose. Select wave, beckon, neutral, offer, retract and neutral using buttons and number keys. | All five skills appear in the accepted timeline. The visitor moved from (1.24, 0) m at 90° to (1.24, 0.144) m at 70.2° during key control. The browser opened the live frame and downloaded portions of the saved video, standing scores and trajectory. |
| `masked_wave_beckon_v1` | Select the original two-skill checkpoint. Start with wave, try shortcut 5, submit a neutral request to the API, then switch to beckon and save. | Only the two gesture controls appear. Shortcut 5 leaves the wave active, the unsupported API request returns HTTP 400, and the accepted timeline contains wave and beckon. |

The v3 trial ID is `manual_152a7c70d40bd48f` and the two-gesture trial ID is `manual_2b9ed784b9d6f68a`. At 12.40 s in the v3 trial, the operator interrupted beckon with neutral. The right wrist finished 4.58 cm from its initial neutral position and missed the 3 cm criterion. Both feet retained contact over all 1,277 control samples, with zero visitor contact. The policy SHA-256 is `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367`. Console revision `3bfde403338049ab29541886cba75c4ec71368be` produced the runs. The three test suites passed in the SONIC image (36 Evaluation, 15 Motion Models, 54 Data Collection).
