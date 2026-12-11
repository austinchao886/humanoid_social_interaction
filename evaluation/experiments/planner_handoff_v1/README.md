# Round-trip SONIC source handoff with a static visitor

This trial extends the [PR #47 static visitor baseline](../planner_approach_v1/README.md) on `ba55899227303a0a613397685cc2b3e53c4e5271`. It uses one free MuJoCo timeline and one SONIC simulation session. It changes neither the Robot Control public interface nor the pinned SONIC source. The scenario uses the existing visitor-masked standing checkpoint and the baseline 0.25 s braking horizon.

## Reproduce

From the workspace root on the Linux simulation host, run the following command three consecutive times. Use the pinned SONIC image, provisioned standing clip and the trained `motion_models/outputs/standing_visitor_mask_v3/checkpoint.pt`. The launcher mounts the checkpoint read-only from the worktree or the main checkout. The run is scripted and loopback-only with no manual keys or hardware.

```bash
bash evaluation/run_files/evaluate.sh --config evaluation/experiments/planner_handoff_v1/config.yaml
```

The trial warms the model, holds measured neutral stance for 2 s, asks for native planner control, and uses the same radial braking law as PR #47 against a fixed visitor placed 2 m ahead at trial start. Once idle, MuJoCo must record an uninterrupted 2 s in the 0.85–0.95 m range while both feet are supported and pelvis planar speed is at most 0.05 m/s. The return uses the session's existing `enable_streaming()`. It issues neutral, wave and neutral windows, with intervals of 2 s, 6 s and at least 2 s. Recovery continues until the robot has been settled for 0.5 s or the trial reaches its overall time limit. Physics advances even while waiting for the streaming acknowledgement. Visitor contact, non-foot floor contact or a fall fails the trial.

A passed run requires actual controller source labels on both sides of each switch, continuous native evidence during the measured stand, planner dwell and standing wave phases, and measured visitor closing distance during planner operation. The measured wave must contain at least one complete lateral sweep cycle with the wrist raised for at least half of the wave interval. The measured robot must be settled for the final half second of each post-return neutral interval. An acknowledgement or successful command publication alone does not count.

## Evidence

Each invocation writes a distinct `evaluation/outputs/planner_handoff_*` directory. Check `handoff_metrics.json` for pass/fail regardless of the launcher exit code. The launcher still renders when behavior fails so the run can be diagnosed.

| Artifact | Evidence |
| --- | --- |
| `trial.json`, `scenario.yaml`, `backend.yaml` | Settings, checkpoint hash, trial result |
| `handoff_metrics.json` | Request times, first observed actual sources, matched pose measurements, approach dwell, measured wave and failures |
| `controller/motion_name.csv`, `native_receipts.csv`, `sonic.log` | Native active motion per index, debug packet receipt on the physics timeline, native manager messages |
| `executed_trajectory.npz`, `planner_commands.csv`, `distance.csv`, `distance.png` | Physics-rate measurements, requested planner actions and settle trace |
| `planner_handoff.mp4` | Rendered measured poses with requested skill and observed controller source |

Reported simulation switch times are the first physics sample that received the debug packet for the matching native log index. They are receipt times, not exact substep execution times. The native log time is also retained. Missing indices or long observation gaps in a scored source interval fail confirmation. This protocol covers a static frontal visitor in simulation only.

## Results

### Initial trial series

The first series used a 30 s cap and PR #47's 0.15 m/s minimum walk request. All three runs selected native planner motion, and two switched back to the stream and completed five measured wave cycles. There were no falls or collision samples. Only one met the full acceptance check.

| Output suffix | Planner active (s) | Stream active again (s) | Approach and result |
| --- | ---: | ---: | --- |
| `20261211T022644506336Z` | 5.590 | 20.645 | 2.005 s dwell, 0.939 m at return request. Five wave cycles, but the 30 s cap cut recovery short. |
| `20261211T022816624573Z` | 5.560 | 11.235 | 2.005 s dwell, 0.918 m at return request. Five wave cycles and stable recovery. Passed. |
| `20261211T022933865871Z` | 5.590 | — | Reached 0.944 m briefly. The robot spent several seconds with near-zero measured speed despite a 0.15 m/s walk request. It never issued idle and did not trigger the return. |

Both the late stop in run 1 and the missed stop in run 3 showed low measured speed while the planner received the minimum walk request. The next series raises the experiment's minimum request to 0.22 m/s, preserves the braking horizon and acceptance band, and allows up to 40 s for the trial, including measured recovery. The PR #47 baseline config is unchanged.

### Acceptance at 0.22 m/s minimum walk request

All three consecutive runs passed with the same revised configuration. None recorded a collision or fall. Each run confirmed the initial `streamed` source, then `planner_motion` and `streamed` again, using native log indices. All three completed five measured wave cycles and recovered to a stable standing pose. The same checkpoint was used throughout (SHA-256 `3492b87acbcc2291d3ce7747f92b0c7595ffa57547326687e2c6a7f859a96367`), with SONIC gitlink `b8e92fed16fd967cdf5fea4931b5a9a30f88e7a9`. The runs used this implementation before commit on the PR #47 merge commit named above. The PR commit contains the implementation and archived evidence.

| Repeat | Host output suffix | Planner active (s / index) | Stream active again (s / index) | Measured dwell (s) | Gap during dwell (m) | Peak dwell speed (m/s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `20261211T023204266273Z` | 5.590 / 487 | 11.690 / 792 | 9.650–11.660 | 0.8730–0.8774 | 0.04642 | [Metrics](evidence/run_1/handoff_metrics.json), [logs and trace](evidence/run_1/), [video](evidence/run_1/planner_handoff.mp4) |
| 2 | `20261211T023323855468Z` | 5.555 / 478 | 11.470 / 773 | 9.410–11.420 | 0.85004–0.85371 | 0.01152 | [Metrics](evidence/run_2/handoff_metrics.json), [logs and trace](evidence/run_2/), [video](evidence/run_2/planner_handoff.mp4) |
| 3 | `20261211T023441207609Z` | 5.575 / 478 | 11.645 / 782 | 9.615–11.620 | 0.8630–0.8734 | 0.04982 | [Metrics](evidence/run_3/handoff_metrics.json), [logs and trace](evidence/run_3/), [video](evidence/run_3/planner_handoff.mp4) |

The pelvis closed 1.128, 1.144 and 1.121 m under the planner. The measured wrist sweep was 24.7, 25.2 and 25.6 cm. Each approach briefly crossed inside 0.85 m before settling (minima 0.842, 0.826 and 0.812 m, respectively). The acceptance criterion applies to the uninterrupted stop interval, not the transient minimum. Repeat 2 had only about 0.04 mm of clearance above the dwell band's lower edge, and repeat 3 came within 0.00018 m/s of the speed limit. The result demonstrates the handoff in this setup but does not establish robust stopping margins.

Offline replay recomputed distance and speed from recorded state, reproduced each planner dwell, verified zero recorded collision samples, checked the source indices and receipt times against both logs, and matched the reported wave peaks to measured wrist motion.
