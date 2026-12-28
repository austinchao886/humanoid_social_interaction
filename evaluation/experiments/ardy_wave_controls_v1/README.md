# G1 wave controls at c7dd40c

All three cases use “A person waves their right hand to others”, G1 Horizon52,
seed 42, 25 Hz for six seconds, ten denoising steps and guidance [2, 2].
A uses only the initial heading. B and C hold XY at zero. C requests a right
turn over 1.5 s. No tracking or dynamics were used.

| Case | Final torso yaw | Peak XY drift | Wrist raised | Complete cycles |
|---|---:|---:|---:|---:|
| [A Free](A.json) | +0.89° | 11.0 mm | 38.0% | 0 |
| [B Fixed](B.json) | −0.29° | 4.3 mm | 35.3% | 0 |
| [C Right](C.json) | −42.21° | 6.3 mm | 39.3% | 1 |

![A, B and C at 0.60, 1.44, 3.00 and 4.80 seconds](check.jpg)

The scorer requires wrist peaks in torso coordinates separated by at least
14 samples with 5.5 cm prominence. Raised means within 10 cm below shoulder
height or higher. C's 6.81 cm cycle spans 1.48–2.04 s, crossing the end of
the commanded turn. No full cycle fell within that turn. The hand lowered
in all cases. One seed does not establish a causal effect of heading control.

## Reproduction

On the host from the workspace root with cached weights and fresh output paths
(the original used run01), run

```bash
d=evaluation/experiments/ardy_wave_controls_v1
p=ardy_wave_controls_v1/run02
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true bash motion_models/run_files/ardy_inference.sh \
  --config "$d"/{B,C,A}.yaml --output "motion_models/outputs/$p"
for c in B C A; do
  bash evaluation/run_files/kinematic_replay.sh \
    --trajectory "motion_models/outputs/$p/$c/motion.npz" --output "evaluation/outputs/$p/$c"
done
```
