# ARDY visitor crossing at f67b8a5

G1 starts facing left 45°. The visitor holds at (2, 2) for one second,
moves to (2, −2) at 0.5 m/s over eight seconds and holds for one second.
All cases share identical sampled constraints, G1 Horizon52, seed 42,
10 denoising steps, guidance [2, 2], and 250 frames at 25 Hz. Only the
prompt varies. The complete future path is supplied. No SONIC or physics stepping.

## Results

| Scores | Torso MAE / p95 | Final yaw | Max drift | Raised | Active | Cycles |
|---|---|---|---|---|---|---|
| [K relaxed arms](K.json) | 7.50° / 16.98° | −61.23° | 7.63 mm | 0% | 0% | 0 |
| [L right](L.json) | 2.92° / 6.56° | −50.59° | 7.96 mm | 66.8% | 49.2% | 4 |
| [M left](M.json) | 6.65° / 16.27° | −60.27° | 6.17 mm | 100% | 18.8% | 1 |

![K L M at 1, 5 and 9.04 seconds with target and torso bearings](check.jpg)

The visitor score uses absolute wrapped torso error relative to the visitor
from the generated pelvis. Best offsets K −0.36, L +0.12, M −0.24 s minimize
mean error over shifts up to ±0.8 s on the common interior. Positive means
trailing. This alignment statistic can reflect yaw bias and does not estimate
system latency. A wrist is raised at shoulder height minus 10 cm or higher.
Activity counts the fraction of centered one-second windows (clipped at edges)
with at least 5.5 cm lateral range among raised samples in torso coordinates.
A single sweep can count as activity. Cycle scores use the existing peak detector.
L's four cycles span 3.32–5.88 s (median range 8.87 cm). M's one spans
2.92–3.48 s (6.61 cm). Neither waved throughout. One seed cannot establish
a hand preference.

## Reproduce

From the Linux host workspace root after ARDY setup, use cached weights and a
fresh run name (recorded run01). Replay uses the existing image only for MuJoCo.

```bash
p=ardy_dynamic_visitor_v1
run=run02
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 LOCAL_CACHE=true PYTHONUNBUFFERED=1 \
  bash motion_models/run_files/ardy_inference.sh \
  --config evaluation/experiments/$p/{K,L,M}.yaml --output motion_models/outputs/$p/$run
for c in K L M; do
  bash evaluation/run_files/kinematic_replay.sh \
    --trajectory motion_models/outputs/$p/$run/$c/motion.npz \
    --output evaluation/outputs/$p/$run/$c
done
```

Each case writes preview.mp4, metrics.json and kinematics.npz. The comparison
is a presentation montage of the three previews in K/L/M order.
