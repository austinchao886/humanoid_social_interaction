# Interactive G1 evaluation

## Export videos from saved trajectories

From the workstation host, run `evaluation/run_files/render.sh` with a completed trial directory and a new MP4 path. Input paths are relative to the workspace root or absolute paths within it. The exporter uses the simulation image for offline rendering and writes a browser-playable H.264 video at 25 fps.

```bash
trial=evaluation/outputs/turn_in_place_20261205T070022482449413Z
bash evaluation/run_files/render.sh "$trial" evaluation/outputs/full.mp4
bash evaluation/run_files/render.sh "$trial" evaluation/outputs/switch.mp4 --start-s 10 --end-s 14
```

The clip includes the start and excludes the end. Captions show the original simulation clock. Single-trial videos show the measured G1 and a second view of the visitor.

To compare checkpoints, supply a second completed trial. Both recordings must have matching simulation timestamps and requested skills at every tick. Pick runs with the same visitor scenario for a controlled comparison. Each panel shows its own measured pose, the common command and any recorded active skill. A physical gesture can begin later than its command.

```bash
runs=motion_models/outputs/masked_benchmark
left="$runs/legacy-turn_in_place-20261204T225001351032"
right="$runs/candidate-turn_in_place-20261204T225001350072"
bash evaluation/run_files/render.sh "$left" evaluation/outputs/comparison.mp4 \
    --compare "$right" --label "MLP100" --compare-label "masked_wave_beckon_v1"
```

The same clip options apply to a comparison. Completed open-floor G1 runs from the original benchmark are also supported. Their recorded base and named joints are displayed in the Evaluation G1 scene.
