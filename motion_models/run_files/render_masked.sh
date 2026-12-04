#!/usr/bin/env bash
# Run from any directory on the Linux workstation. Inputs and outputs are under motion_models/outputs/.
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_root="$workspace/motion_models/outputs"
legacy="$(dirname "$workspace")/socialnav_humanoid_ws"
candidate="$(realpath "${1:?Pass a completed candidate run directory}")"
baseline="$(realpath "${2:?Pass the corresponding MLP100 run directory}")"
destination="$(realpath -m "${3:?Pass a new video output directory}")"
for path in "$candidate" "$baseline" "$destination"; do
    [[ "$path" == "$output_root/"* ]] || { echo "Expected a path under $output_root" >&2; exit 2; }
done
mkdir -p "$destination"
candidate_path="/new/${candidate#"$workspace/"}"
baseline_path="/new/${baseline#"$workspace/"}"
sonic_image="$(docker inspect sonic_tracker --format '{{.Image}}')"
python_paths=/new:/workspace/tools/analysis:/workspace/tools/analysis/visitor_flow:/workspace/packages/motion_contracts:/workspace:/sonic
render=(docker run --rm --network none --cpus 4 --gpus device=1 --user "$(id -u):$(id -g)"
    --tmpfs /tmp:rw,mode=1777,exec -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e MUJOCO_GL=egl
    -e NVIDIA_DRIVER_CAPABILITIES=all -e "PYTHONPATH=$python_paths"
    -v "$workspace:/new:ro" -v "$legacy/motion_pipeline:/workspace:ro"
    -v "$workspace/third_party/GR00T-WholeBodyControl:/sonic:ro"
    -v "$workspace/third_party/GR00T-WholeBodyControl:/workspace/vendor/GR00T-WholeBodyControl:ro"
    -v "$destination:/out" -w /workspace --entrypoint /opt/sonic-teleop/bin/python
    "$sonic_image" -m motion_models.scripts.render_trial)
"${render[@]}" "$candidate_path" /out/continuous.capture.mp4 --label "Masked Flow + gesture decoder"
"${render[@]}" "$baseline_path" /out/comparison.capture.mp4 --label "MLP100 (previous workspace)" \
    --compare "$candidate_path" --compare-label "Masked Flow + gesture decoder"
for video in continuous comparison; do
    docker run --rm --network none --cpus 3 --user "$(id -u):$(id -g)" -v "$destination:/out" \
        --entrypoint /usr/bin/ffmpeg social-motion/kimodo:1aece8c-workspace-v2 \
        -nostdin -hide_banner -loglevel error -n -i "/out/$video.capture.mp4" \
        -c:v libx264 -threads 3 -crf 18 -pix_fmt yuv420p -movflags +faststart "/out/$video.mp4"
done
