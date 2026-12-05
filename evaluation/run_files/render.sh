#!/usr/bin/env bash
# Export an H.264 video from saved trial directories on the workstation.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash evaluation/run_files/render.sh TRIAL OUTPUT.mp4 [--start-s S] [--end-s S] [--compare TRIAL]" >&2
    exit 2
fi
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
trial="$1"
output="$2"
shift 2
if [[ "$output" != *.mp4 || -e "$output" ]]; then
    echo "Choose a new .mp4 output path: $output" >&2
    exit 2
fi

mkdir -p "$(dirname "$output")"
scratch="$(mktemp -d "$(realpath "$(dirname "$output")")/.render.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT

readarray -t profile < <(python3 -c 'from pathlib import Path
from execution_backend.sim.scripts.runtime import load_sonic_profile
profile = load_sonic_profile(Path.cwd())
print(profile["image_id"], profile["virtual_env"], sep="\n")')

docker run --rm --pull=never --network=none --gpus "device=${EVALUATION_GPU:-1}" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all -e OPENBLAS_NUM_THREADS=1 \
    -v "$workspace:$workspace:ro" -v "$scratch:/video" -w "$workspace" \
    --entrypoint "${profile[1]}/bin/python" "${profile[0]}" \
    -m evaluation.scripts.render_trial "$trial" /video/capture.mp4 "$@"

docker run --rm --pull=never --network=none --cpus 3 --user "$(id -u):$(id -g)" \
    -v "$scratch:/video" --entrypoint /usr/bin/ffmpeg social-motion/kimodo:1aece8c-workspace-v2 \
    -nostdin -hide_banner -loglevel error -xerror -i /video/capture.mp4 \
    -c:v libx264 -threads 3 -crf 18 -pix_fmt yuv420p -movflags +faststart /video/encoded.mp4

# Publish the finished file without replacing an earlier export.
ln -- "$scratch/encoded.mp4" "$output"
echo "Video: $(realpath "$output")"
