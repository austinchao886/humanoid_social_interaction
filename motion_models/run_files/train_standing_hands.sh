#!/usr/bin/env bash
# Fit the standing hand decoder on CPU using the provisioned workspace image.
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
output_name="${1:-standing_hands_v1}"
[[ "$output_name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid checkpoint directory name" >&2; exit 2; }
if (( $# )); then shift; fi
module=motion_models.scripts.train_standing_hands
if [[ "${1:-}" == "--invite" ]]; then
    shift
    module=motion_models.scripts.train_invite_direction
elif [[ "${1:-}" == "--present" ]]; then
    shift
    module=motion_models.scripts.train_present_exhibit
fi
readarray -t profile < <(python3 -c 'from common.scripts.config import read_yaml_config
from pathlib import Path
cfg = read_yaml_config(Path("docker/config/config.yaml"))["sonic"]
print(cfg["image_id"], cfg["virtual_env"] + "/bin/python", sep="\n")')
mkdir -p motion_models/outputs
docker run --rm --pull=never --network none --cpus 3 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$workspace:/ws:ro" -v "$workspace/motion_models/outputs:/ws/motion_models/outputs" \
    -w /ws --entrypoint "${profile[1]}" "${profile[0]}" \
    -u -m "$module" "motion_models/outputs/$output_name" "$@"
