#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_name="${1:-masked_flow_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$output_name" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Choose an output name containing letters, numbers, underscores or hyphens." >&2
    exit 2
fi
legacy="$(dirname "$workspace")/socialnav_humanoid_ws"
prior="${MOTION_PRIOR:-$legacy/motion_pipeline/motion_pipeline/evaluation/runs/mlp-visitors-20261127a/startup-diagnostic/100/initial-pose.pt}"
if (( $# )); then shift; fi
docker run --rm --network none --cpus 4 --gpus device=1 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/new \
    --mount "type=bind,src=$workspace,dst=/new,readonly" \
    --mount "type=bind,src=$workspace/motion_models/outputs,dst=/new/motion_models/outputs" \
    --mount "type=bind,src=$prior,dst=/prior.pt,readonly" \
    -w /new pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
    python -u -m motion_models.scripts.train_masked_flow --prior /prior.pt \
    --output "/new/motion_models/outputs/$output_name" "$@"
