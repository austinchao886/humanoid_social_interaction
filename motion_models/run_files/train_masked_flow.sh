#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_name="${1:-masked_flow_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$output_name" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Choose an output name containing letters, numbers, underscores or hyphens." >&2
    exit 2
fi
# The prior comes from motion_models/config/config.yaml; MOTION_PRIOR overrides it.
if (( $# )); then shift; fi
prior_args=()
if [[ "${1:-}" == --prior-profile ]]; then
    prior_args=(--experiment "${2:?Missing prior profile}")
    shift 2
fi
prior="$(cd "$workspace" && python3 -m motion_models.scripts.training_prior "${prior_args[@]}")"
docker run --rm --network none --cpus 4 --gpus device=1 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/new \
    --mount "type=bind,src=$workspace,dst=/new,readonly" \
    --mount "type=bind,src=$workspace/motion_models/outputs,dst=/new/motion_models/outputs" \
    --mount "type=bind,src=$prior,dst=/prior.pt,readonly" \
    -w /new pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
    python -u -m motion_models.scripts.train_masked_flow --prior /prior.pt \
    --output "/new/motion_models/outputs/$output_name" "$@"
