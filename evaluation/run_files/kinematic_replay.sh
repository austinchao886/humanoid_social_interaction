#!/usr/bin/env bash
# Use the existing MuJoCo image in isolation, without starting any services.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p evaluation/outputs
readarray -t profile < <(python3 -c 'from execution_backend.sim.scripts.runtime import load_sonic_profile; from common.scripts.workspace import WORKSPACE_ROOT; p=load_sonic_profile(WORKSPACE_ROOT); print(p["image_id"], p["virtual_env"], sep="\n")')
exec docker run --rm --pull=never --network=none --gpus "device=${EVALUATION_GPU:-0}" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all -e OPENBLAS_NUM_THREADS=1 \
    -v "$PWD:$PWD:ro" -v "$PWD/evaluation/outputs:$PWD/evaluation/outputs" -w "$PWD" \
    --entrypoint "${profile[1]}/bin/python" "${profile[0]}" \
    -m evaluation.scripts.kinematic_replay "$@"
