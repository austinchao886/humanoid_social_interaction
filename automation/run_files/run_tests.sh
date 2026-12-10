#!/usr/bin/env bash
# Run every module's unit tests and import every first-party script, read-only and offline,
# in the SONIC container. Run from the workspace root (or a task worktree) on the host.
# The vendor checkout is mounted from the main checkout because worktrees do not contain it.
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
main_checkout="${HUMANOID_MAIN_CHECKOUT:-$HOME/Documents/humanoid_motion_ws}"
vendor="$main_checkout/third_party/GR00T-WholeBodyControl"
image="$(python3 -c 'from pathlib import Path; from common.scripts.config import read_yaml_config; print(read_yaml_config(Path("docker/config/config.yaml"))["sonic"]["image"])')"
container_root=/workspace/humanoid_motion_ws

docker run --rm -q --pull=never --network none \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e MPLCONFIGDIR=/tmp \
    -v "$workspace:$container_root:ro" \
    -v "$vendor:/workspace/vendor/GR00T-WholeBodyControl:ro" \
    -v "$vendor:$container_root/third_party/GR00T-WholeBodyControl:ro" \
    -w "$container_root" "$image" bash automation/run_files/container_tests.sh
