#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
env_dir="${ARDY_ENV:-$HOME/.local/share/humanoid_motion_ws/ardy}"
if [[ ! -x "$env_dir/bin/python" ]]; then
    echo "Run bash motion_models/run_files/setup_ardy.sh first." >&2
    exit 1
fi
# Some shared workstations provision a read-only Hugging Face cache.
hub="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub"
if [[ -z "${HF_HUB_CACHE:-}" && -d "$hub" && ! -w "$hub" ]]; then
    export HF_HUB_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/humanoid_motion_ws/hub"
    echo "Using writable model cache: $HF_HUB_CACHE" >&2
fi
exec "$env_dir/bin/python" -m motion_models.scripts.ardy_demo "$@"
