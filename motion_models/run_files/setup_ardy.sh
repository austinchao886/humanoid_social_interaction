#!/usr/bin/env bash
# Provision the official PyTorch demo on the Linux host.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
tools="$HOME/.local/share/humanoid_motion_ws/ardy-tools"
env_dir="${ARDY_ENV:-$HOME/.local/share/humanoid_motion_ws/ardy}"
git submodule update --init --recursive -- third_party/ardy
if [[ ! -x "$tools/bin/uv" ]]; then
    python3 -m venv "$tools"
    "$tools/bin/pip" install uv
fi
uv="$tools/bin/uv"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$uv" venv --python 3.11 "$env_dir"
fi
python="$env_dir/bin/python"
"$uv" pip install --python "$python" torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu118
"$uv" pip install --python "$python" 'third_party/ardy[demo]' torch==2.6.0 torchvision==0.21.0
"$uv" pip check --python "$python"
