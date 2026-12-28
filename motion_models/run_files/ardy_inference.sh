#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/ardy_env.sh"
exec "$env_dir/bin/python" -m motion_models.scripts.ardy_inference "$@"
