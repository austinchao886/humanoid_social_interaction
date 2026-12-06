#!/usr/bin/env bash
# Predict one recorded episode inside the SONIC container.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python3 -m motion_models.scripts.predict_masked "$@"
