#!/usr/bin/env bash
# A subshell keeps the caller's directory and shell options intact when sourced.
(
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
    exec python3 -m execution_backend.sim.scripts.runtime "$@"
)
