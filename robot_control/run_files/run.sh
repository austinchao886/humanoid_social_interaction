#!/usr/bin/env bash
# Sourcing defines an entrypoint without starting control or changing your shell.
robot_control_sonic() (
    local workspace_root
    workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || return
    cd "$workspace_root" || return
    python3 -m robot_control.sonic.scripts.launch "$@"
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    robot_control_sonic "$@"
fi
