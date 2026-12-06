#!/usr/bin/env bash
# First-generation short-horizon MLP baseline. Sourcing defines the command. Running the file starts training.
motion_model_train() (
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." || return 1
    exec python3 -m motion_models.scripts.train "$@"
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    motion_model_train "$@"
fi
