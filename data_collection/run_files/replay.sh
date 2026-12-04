#!/usr/bin/env bash
# Sourcing defines the command. Executing the file runs it.
data_collection_replay() (
    # Choose a collection under data/processed and an episode ID from its manifest.
    collection="wave_greet/wave_smoke_v1"
    episode="000-continue"

    cd "$(dirname "${BASH_SOURCE[0]}")/../.." || return 1
    exec python3 -m data_collection.scripts.replay_selection "$collection" "$episode" "$@"
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    data_collection_replay "$@"
fi
