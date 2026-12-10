#!/usr/bin/env bash
# Collect an approach demonstration that starts from a learner checkpoint.
# Arguments match data_collection/run_files/collect_approach.sh: ROUTE TAKEOVER_CHECKPOINT [brake|third_step].
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash evaluation/run_files/collect_with_model.sh ROUTE TAKEOVER_CHECKPOINT [brake|third_step]" >&2
    exit 2
fi
if [[ "$1" == "handshake_sequence" ]]; then
    if (( $# != 2 )); then echo "Usage: $0 handshake_sequence CHECKPOINT" >&2; exit 2; fi
    exec bash evaluation/run_files/evaluate.sh --config evaluation/experiments/handshake_sequence_v1/scenario.yaml --checkpoint "$2"
fi
APPROACH_COLLECTOR_MODULE=evaluation.scripts.collect_with_model \
    exec bash data_collection/run_files/collect_approach.sh "$@"
