#!/usr/bin/env bash
# Run prepared references in isolated MuJoCo+SONIC trials. Keep trial evidence on retry.
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
cases="${1:?Pass the prepared case directory}"
side="${2:?Pass right or left}"
[[ "$side" == right || "$side" == left ]]
shopt -s nullglob
configs=("$cases"/"$side"_*.yaml)
(( ${#configs[@]} )) || { echo "No matching cases" >&2; exit 1; }

for config in "${configs[@]}"; do
    (
        flock -x 9
        log="${config%.yaml}.log"
        if [[ -f "$log" ]] && python3 -m evaluation.scripts.invite_case_status "$config" "$log"; then exit 0; fi
        bash evaluation/run_files/evaluate.sh --config "$config" > "$log" 2>&1 || { tail -12 "$log" >&2; exit 1; }
        tail -1 "$log"
    ) 9>"${config%.yaml}.lock"
done
