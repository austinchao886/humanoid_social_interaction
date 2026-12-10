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
        if [[ -f "$log" ]] && python3 - "$config" "$log" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import yaml

config, log = map(Path, sys.argv[1:])
lines = log.read_text().splitlines()
if not lines or not lines[-1].startswith("Video: "):
    sys.exit(1)
movie = Path(lines[-1].removeprefix("Video: "))
settings = yaml.safe_load(config.read_text())
trial = movie.parent / "trial.json"
if not movie.is_file() or not trial.is_file():
    sys.exit(1)
info = json.loads(trial.read_text())
digest = hashlib.sha256(Path(settings["demonstration_reference"]).read_bytes()).hexdigest()
sys.exit(0 if info["settings"] == settings and info["demonstration_sha256"] == digest else 1)
PY
        then exit 0; fi
        bash evaluation/run_files/evaluate.sh --config "$config" > "$log" 2>&1 || { tail -12 "$log" >&2; exit 1; }
        tail -1 "$log"
    ) 9>"${config%.yaml}.lock"
done
