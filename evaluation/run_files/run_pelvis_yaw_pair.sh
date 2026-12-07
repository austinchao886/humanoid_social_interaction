#!/usr/bin/env bash
# Run one pair with the native-round-one runtime and pelvis-yaw study patch applied.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 || ! $1 =~ ^[AB]$ || ! $2 =~ ^[12]$ ]]; then
    echo "Usage: bash evaluation/run_files/run_pelvis_yaw_pair.sh A|B 1|2" >&2
    exit 2
fi
if [[ ! -f evaluation/scripts/paired_start.py ]]; then
    echo "Prepare the pinned runtime described in evaluation/experiments/approach_pelvis_yaw_v1/README.md." >&2
    exit 1
fi
settings="evaluation/experiments/approach_pelvis_yaw_v1/inputs/current_$1.yaml"
folder="evaluation/outputs/approach_pelvis_yaw_v1"
tag="$1_$2"
mkdir -p "$folder"
set -o noclobber
bash evaluation/run_files/evaluate.sh --config "$settings" > "$folder/current_$tag.log" 2>&1
trial=$(sed -n '1s#^Trial output: .*/##p' "$folder/current_$tag.log")
test -s "evaluation/outputs/$trial/yaw_trace.npz"
python3 - "$settings" "$folder/model_$tag.yaml" "$trial" <<'PY'
from pathlib import Path
import sys
import yaml

source, destination, trial = sys.argv[1:]
config = yaml.safe_load(Path(source).read_text())
config["pelvis_yaw_study"] = "model"
config["paired_start"]["source"] = f"evaluation/outputs/{trial}/prefix.npz"
with Path(destination).open("x") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PY
bash evaluation/run_files/evaluate.sh --config "$folder/model_$tag.yaml" > "$folder/model_$tag.log" 2>&1
trial=$(sed -n '1s#^Trial output: .*/##p' "$folder/model_$tag.log")
test -s "evaluation/outputs/$trial/yaw_trace.npz"
echo "Completed matched pair $tag"
