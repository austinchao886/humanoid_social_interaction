#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
bundle=evaluation/outputs/approach_ranges_v1_heldout
checkpoint=motion_models/outputs/approach_ranges_v1/checkpoint.pt
old=${1:?Supply the published random-distance configuration directory}
mkdir "$bundle"

python3 - "$old" "$bundle" "$checkpoint" <<'PY'
import hashlib,json,sys,yaml
from pathlib import Path
old,out,ck=map(Path,sys.argv[1:])
design=json.loads((old/"design.json").read_text())
design["checkpoint_sha256"]=hashlib.sha256(ck.read_bytes()).hexdigest()
(out/"design.json").write_text(json.dumps(design,indent=2))
for r in design["cases"]:
    label=r["label"]
    cfg=yaml.safe_load((old/(label+".yaml")).read_text())
    cfg["checkpoint"]=str(ck)
    (out/(label+".yaml")).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
pids=()
for slot in 0 1 2 3; do
    (case "$slot" in
     0) labels='static_2 mutual_0';;
     1) labels='mutual_2 static_0';;
     2) labels='static_3 mutual_1';;
     3) labels='mutual_3 static_1';;
    esac
    for label in $labels; do
        EVALUATION_GPU=$((slot%2)) bash evaluation/run_files/evaluate.sh --config "$bundle/$label.yaml" > "$bundle/$label.log" 2>&1 || echo failure > "$bundle/$label.failed"
    done) &
    pids+=("$!")
    sleep .5
done
for pid in "${pids[@]}"; do wait "$pid"; done
