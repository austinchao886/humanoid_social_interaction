#!/usr/bin/env bash
# Collect one isolated MuJoCo demonstration and retain the native planner telemetry.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
if (( $# > 3 )); then
    echo "Usage: bash data_collection/run_files/collect_approach.sh [ROUTE [TAKEOVER_CHECKPOINT [brake|third_step]]]" >&2
    exit 2
fi
# A capture that runs a learner checkpoint needs a collector module that supplies the model
# (bash evaluation/run_files/collect_with_model.sh sets it). Data Collection loads no models.
collector="${APPROACH_COLLECTOR_MODULE:-data_collection.scripts.collect_approach}"
if (( $# >= 2 )) && [[ "$collector" == data_collection.scripts.collect_approach ]]; then
    echo "A learner checkpoint capture runs through: bash evaluation/run_files/collect_with_model.sh $*" >&2
    exit 2
fi
clip="${EVALUATION_STAND_CLIP:-$root/evaluation/assets/standing/greet26-v1-front}"
vendor="${APPROACH_VENDOR:-$root/third_party/GR00T-WholeBodyControl}"
test -f "$clip/body_pos.csv"
test -f "$vendor/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx"
readarray -t profile < <(python3 -c 'from pathlib import Path
from execution_backend.sim.scripts.runtime import load_sonic_profile
p = load_sonic_profile(Path.cwd())
print(p["workdir"], p["virtual_env"], p["image_id"], sep="\n")')
mount="${profile[0]}"
mkdir -p data_collection/data/raw/approach_visitor
out="$(mktemp -d data_collection/data/raw/approach_visitor/run-XXXXXXXX)"
mkdir -p "$out/controller" "$out/bootstrap/stand"
echo "Capture: $root/$out"
getent passwd root "$(id -u)" > "$out/passwd"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD -- data_collection robot_control evaluation motion_models > "$out/source.patch"
options=()
if (( $# >= 2 )); then options=(--takeover-checkpoint "$2"); fi
if (( $# == 3 )); then options+=(--focus "$3"); fi
python3 -m data_collection.scripts.approach_route "${1:-turn_follow}" "$out/settings.yaml" "${options[@]}"
printf '%s\n' "${profile[2]}" > "$out/image_id.txt"
(
    cd "$vendor/gear_sonic_deploy"
    sha256sum target/release/g1_deploy_onnx_ref policy/release/{model_*.onnx,*model*.trt,observation_config.yaml} \
        planner/target_vel/V2/{planner_sonic.onnx,planner_planner_sonic.trt}
) > "$out/vendor_sha256.txt"
(cd "$clip" && sha256sum *.csv) > "$out/stand_sha256.txt"
docker run --rm --pull=never --network none --cpus 6 --gpus "device=${EVALUATION_GPU:-1}" \
    --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,mode=1777,exec \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e SONIC_SIM_SYNC_REFERENCE_TO_LOWSTATE_TICK=1 -e SONIC_SIM_TICK_DELTA_PER_CONTROL=20 \
    -e SONIC_SIM_COMMAND_PUBLISH_HZ=50 -e SONIC_SIM_HISTORY_WARMUP_TICKS=10 \
    -e "PYTHONPATH=$mount:$mount/third_party/GR00T-WholeBodyControl:$mount/third_party/GR00T-WholeBodyControl/external_dependencies/unitree_sdk2_python" \
    -v "$root:$mount:ro" -v "$root/$out:$mount/$out" -v "$clip:$mount/$out/bootstrap/stand:ro" \
    -v "$root/$out/passwd:/etc/passwd:ro" -v "$vendor:$mount/third_party/GR00T-WholeBodyControl:ro" \
    -v "$vendor:/workspace/vendor/GR00T-WholeBodyControl:ro" -w "$mount" \
    --entrypoint "${profile[1]}/bin/python" "${profile[2]}" \
    -u -m "$collector" "$out"
