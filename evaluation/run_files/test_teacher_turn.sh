#!/usr/bin/env bash
# Run one MuJoCo teacher handover on the archived step-1200 learner trajectory.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
if [[ $# != 4 || ! "$1" =~ ^[A-Za-z0-9_-]+$ || ! "$2" =~ ^(baseline|frame|paced)$ || ! "$3" =~ ^(left|right)$ || ! "$4" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash evaluation/run_files/test_teacher_turn.sh BUNDLE baseline|frame|paced left|right REPEAT" >&2
    exit 2
fi
bundle="evaluation/outputs/$1"
out="$bundle/${2}_${3}_${4}"
mkdir -p "$bundle"
mkdir "$out"
python3 -m data_collection.scripts.approach_route "static_$3" "$out/settings.yaml"
python3 - "$out/settings.yaml" "$2" "$3" <<'PY'
from pathlib import Path
import sys
import yaml

path = Path(sys.argv[1])
settings = yaml.safe_load(path.read_text())
settings["approach_visitor"].update(
    teacher_variant=sys.argv[2],
    initial_distance_m=0.95,
    bearing_deg=30 if sys.argv[3] == "left" else -30,
    visitor_yaw_deg=0,
    duration_s=10.0,
)
path.write_text(yaml.safe_dump(settings, sort_keys=False))
PY

clip="${EVALUATION_STAND_CLIP:-$(dirname "$root")/socialnav_humanoid_ws/motion_exchange/motions/greet26-v1-front}"
vendor="${APPROACH_VENDOR:-$root/third_party/GR00T-WholeBodyControl}"
test -f "$clip/body_pos.csv"
test -f "$vendor/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx"
readarray -t profile < <(python3 -c 'from pathlib import Path
from execution_backend.sim.scripts.runtime import load_sonic_profile
p = load_sonic_profile(Path.cwd())
print(p["workdir"], p["virtual_env"], p["image_id"], sep="\n")')
mount="${profile[0]}"
mkdir -p "$out/controller" "$out/bootstrap/stand"
echo "Evaluation: $root/$out"
getent passwd root "$(id -u)" > "$out/passwd"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD -- data_collection evaluation > "$out/source.patch"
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
    -u -m evaluation.scripts.run_torso_turn_probe "$out"
