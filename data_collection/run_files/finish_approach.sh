#!/usr/bin/env bash
# Render the measured physics recording, check the behavior, and publish a paired collection.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 || ! $1 =~ ^run-[a-zA-Z0-9]+$ || ! $2 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Usage: bash data_collection/run_files/finish_approach.sh run-ID COLLECTION_ID" >&2
    exit 2
fi
raw="data_collection/data/raw/approach_visitor/$1"
parent="data_collection/data/processed/approach_visitor"
dest="$parent/$2"
test -f "$raw/physics.npz"
test ! -e "$dest" || { echo "Collection exists: $dest" >&2; exit 1; }
mkdir -p "$parent"
readarray -t profile < <(python3 -c 'from pathlib import Path
from execution_backend.sim.scripts.runtime import load_sonic_profile
p = load_sonic_profile(Path.cwd())
print(p["workdir"], p["virtual_env"], p["image_id"], sep="\n")')
mount="${profile[0]}"
vendor="${APPROACH_VENDOR:-$PWD/third_party/GR00T-WholeBodyControl}"
job=(docker run --rm --pull=never --network none --gpus "device=${EVALUATION_GPU:-1}"
     --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
     -e MPLCONFIGDIR=/tmp/mpl -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all
     -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e "PYTHONPATH=$mount"
     -v "$PWD:$mount:ro" -v "$PWD/$raw:$mount/$raw:rw" -v "$PWD/$parent:$mount/$parent:rw"
     -v "$vendor:$mount/third_party/GR00T-WholeBodyControl:ro"
     -w "$mount" --entrypoint "${profile[1]}/bin/python" "${profile[2]}")
"${job[@]}" -m data_collection.scripts.render_approach "$raw"
"${job[@]}" -m data_collection.scripts.prepare_approach "$raw" "$dest"
