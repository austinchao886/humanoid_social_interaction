#!/usr/bin/env bash
# Prepare or admit the standing handshake captures using the provisioned image.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^(extract|package)$ || ($# -eq 3 && ($1 != package || $3 != --gesture-switches)) ]]; then
    echo "Usage: bash data_collection/run_files/standing_hands_data.sh extract ARCHIVE | package COLLECTION_ID [--gesture-switches]" >&2
    exit 2
fi
if [[ $1 == extract ]]; then archive="$(realpath -e -- "$2")"; fi
cd "$(dirname "$0")/../.."
raw=data_collection/data/raw/standing_hands
readarray -t profile < <(python3 -c 'from pathlib import Path
from common.scripts.config import read_yaml_config
p = read_yaml_config(Path("docker/config/config.yaml"))["sonic"]
print(p["image_id"], p["virtual_env"] + "/bin/python", sep="\n")')
run=(docker run --rm --pull=never --network none --user "$(id -u):$(id -g)"
     -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1
     -v "$PWD:/ws:ro" -w /ws --entrypoint "${profile[1]}")
if [[ $1 == extract ]]; then
    test -f "$archive"
    mkdir -p "$raw"
    exec "${run[@]}" -v "$archive:/input.tar.gz:ro" -v "$PWD/$raw:/ws/$raw" "${profile[0]}" \
        -m data_collection.scripts.standing_hand_sources /input.tar.gz "$raw"
fi
processed=data_collection/data/processed/multi_skill
selections=data_collection/data/datasets
mkdir -p "$processed" "$selections"
exec "${run[@]}" -v "$PWD/$processed:/ws/$processed" -v "$PWD/$selections:/ws/$selections" "${profile[0]}" \
    -m data_collection.scripts.package_standing_hands "$raw" "${@:2}"
