#!/usr/bin/env bash
# Run the scripted visitor trial in an isolated MuJoCo + SONIC simulation.
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
if [[ "${1:-}" == "--serve" ]]; then
    shift
    exec python3 -m evaluation.scripts.web_console "$@"
fi
for arg in "$@"; do
    case "$arg" in
        --help|-h|--list-scenarios) exec python3 -m evaluation.scripts.scenarios "$@" ;;
    esac
done
readarray -t profile < <(python3 -c 'from pathlib import Path
from execution_backend.sim.scripts.runtime import load_sonic_profile
s = load_sonic_profile(Path.cwd())
print(s["image_id"], s["workdir"], s["virtual_env"], sep="\n")')
container_root="${profile[1]}"
sonic_python="${profile[2]}/bin/python"
vendordir=third_party/GR00T-WholeBodyControl
main_checkout="${HUMANOID_MAIN_CHECKOUT:-$HOME/Documents/humanoid_motion_ws}"
vendor="${APPROACH_VENDOR:-$workspace/$vendordir}"
if [[ -z "${APPROACH_VENDOR:-}" && ! -d "$vendor/gear_sonic" ]]; then
    vendor="$main_checkout/$vendordir"
fi
# Reuse the standing initialization clip used for the checkpoint's benchmark.
standing_dir=evaluation/assets/standing/greet26-v1-front
standing_clip="${EVALUATION_STAND_CLIP:-$workspace/$standing_dir}"
if [[ -z "${EVALUATION_STAND_CLIP:-}" && ! -f "$standing_clip/body_pos.csv" ]]; then
    standing_clip="$main_checkout/$standing_dir"
fi
if [[ ! -f "$standing_clip/body_pos.csv" || ! -d "$vendor/gear_sonic" ]]; then
    printf 'Missing simulation assets. Standing clip: %s; SONIC vendor: %s\n' "$standing_clip" "$vendor" >&2
    exit 1
fi
if [[ "${1:-}" == "--manual-run" ]]; then
    trial_id="${2:?Missing web trial id}"
    [[ "$trial_id" =~ ^manual_[a-f0-9]{16}$ ]] || exit 2
    out="evaluation/outputs/$trial_id"
    set -- --config "$out/settings.yaml"
else
    out="$(python3 -m evaluation.scripts.scenarios "$@")"
    set -- --config "$out/scenario.yaml"
fi
evaluation_mode="$(python3 -m evaluation.scripts.scenarios --review-mode --config "$2")"
mkdir -p "$out/controller" "$out/bootstrap/stand"
checkpoint_mount=()
if [[ "$evaluation_mode" == "planner_handoff" || "$evaluation_mode" == poster_* ]]; then
    checkpoint="$(python3 -c 'import sys; from common.scripts.config import read_yaml_config; print(read_yaml_config(sys.argv[1])["checkpoint"])' "$2")"
    checkpoint_source="$workspace/$checkpoint"
    if [[ ! -f "$checkpoint_source" ]]; then
        checkpoint_source="$main_checkout/$checkpoint"
    fi
    if [[ ! -f "$checkpoint_source" ]]; then
        printf 'Missing simulation checkpoint: %s\n' "$checkpoint_source" >&2
        exit 1
    fi
    checkpoint_mount=(-v "$checkpoint_source:$container_root/$out/bootstrap/checkpoint.pt:ro")
fi
printf '%s\n' "$standing_clip" > "$out/bootstrap_source.txt"
identity_file="$(mktemp)"
trap 'rm -f "$identity_file"' EXIT
getent passwd root "$(id -u)" > "$identity_file"
echo "Trial output: $workspace/$out"
docker run --rm --pull=never --network=none --cpus 5 --gpus "device=${EVALUATION_GPU:-1}" \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,mode=1777,exec \
  -e "EVALUATION_MODE=$evaluation_mode" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e SONIC_SIM_SYNC_REFERENCE_TO_LOWSTATE_TICK=1 -e SONIC_SIM_TICK_DELTA_PER_CONTROL=20 \
  -e SONIC_SIM_COMMAND_PUBLISH_HZ=50 -e SONIC_SIM_HISTORY_WARMUP_TICKS=10 \
  -e "PYTHONPATH=$container_root:$container_root/$vendordir:$container_root/$vendordir/external_dependencies/unitree_sdk2_python" \
  -v "$identity_file:/etc/passwd:ro" -v "$workspace:$container_root:ro" -v "$workspace/$out:$container_root/$out" \
  -v "$standing_clip:$container_root/$out/bootstrap/stand:ro" \
  -v "$vendor:$container_root/$vendordir:ro" -v "$vendor:/workspace/vendor/GR00T-WholeBodyControl:ro" \
  "${checkpoint_mount[@]}" -w "$container_root" --entrypoint /bin/bash "${profile[0]}" -ec '
    python_bin=$1
    out=$2
    shift 2
    posture_reference=/tmp/posture_reference.npz

    if [[ -f "$out/settings.yaml" ]]; then
      "$python_bin" -m evaluation.scripts.live_view "$out" &
      preview_pid=$!
      stop_preview() { touch "$out/preview.stop"; wait "$preview_pid" || true; }
      trap stop_preview EXIT
    fi
    "$python_bin" -u -m evaluation.scripts.run_trial "$out" "$@"
    [[ -f "$out/trial.json" ]] || exit 0
    if [[ "$EVALUATION_MODE" == "capture" ]]; then exit 0; fi
    if [[ -n "${preview_pid:-}" ]]; then stop_preview; trap - EXIT; fi
    if [[ "$EVALUATION_MODE" == "invitation" ]]; then
      "$python_bin" -m evaluation.scripts.review_exhibit_invite "$out" --video "$out/trial.capture.mp4"
      exit 0
    fi
    if [[ "$EVALUATION_MODE" == "demonstration" ]]; then
      "$python_bin" -m evaluation.scripts.render_trial "$out" "$out/trial.capture.mp4"
      exit 0
    fi
    if [[ "$EVALUATION_MODE" == "planner_approach" || "$EVALUATION_MODE" == "planner_handoff" ]]; then
      "$python_bin" -m evaluation.scripts.render_trial "$out" "$out/trial.capture.mp4"
      exit 0
    fi
    if [[ "$EVALUATION_MODE" == "poster_invitation" ]]; then
      "$python_bin" -m evaluation.scripts.review_exhibit_invite "$out"
    elif [[ "$EVALUATION_MODE" == "standing" || "$EVALUATION_MODE" == "poster_standing" ]]; then
      "$python_bin" -m evaluation.scripts.score_standing_hands "$out"
    elif [[ "$EVALUATION_MODE" == "poster_single" ]]; then
      "$python_bin" -m evaluation.scripts.inspect_trial "$out"
    elif [[ -f "$out/synchronized.npz" ]]; then
      "$python_bin" -m evaluation.scripts.score_handshake "$out"
    elif [[ ! -f "$out/pilot_metrics.json" ]]; then
      "$python_bin" -m evaluation.scripts.posture_metrics "$posture_reference"
      "$python_bin" -m evaluation.scripts.inspect_trial "$out" --posture-reference "$posture_reference"
    fi
    "$python_bin" -m evaluation.scripts.render_trial "$out" "$out/trial.capture.mp4"
  ' evaluate "$sonic_python" "$out" "$@"

[[ -f "$out/trial.json" ]] || exit 0
if [[ "$evaluation_mode" == "capture" ]]; then exit 0; fi
# Reuse the project's H.264 encoder for a browser-playable result.
video=wave_beckon.mp4
if [[ "$evaluation_mode" == "invitation" || "$evaluation_mode" == "poster_invitation" ]]; then video=invite_to_exhibit.mp4; fi
if [[ "$evaluation_mode" == "demonstration" ]]; then video=demonstration.mp4; fi
if [[ "$evaluation_mode" == "planner_approach" ]]; then video=planner_approach.mp4; fi
if [[ "$evaluation_mode" == "planner_handoff" ]]; then video=planner_handoff.mp4; fi
if [[ -f "$out/handshake_scores.json" ]]; then video=handshake_sequence.mp4; fi
if [[ -f "$out/pilot_metrics.json" ]]; then video=approach.mp4; fi
docker run --rm --pull=never --network none --cpus 3 --user "$(id -u):$(id -g)" \
  -v "$workspace/$out:/out" --entrypoint /usr/bin/ffmpeg social-motion/kimodo:1aece8c-workspace-v2 \
  -nostdin -hide_banner -loglevel error -n -i /out/trial.capture.mp4 \
  -c:v libx264 -threads 3 -crf 18 -pix_fmt yuv420p -movflags +faststart "/out/$video"
echo "Video: $workspace/$out/$video"
