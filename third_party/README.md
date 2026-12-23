# Third-party dependencies

Use this file as the workspace register for external repositories under
`third_party/`. Keep package requirements in the relevant environment files.

## Maintenance rules

- Add each external repository as a Git submodule. Keep its directory layout intact.
  Git stores the checkout URL and path in `.gitmodules` and the exact commit in
  the parent gitlink. Do not duplicate these pins in per-dependency JSON files.
- Add one section here per dependency. Record its purpose, consuming modules,
  upstream project, fork changes, publication status, setup instructions,
  required external assets and a verification command. Keep first-party adapters
  and launchers in the owning module. Link its README for detailed usage.
- When upgrading, review the upstream changes, check local modifications, test
  the affected entry points and update the gitlink and this guide together.
  Record the tested revision and results in the PR. Verify the fork serves the
  pinned commit before claiming a fresh checkout is reproducible.
- When removing a dependency, check consumers first, then remove its gitlink,
  submodule registration, guide entry and stale references together. Preserve
  local work and separately provisioned assets.
- Keep credentials, downloaded weights and generated binaries out of this register
  and Git. Document how to obtain them and any access requirements.

From the workspace root, inspect the recorded URLs and pinned revisions, then
compare with the local checkouts. A leading `-` means uninitialized, `+` means
the checkout differs from the pin, and `U` indicates a conflict.

```bash
git config -f .gitmodules --get-regexp '^submodule\..*\.url$'
git submodule status --cached
git submodule status
```

## GR00T-WholeBodyControl (SONIC)

GR00T-WholeBodyControl is shared by Robot Control (SONIC) and Execution Backend
(MuJoCo, robot assets and SDK bridge). Keep the upstream directory structure intact.

The Austin fork derives from [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl.git).
The initial integration on `codex/humanoid-motion-integration` used upstream base
`15abe6d3ee0e86237ad5b52a6e36fe052c803fd6`. In `gear_sonic/scripts/pico_manager_thread_server.py`,
the slow-walk speed remains `0.1 + 0.3 * magnitude` (range 0.1–0.4).

The migration on 2026-12-04 verified 4,091 working-tree files from
`/home/adcs-public-robot/Documents/socialnav_humanoid_ws/motion_pipeline/vendor/GR00T-WholeBodyControl`.

### Publication and setup

The migration recorded the integration commit as local only. Verify availability
on the fork before relying on a fresh clone. If missing, publish the integration
branch with owner authorization. Keep the intended pin. On a fresh checkout run

```bash
git submodule update --init --recursive -- third_party/GR00T-WholeBodyControl
git submodule status -- third_party/GR00T-WholeBodyControl
```

### Runtime files and paths

This machine has verified copies of the old ignored model files, binaries and
build outputs, plus the local LFS cache. Ordinary submodule checkout does not
provision all of these assets. Record/download the ONNX/checkpoint releases and
configure or rebuild binaries for a fresh machine. Copied CMake caches may contain
old absolute paths; they are not a portable build environment.

Resolve mounts against this checkout without redirecting running services in
the old workspace. See [Robot Control](../robot_control/README.md) and
[Sim Backend](../execution_backend/sim/README.md) for runtime setup.

## ARDY

Motion Models launches the [NVIDIA interactive demo](https://github.com/nv-tlabs/ardy)
from the unmodified upstream submodule. The host environment is separate from
SONIC. The setup script installs the demo extra, including NVIDIA's pinned
kimodo-viser fork. The text encoder needs gated Llama 3 access. G1 weights
and text models live in the Hugging Face cache outside Git.

From the workspace root on Linux, run the following commands. After an upstream
update, rerun setup before checking the launcher.

```bash
bash motion_models/run_files/setup_ardy.sh
bash motion_models/run_files/ardy_demo.sh --help
```

See [Motion Models](../motion_models/README.md#ardy-interactive-demo) for
host prerequisites, remote access and the G1 playback check.
