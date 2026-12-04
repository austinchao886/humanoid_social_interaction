# Shared third-party dependencies

GR00T-WholeBodyControl is shared by Robot Control (SONIC) and Execution Backend
(MuJoCo, robot assets and SDK bridge). Keep the upstream directory structure intact.
The Git submodule URL points to the Austin fork, with the exact revision recorded
by the parent gitlink and sonic_dependency.json. The local PICO speed cap was
committed on codex/humanoid-motion-integration; the old workspace is unchanged.

## Publication status

The pinned integration commit is currently local only. Before sharing/cloning this
parent repository, publish the dependency branch to the fork and verify its commit
is remotely available. No GitHub push was performed by this migration. After that,
clone using git clone --recurse-submodules or git submodule update --init --recursive.
Do not change the gitlink to an older upstream commit just to make cloning succeed.

## Runtime files and paths

This machine has verified copies of the old ignored model files, binaries and
build outputs, plus the local LFS cache. Ordinary submodule checkout does not
provision all of these assets. Record/download the ONNX/checkpoint releases and
configure or rebuild binaries for a fresh machine. Copied CMake caches may contain
old absolute paths; they are not a portable build environment.

No old Docker mount or service was changed. Future Robot Control and Backend
launchers must mount/resolve this new checkout explicitly. Do not edit the old
workspace to redirect an existing running service as part of setup. No simulator,
controller, real robot, container build or image rebuild was started here.

The data_collection source tree has not been staged by this dependency setup.
Only dependency setup files and the gitlink are included in the initial parent commit.
