#!/usr/bin/env bash
# Prepare the Slack agent service for the current user. Run on the host from the workspace root.
#   bash automation/run_files/install_services.sh            # prepare only; running services untouched
#   bash automation/run_files/install_services.sh --enable   # also enable and start the bot
#   bash automation/run_files/install_services.sh --enable --with-remote-control
#   bash automation/run_files/install_services.sh --ref origin/<branch>   # run unmerged bot code
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
enable=false
remote_control=false
ref=origin/main
while (( $# )); do
    case "$1" in
        --enable) enable=true ;;
        --with-remote-control) remote_control=true ;;
        --ref) ref="${2:?--ref needs a Git revision}"; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

venv="$HOME/.local/share/humanoid-agents/venv"
runtime="$HOME/Documents/.worktrees/agent-runtime"
units="$HOME/.config/systemd/user"

python3 -m automation.scripts.check_install

if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv "$venv"
fi
"$venv/bin/pip" install -q "slack_sdk==3.49.0" "PyYAML==6.0.2"

git fetch -q origin
if [[ -d "$runtime" ]]; then
    git -C "$runtime" checkout -q --detach "$ref"
else
    git worktree add -q --detach "$runtime" "$ref"
fi

mkdir -p "$units"
cp automation/systemd/humanoid-agents.service "$units/"
cp automation/systemd/claude-remote-control.service "$units/"
systemctl --user daemon-reload
echo "Prepared $runtime at $(git -C "$runtime" rev-parse --short HEAD) and installed the unit files."

if [[ "$enable" != true ]]; then
    echo "Services were not started. Re-run with --enable to start the bot."
    exit 0
fi
systemctl --user enable --now humanoid-agents.service
if [[ "$remote_control" == true ]]; then
    systemctl --user enable --now claude-remote-control.service
fi
systemctl --user --no-pager status humanoid-agents.service | head -5
if [[ "$(loginctl show-user "$USER" -p Linger --value)" != yes ]]; then
    echo "Linger is off: run 'sudo loginctl enable-linger $USER' so the services start after a reboot."
fi
