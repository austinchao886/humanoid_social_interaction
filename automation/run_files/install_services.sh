#!/usr/bin/env bash
# Prepare the Slack agent service for the current user. Run on the host from the workspace root.
#   bash automation/run_files/install_services.sh            # prepare only; running services untouched
#   bash automation/run_files/install_services.sh --enable   # also replace cmu-slack-codex and start
#   bash automation/run_files/install_services.sh --enable --with-remote-control
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$workspace"
enable=false
remote_control=false
for argument in "$@"; do
    case "$argument" in
        --enable) enable=true ;;
        --with-remote-control) remote_control=true ;;
        *) echo "Unknown option: $argument" >&2; exit 2 ;;
    esac
done

venv="$HOME/.local/share/humanoid-agents/venv"
runtime="$HOME/Documents/.worktrees/agent-runtime"
units="$HOME/.config/systemd/user"

python3 -m automation.scripts.check_install

if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv "$venv"
fi
"$venv/bin/pip" install -q "slack_sdk==3.49.0" "PyYAML==6.0.2"

git fetch -q origin main
if [[ -d "$runtime" ]]; then
    git -C "$runtime" checkout -q --detach origin/main
else
    git worktree add -q --detach "$runtime" origin/main
fi

mkdir -p "$units"
cp automation/systemd/humanoid-agents.service "$units/"
cp automation/systemd/claude-remote-control.service "$units/"
systemctl --user daemon-reload
echo "Prepared $runtime at $(git -C "$runtime" rev-parse --short HEAD) and installed the unit files."

if [[ "$enable" != true ]]; then
    echo "Services were not started. Re-run with --enable to switch from cmu-slack-codex."
    exit 0
fi
systemctl --user disable --now cmu-slack-codex.service 2>/dev/null || true
systemctl --user enable --now humanoid-agents.service
if [[ "$remote_control" == true ]]; then
    systemctl --user enable --now claude-remote-control.service
fi
systemctl --user --no-pager status humanoid-agents.service | head -5
if [[ "$(loginctl show-user "$USER" -p Linger --value)" != yes ]]; then
    echo "Linger is off: run 'sudo loginctl enable-linger $USER' so the services start after a reboot."
fi
