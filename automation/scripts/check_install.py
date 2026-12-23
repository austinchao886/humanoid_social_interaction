"""Check that the host has what the Slack agent service needs, and list what is missing.

Run from the workspace root on the host:
    python3 -m automation.scripts.check_install
"""

import shutil
import subprocess
import sys

from automation.scripts.settings import load_secrets, load_settings


def problems_with_host(settings):
    problems = []
    try:
        load_secrets(settings.secrets_file)
    except (OSError, ValueError) as error:
        problems.append(f"Slack secrets: {error}")
    try:
        codex_bin = settings.codex_bin
    except ValueError as error:
        problems.append(str(error))
    else:
        if not codex_bin.is_file():
            problems.append(f"Codex CLI not found at {codex_bin}")
    if not settings.claude_bin.is_file():
        problems.append(f"Claude Code CLI not found at {settings.claude_bin}")
    for tool in ("git", "gh", "docker"):
        if shutil.which(tool) is None:
            problems.append(f"{tool} is not on PATH")
    if shutil.which("gh") and subprocess.run(["gh", "auth", "status"], capture_output=True).returncode != 0:
        problems.append("gh is not logged in; run 'gh auth login'")
    return problems


def main():
    try:
        settings = load_settings()
    except ValueError as error:
        print(f"Settings: {error}")
        return 1
    problems = problems_with_host(settings)
    for problem in problems:
        print(problem)
    if not problems:
        print("Host is ready for the Slack agent service.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
