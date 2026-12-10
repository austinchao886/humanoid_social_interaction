"""Save the Slack tokens and IDs for the agent bot, readable only by the current user.

Run on the host from the workspace root; each value is asked for without echoing it:
    python3 -m automation.scripts.save_secrets
"""

from getpass import getpass
import os
import re
import sys

from automation.scripts.settings import load_settings
from common.scripts.json_files import write_json

FORMATS = {
    "bot_token": (r"xoxb-[A-Za-z0-9-]+", "Bot User OAuth Token (xoxb-...)"),
    "app_token": (r"xapp-[A-Za-z0-9-]+", "App-Level Token with connections:write (xapp-...)"),
    "owner_id": (r"U[A-Z0-9]{6,}", "Your Slack member ID (U...)"),
    "channel_id": (r"[CG][A-Z0-9]{6,}", "Task channel ID (C...)"),
}


def validate(secrets):
    """Return the secrets with surrounding spaces removed, or raise ValueError naming bad keys."""
    cleaned = {key: str(secrets.get(key, "")).strip() for key in FORMATS}
    invalid = [key for key, (pattern, _) in FORMATS.items() if not re.fullmatch(pattern, cleaned[key])]
    if invalid:
        raise ValueError("Invalid or missing: " + ", ".join(invalid))
    return cleaned


def save(path, secrets):
    cleaned = validate(secrets)
    previous_umask = os.umask(0o077)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, cleaned, indent=2, atomic=True)
    finally:
        os.umask(previous_umask)
    os.chmod(path, 0o600)


def main():
    path = load_settings().secrets_file
    secrets = {key: getpass(f"{label}: ") for key, (_, label) in FORMATS.items()}
    try:
        save(path, secrets)
    except ValueError as error:
        print(error)
        return 1
    print(f"Saved to {path} (mode 600).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
