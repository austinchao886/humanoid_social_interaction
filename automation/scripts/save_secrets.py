"""Save the Slack tokens and IDs for the agent bots, readable only by the current user.

Run on the host from the workspace root; each value is asked for without echoing it:
    python3 -m automation.scripts.save_secrets
To add or replace some values and keep the rest of the saved file:
    python3 -m automation.scripts.save_secrets --only claude_bot_token
"""

import argparse
from getpass import getpass
import os
import re
import sys

from automation.scripts.settings import load_settings
from common.scripts.json_files import read_json, write_json

FORMATS = {
    "bot_token": (r"xoxb-[A-Za-z0-9-]+", "Codex app Bot User OAuth Token (xoxb-...)"),
    "app_token": (r"xapp-[A-Za-z0-9-]+", "Codex app App-Level Token with connections:write (xapp-...)"),
    "owner_id": (r"U[A-Z0-9]{6,}", "Your Slack member ID (U...)"),
    "channel_id": (r"[CG][A-Z0-9]{6,}", "Task channel ID (C...)"),
    "claude_bot_token": (r"xoxb-[A-Za-z0-9-]+", "Claude app Bot User OAuth Token (xoxb-..., Enter to skip)"),
}
OPTIONAL = ("claude_bot_token",)


def validate(secrets):
    """Return the secrets with surrounding spaces removed, or raise ValueError naming bad keys.

    An optional key may be left empty; it is then left out of the result."""
    cleaned = {key: str(secrets.get(key, "")).strip() for key in FORMATS}
    invalid = []
    for key, (pattern, _) in FORMATS.items():
        if key in OPTIONAL and not cleaned[key]:
            del cleaned[key]
        elif not re.fullmatch(pattern, cleaned[key]):
            invalid.append(key)
    if invalid:
        raise ValueError("Invalid or missing: " + ", ".join(invalid))
    return cleaned


def merged_with_saved(path, entered):
    """Return the saved secrets updated with the entered values."""
    saved = read_json(path) if path.exists() else {}
    return {**saved, **entered}


def save(path, secrets):
    cleaned = validate(secrets)
    previous_umask = os.umask(0o077)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, cleaned, indent=2, atomic=True)
    finally:
        os.umask(previous_umask)
    os.chmod(path, 0o600)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(FORMATS), help="ask only for these values")
    args = parser.parse_args(argv)
    path = load_settings().secrets_file
    keys = args.only or list(FORMATS)
    entered = {key: getpass(f"{FORMATS[key][1]}: ") for key in keys}
    secrets = merged_with_saved(path, entered) if args.only else entered
    try:
        save(path, secrets)
    except ValueError as error:
        print(error)
        return 1
    print(f"Saved to {path} (mode 600).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
