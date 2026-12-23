"""Read automation settings and the Slack secrets kept outside the repository."""

from dataclasses import dataclass
from pathlib import Path
import re

from common.scripts.config import read_yaml_config
from common.scripts.json_files import read_json
from common.scripts.workspace import WORKSPACE_ROOT

CONFIG_PATH = WORKSPACE_ROOT / "automation" / "config" / "config.yaml"
SECRET_KEYS = ("bot_token", "app_token", "owner_id", "channel_id")


@dataclass(frozen=True)
class Settings:
    secrets_file: Path
    state_file: Path
    repository: Path
    worktree_root: Path
    branch_prefix: str
    codex_override: Path | None
    codex_sandbox: str
    codex_timeout_s: int
    claude_bin: Path
    review_timeout_s: int
    max_review_rounds: int
    max_run_rounds: int
    max_test_fix_rounds: int
    run_request_patterns: tuple
    run_timeout_s: int
    test_command: str
    test_timeout_s: int

    @property
    def codex_bin(self):
        """Return the configured Codex CLI, or look up the newest one on every call.

        VS Code extension updates delete the previous version's folder, so a path
        found once at startup goes stale while the bot keeps running.
        """
        if self.codex_override:
            return self.codex_override
        return newest_codex_binary()


def expand(value):
    return Path(str(value)).expanduser()


def newest_codex_binary(home=None):
    """Return the Codex CLI bundled with the newest VS Code extension."""
    home = Path(home) if home else Path.home()
    pattern = ".vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"
    candidates = sorted(home.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise ValueError("No Codex CLI found; set codex_bin in automation/config/config.yaml")
    return candidates[-1]


def load_settings(path=CONFIG_PATH):
    raw = read_yaml_config(path)
    patterns = tuple(re.compile(pattern) for pattern in raw["run_request_patterns"])
    if raw["codex_sandbox"] not in ("read-only", "workspace-write"):
        raise ValueError("codex_sandbox must be read-only or workspace-write")
    codex_override = expand(raw["codex_bin"]) if raw.get("codex_bin") else None
    return Settings(
        secrets_file=expand(raw["secrets_file"]),
        state_file=expand(raw["state_file"]),
        repository=expand(raw["repository"]),
        worktree_root=expand(raw["worktree_root"]),
        branch_prefix=raw["branch_prefix"],
        codex_override=codex_override,
        codex_sandbox=raw["codex_sandbox"],
        codex_timeout_s=int(raw["codex_timeout_s"]),
        claude_bin=expand(raw["claude_bin"]),
        review_timeout_s=int(raw["review_timeout_s"]),
        max_review_rounds=int(raw["max_review_rounds"]),
        max_run_rounds=int(raw["max_run_rounds"]),
        max_test_fix_rounds=int(raw["max_test_fix_rounds"]),
        run_request_patterns=patterns,
        run_timeout_s=int(raw["run_timeout_s"]),
        test_command=raw["test_command"],
        test_timeout_s=int(raw["test_timeout_s"]),
    )


def load_secrets(path):
    secrets = read_json(path)
    missing = [key for key in SECRET_KEYS if not secrets.get(key)]
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(missing)}")
    return secrets
