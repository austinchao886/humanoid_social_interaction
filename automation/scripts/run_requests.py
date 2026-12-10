"""Check and run the commands the sandboxed developer agent asks for."""

from dataclasses import dataclass
from pathlib import Path
import subprocess

import yaml

MANUAL_MODES = ("manual",)


@dataclass(frozen=True)
class RunResult:
    command: str
    returncode: int
    output_tail: str


def validate(request, patterns, worktree):
    """Return the request when it matches an allowed pattern; otherwise raise ValueError."""
    request = request.strip()
    for pattern in patterns:
        match = pattern.fullmatch(request)
        if not match:
            continue
        config = match.groupdict().get("config")
        if config:
            check_config(Path(worktree), config)
        return request
    raise ValueError(f"Not an allowed command: {request}")


def check_config(worktree, relative):
    root = worktree.resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Config is outside the task worktree: {relative}")
    if not path.is_file():
        raise ValueError(f"Config does not exist: {relative}")
    settings = yaml.safe_load(path.read_text()) or {}
    if not isinstance(settings, dict):
        raise ValueError(f"Config is not a mapping: {relative}")
    if settings.get("mode") in MANUAL_MODES:
        raise ValueError(f"Manual browser-driven trials cannot run unattended: {relative}")


def run(request, worktree, timeout_s, tail_lines=40):
    """Run one validated command from the worktree and keep the end of its output."""
    try:
        completed = subprocess.run(
            ["bash", "-c", request], cwd=worktree, capture_output=True, text=True, timeout=timeout_s)
        output = completed.stdout + completed.stderr
        returncode = completed.returncode
    except subprocess.TimeoutExpired as error:
        output = as_text(error.stdout) + as_text(error.stderr)
        output += f"\nTimed out after {timeout_s} s"
        returncode = 124
    tail = "\n".join(output.splitlines()[-tail_lines:])
    return RunResult(request, returncode, tail)


def as_text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value
